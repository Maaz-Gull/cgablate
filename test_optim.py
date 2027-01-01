"""Correctness tests for the optimizers. Run: python -m pytest -q tests

Set CGABLATE_REFS to a folder containing clones of the official repositories
(VTTCG, 202210-izumi, 202008-cg-like) to also compare against their code.
"""
import copy
import importlib.util
import math
import os
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cgablate.conjugacy import conjugacy
from cgablate.optim import UnifiedCG, VTTCGOfficial
from cgablate.registry import (all_configs, build_optimizer, published_hparams,
                               variant_settings)

REFS = os.environ.get("CGABLATE_REFS")
# float64: equivalence checks are exact; float32 rounding is amplified by
# coordinates whose gradient is tiny compared with eps.
torch.set_default_dtype(torch.float64)


def make_problem(seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 16), nn.BatchNorm1d(16), nn.Tanh(), nn.Linear(16, 3))
    xs = [torch.randn(32, 8) for _ in range(12)]
    ys = [torch.randint(0, 3, (32,)) for _ in range(12)]
    return model, xs, ys


def train(model, opt, xs, ys):
    for x, y in zip(xs, ys):
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
    return [p.detach().clone() for p in model.parameters()]


def same(a, b, tol=1e-9):
    return all(torch.allclose(x, y, atol=tol, rtol=tol) for x, y in zip(a, b))


def run_pair(make_a, make_b, tol=1e-9):
    m1, xs, ys = make_problem()
    m2 = copy.deepcopy(m1)
    pa = train(m1, make_a(m1.parameters()), xs, ys)
    pb = train(m2, make_b(m2.parameters()), xs, ys)
    return same(pa, pb, tol)


def _load(path, name, extra_path=None):
    if extra_path:
        for k in [k for k in sys.modules if k == "optimizer" or k.startswith("optimizer.")]:
            del sys.modules[k]
        sys.path.insert(0, extra_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# VTTCG public code
# --------------------------------------------------------------------------- #
def vttcg_closed_form(params, lr=1e-3, beta=0.999, eps=1e-8):
    """What the public VTTCG code actually computes: an AdaGrad-type step
    p -= g * lr*sqrt(1-beta^t) / (sqrt(beta * sum_k (1-beta) g_k^2) + eps)."""
    class AdaGradLike(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        @torch.no_grad()
        def step(self):
            for g_ in self.param_groups:
                for p in g_["params"]:
                    st = self.state[p]
                    st.setdefault("S", torch.zeros_like(p))
                    st["t"] = st.get("t", 0) + 1
                    st["S"].add_((1 - beta) * p.grad ** 2)
                    lr_t = lr * math.sqrt(1 - beta ** st["t"])
                    p.add_(-p.grad * lr_t / (torch.sqrt(beta * st["S"]) + eps))
    return AdaGradLike(params)


def test_official_vttcg_has_no_conjugate_term():
    """The public VTTCG code reduces to an AdaGrad-type update."""
    assert run_pair(lambda p: VTTCGOfficial(p, lr=1e-3), vttcg_closed_form, tol=1e-9)


@pytest.mark.skipif(not REFS, reason="CGABLATE_REFS not set")
def test_replica_matches_official_vttcg_file():
    path = os.path.join(REFS, "VTTCG/PyTorch_Experiments/Classification_CIFAR10_100/optimizers/VTTCG.py")
    mod = _load(path, "official_vttcg")
    assert run_pair(lambda p: VTTCGOfficial(p, lr=1e-3), lambda p: mod.VTTCG(p, lr=1e-3))


def test_paper_vttcg_differs_from_official_code():
    """The paper's equations (implemented in UnifiedCG) are a different algorithm."""
    assert not run_pair(lambda p: VTTCGOfficial(p, lr=1e-3),
                        lambda p: build_optimizer("vttcg", "V0", p, {"lr": 1e-3}), tol=1e-9)


# --------------------------------------------------------------------------- #
# Reductions: switching the CG term off must give the base optimizer exactly
# --------------------------------------------------------------------------- #
def test_scg_v1_equals_torch_adam():
    hp = dict(lr=1e-3, momentum=0.9, zeta=0.999, weight_decay=1e-4)
    assert run_pair(lambda p: build_optimizer("scg", "V1", p, hp),
                    lambda p: torch.optim.Adam(p, lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4))


def test_coba_v1_equals_amsgrad_without_bias_correction():
    hp = dict(lr=1e-3, momentum=0.9, zeta=0.999)

    def ref(params):
        class AMS(torch.optim.Optimizer):
            def __init__(s, p):
                super().__init__(p, {})

            @torch.no_grad()
            def step(s):
                for g_ in s.param_groups:
                    for p in g_["params"]:
                        st = s.state[p]
                        if not st:
                            st.update(m=torch.zeros_like(p), v=torch.zeros_like(p), vm=torch.zeros_like(p))
                        st["m"].mul_(0.9).add_(p.grad, alpha=0.1)
                        st["v"].mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
                        torch.maximum(st["vm"], st["v"], out=st["vm"])
                        p.addcdiv_(st["m"], st["vm"].sqrt() + 1e-8, value=-1e-3)
        return AMS(params)
    assert run_pair(lambda p: build_optimizer("coba", "V1", p, hp), ref)


# --------------------------------------------------------------------------- #
# Agreement with the authors' public code for SCG and CG-like Adam
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not REFS, reason="CGABLATE_REFS not set")
def test_scg_v0_matches_official_scgadam():
    root = os.path.join(REFS, "202210-izumi")
    mod = _load(os.path.join(root, "optimizer/SCGAdam.py"), "official_scg", extra_path=root)
    hp = dict(lr=1e-3, momentum=0.9, zeta=0.999, grad_scale=0.1, cg_const=1e-3)
    assert run_pair(lambda p: build_optimizer("scg", "V0", p, hp),
                    lambda p: mod.SCGAdam(p, period=0, lr=1e-3, cg1_type="C1", cg2_type="C3"))


@pytest.mark.skipif(not REFS, reason="CGABLATE_REFS not set")
def test_const_coef_matches_official_cg_like_adam():
    root = os.path.join(REFS, "202008-cg-like")
    for k in [k for k in sys.modules if k == "optimizer" or k.startswith("optimizer.")]:
        del sys.modules[k]
    import collections.abc
    import types
    six = types.ModuleType("torch._six")       # removed from modern PyTorch
    six.container_abcs = collections.abc
    sys.modules.setdefault("torch._six", six)
    sys.path.insert(0, root)
    from optimizer.cg_like_adam import CGLikeAdam  # noqa: E402
    sys.path.remove(root)
    # CG-like: d = g - gamma d_prev (gradient sign) -> D = -g - gamma D_prev
    mine = lambda p: UnifiedCG(p, lr=1e-3, coef="const", cg_const=-1e-2, momentum=0.1,
                               zeta=0.999, moment_source="grad", amsgrad=True)
    theirs = lambda p: CGLikeAdam(p, alpha_type="C3", beta_type="C1", gamma_type="C2", amsgrad=True)
    assert run_pair(mine, theirs)


# --------------------------------------------------------------------------- #
# Properties of directions
# --------------------------------------------------------------------------- #
def _check_descent(opt_fn):
    model, xs, ys = make_problem(1)
    opt = opt_fn(model.parameters())
    opt.track_stats = True
    vals = []
    for x, y in zip(xs, ys):
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
        vals.append(opt.last_stats["gD_over_gg"])
    return vals


def test_ttprp_sufficient_descent():
    """Three-term PRP gives g^T D = -||g||^2 exactly (global scope)."""
    vals = _check_descent(lambda p: build_optimizer("vttcg", "V0", p, {"lr": 1e-2}))
    assert all(abs(v + 1) < 1e-4 for v in vals), vals


@pytest.mark.parametrize("variant", ["V2-prp", "V2-fr", "V2-hz"])
def test_classical_coefficients_are_descent_after_restart(variant):
    vals = _check_descent(lambda p: build_optimizer("vttcg", variant, p, {"lr": 1e-2}))
    assert all(v < 0 for v in vals), vals


def test_projection_is_orthogonal_to_weights():
    """With a constant denominator, PVTTCG's update is orthogonal to each weight matrix."""
    model, xs, ys = make_problem(2)
    opt = UnifiedCG(model.parameters(), lr=1e-2, coef="ttprp", moment_source="dir",
                    amsgrad=False, zeta=0.0, eps=1e8, project=True)
    for x, y in zip(xs, ys):
        before = [p.detach().clone() for p in model.parameters()]
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
        for p, b in zip(model.parameters(), before):
            if p.dim() >= 2:
                step = p.detach() - b
                cos = (b * step).sum() / (b.norm() * step.norm() + 1e-30)
                assert abs(cos) < 1e-6


def test_all_configs_build_and_step():
    assert len(all_configs()) == 30
    for m, v in all_configs():
        model, xs, ys = make_problem()
        hp = {"lr": 1e-3} if m not in ("sgd",) else {"lr": 1e-2}
        train(model, build_optimizer(m, v, model.parameters(), hp), xs[:3], ys[:3])
        assert all(torch.isfinite(p).all() for p in model.parameters()), (m, v)


def test_variants_change_one_component():
    for m in ("coba", "scg", "vttcg", "pvttcg"):
        v0 = variant_settings(m, "V0")
        assert variant_settings(m, "V1")["coef"] == "none"
        assert variant_settings(m, "V3")["moment_source"] != v0["moment_source"]


# --------------------------------------------------------------------------- #
# Conjugacy measurement on a quadratic
# --------------------------------------------------------------------------- #
def test_kappa_on_quadratic():
    torch.manual_seed(0)
    n = 6
    Q = torch.randn(n, n)
    A = Q @ Q.T + n * torch.eye(n)

    class Quad(nn.Module):
        def __init__(s):
            super().__init__()
            s.x = nn.Parameter(torch.randn(n))

        def forward(s, _):
            return s.x

    model = Quad()
    loss = lambda out, _: 0.5 * out @ A @ out
    batch = (torch.zeros(1), torch.zeros(1))
    u = torch.randn(n)
    # w made A-conjugate to u by Gram-Schmidt in the A inner product
    w0 = torch.randn(n)
    w = w0 - (u @ A @ w0) / (u @ A @ u) * u
    r = conjugacy(model, [model.x], loss, batch, [u], [w])
    assert r["kappa"] < 1e-5
    r2 = conjugacy(model, [model.x], loss, batch, [u], [u])
    assert abs(r2["kappa"] - 1) < 1e-5


# --------------------------------------------------------------------------- #
# Two-dimensional check of the stored direction and the second-step
# correction (g_prev = (0, 1), g = (1, 0)). The descent identity
# g^T d = -||g||^2 also holds for d = -g, so it cannot detect a lost
# direction; these tests check the correction itself.
# --------------------------------------------------------------------------- #
def test_ttprp_stores_direction_and_applies_correction():
    p = torch.zeros(2, requires_grad=True)
    opt = build_optimizer("vttcg", "V0", [p], {"lr": 1e-3})
    p.grad = torch.tensor([0.0, 1.0])
    opt.step()
    assert torch.allclose(opt.state[p]["D_prev"], torch.tensor([0.0, -1.0]))
    p.grad = torch.tensor([1.0, 0.0])
    opt.step()
    # scalar inner products: beta = g^T y / |g_prev|^2 = 1, theta = g^T d_prev / |g_prev|^2 = 0
    assert torch.allclose(opt.state[p]["D_prev"], torch.tensor([-1.0, -1.0]))


def test_official_vttcg_loses_direction_and_cancels_elementwise():
    p = torch.zeros(2, requires_grad=True)
    opt = VTTCGOfficial([p], lr=1e-3)
    p.grad = torch.tensor([0.0, 1.0])
    opt.step()
    assert torch.count_nonzero(opt.state[p]["mt"]) == 0      # direction not stored
    # even with a known nonzero stored direction, the element-wise
    # coefficients cancel and the applied direction is -g
    opt.state[p]["mt"].copy_(torch.tensor([0.0, -1.0]))
    opt.state[p]["og"].copy_(torch.tensor([0.0, 1.0]))
    before = p.detach().clone()
    p.grad = torch.tensor([1.0, 0.0])
    opt.step()
    delta = p.detach() - before
    assert delta[0] < 0 and delta[1] == 0
