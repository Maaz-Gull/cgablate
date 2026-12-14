"""Conjugacy measurement with Hessian-vector products (paper, Section 4.6).

kappa = |u^T H w| / sqrt(|u^T H u| * |w^T H w|)

kappa near 0 means u and w are conjugate with respect to the local Hessian H.
H is the Hessian of the loss on a fixed held-out batch with the model in eval
mode (dropout off, batch-norm running statistics), so the measurement is
deterministic. Double backward needs cuDNN RNNs and fused attention disabled,
which is done here.
"""
from __future__ import annotations

import contextlib
import math

import torch


def _dot(a, b):
    return sum((x.float() * y.float()).sum() for x, y in zip(a, b))


# cuDNN RNN kernels cannot be differentiated twice in evaluation mode, so
# Hessian-vector products of the LSTM need cuDNN switched off. Convolutions do
# not, and are much faster with it, so train.run sets this per model.
HVP_DISABLE_CUDNN = True


@contextlib.contextmanager
def _hvp_safe():
    ctxs = [torch.backends.cudnn.flags(enabled=not HVP_DISABLE_CUDNN)]
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        ctxs.append(sdpa_kernel(SDPBackend.MATH))
    except Exception:  # older torch
        pass
    with contextlib.ExitStack() as st:
        for c in ctxs:
            st.enter_context(c)
        yield


def conjugacy(model, params, loss_fn, batch, u, w):
    """Return kappa, curvature signs and cosine for directions u (newer), w."""
    was_training = model.training
    model.eval()
    x, y = batch
    try:
        with _hvp_safe(), torch.enable_grad():
            loss = loss_fn(model(x), y)
            grads = torch.autograd.grad(loss, params, create_graph=True)
            Hu = torch.autograd.grad(grads, params, grad_outputs=u, retain_graph=True)
            Hw = torch.autograd.grad(grads, params, grad_outputs=w)
        uHw = float(_dot(u, Hw))
        uHu = float(_dot(u, Hu))
        wHw = float(_dot(w, Hw))
        uw = float(_dot(u, w))
        nu, nw = math.sqrt(float(_dot(u, u))), math.sqrt(float(_dot(w, w)))
        den = math.sqrt(abs(uHu) * abs(wHw))
        return {
            "kappa": abs(uHw) / den if den > 0 else float("nan"),
            "uHu_negative": uHu < 0,
            "wHw_negative": wHw < 0,
            "cosine": uw / (nu * nw) if nu * nw > 0 else float("nan"),
        }
    finally:
        model.train(was_training)


# --------------------------------------------------------------------------- #
# Extended diagnostics: projected kappa, cosine and top Hessian eigenvalues
# --------------------------------------------------------------------------- #
def _hvp_fn(model, params, loss_fn, batch):
    """Return a function v -> H v for the loss on `batch` (eval mode)."""
    x, y = batch

    def hvp(v):
        with _hvp_safe(), torch.enable_grad():
            loss = loss_fn(model(x), y)
            grads = torch.autograd.grad(loss, params, create_graph=True)
            hv = torch.autograd.grad(grads, params, grad_outputs=v)
        return [h.detach() for h in hv]
    return hvp


def _normalize(vs):
    n = math.sqrt(float(_dot(vs, vs)))
    return [v / n for v in vs] if n > 0 else vs, n


def top_eigvecs(hvp, params, k=10, iters=15, seed=0):
    """Top-k (by magnitude) Hessian eigenvectors by block power (subspace)
    iteration with Rayleigh-Ritz, using only Hessian-vector products."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    V = [[torch.randn(p.shape, generator=g).to(p.device, p.dtype) for p in params]
         for _ in range(k)]

    def orth(vecs):          # modified Gram-Schmidt
        out = []
        for v in vecs:
            v = [t.clone() for t in v]
            for q in out:
                c = float(_dot(q, v))
                v = [a - c * b for a, b in zip(v, q)]
            v, n = _normalize(v)
            if n > 1e-12:
                out.append(v)
        return out

    V = orth(V)
    for _ in range(iters):
        V = orth([hvp(v) for v in V])
    HV = [hvp(v) for v in V]
    T = torch.tensor([[float(_dot(a, b)) for b in HV] for a in V], dtype=torch.float64)
    T = 0.5 * (T + T.T)
    evals, evecs = torch.linalg.eigh(T)
    order = torch.argsort(evals.abs(), descending=True)
    out_vecs, out_vals = [], []
    for j in order.tolist():
        c = evecs[:, j]
        vec = [sum(float(c[i]) * V[i][pi] for i in range(len(V))) for pi in range(len(params))]
        out_vecs.append(vec)
        out_vals.append(float(evals[j]))
    return out_vecs, out_vals


def _kappa_from(hvp, u, w):
    Hu, Hw = hvp(u), hvp(w)
    uHw, uHu, wHw = float(_dot(u, Hw)), float(_dot(u, Hu)), float(_dot(w, Hw))
    den = math.sqrt(abs(uHu) * abs(wHw))
    return (abs(uHw) / den if den > 0 else float("nan")), uHu < 0, wHw < 0


def conjugacy_extended(model, params, loss_fn, batch, u, w, topk=10, iters=15,
                       eig=None):
    """kappa as in `conjugacy`, plus kappa after projecting u and w off the
    top-k Hessian eigenvectors, the Euclidean cosine, and the top eigenvalues.
    `eig` = (vectors, values) from an earlier call on the same batch and
    parameters can be passed to avoid recomputing them; it is returned in
    out["_eig"]."""
    was_training = model.training
    model.eval()
    try:
        hvp = _hvp_fn(model, params, loss_fn, batch)
        k_raw, neg_u, neg_w = _kappa_from(hvp, u, w)
        out = {"kappa": k_raw, "kappa_gt1": bool(k_raw > 1.0),
               "uHu_negative": neg_u, "wHw_negative": neg_w}
        nu, nw = math.sqrt(float(_dot(u, u))), math.sqrt(float(_dot(w, w)))
        out["cosine"] = float(_dot(u, w)) / (nu * nw) if nu * nw > 0 else float("nan")
        if topk > 0:
            vecs, vals = eig if eig is not None else top_eigvecs(hvp, params, topk, iters)
            out["_eig"] = (vecs, vals)

            def proj(v):
                v = [t.clone() for t in v]
                for q in vecs:
                    c = float(_dot(q, v))
                    v = [a - c * b for a, b in zip(v, q)]
                return v
            up, wp = proj(u), proj(w)
            k_p, _, _ = _kappa_from(hvp, up, wp)
            out["kappa_proj"] = k_p
            out["top_eigs"] = vals[:5]
            out["mass_top_u"] = 1 - float(_dot(up, up)) / max(nu * nu, 1e-30)
        return out
    finally:
        model.train(was_training)
