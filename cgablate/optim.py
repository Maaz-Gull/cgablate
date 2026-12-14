"""Unified stochastic conjugate-gradient optimizer with ablation switches.

All optimizers in the study (CoBA, SCG, VTTCG, PVTTCG and their ablation
variants) are instances of `UnifiedCG` with different settings. The update is
written in the *descent* convention (D points downhill):

    D_t = -(1 + gamma) * g_t + c_t * D_{t-1} - theta_t * y_{t-1}      (A, B)
    m_t = mu * m_{t-1} + (1 - mu) * D_t                               (C)
    v_t = zeta * v_t-1 + (1 - zeta) * s_t**2,  s_t = g_t or D_t       (D)
    x_{t+1} = x_t + lr * P( m_hat_t / (sqrt(v_hat_t) + eps) )

`VTTCGOfficial` is a line-by-line behavioural replica of the public VTTCG code
(github.com/kim-hansu/VTTCG, optimizers/VTTCG.py), kept separate so that its
behaviour can be reproduced and tested exactly.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch.optim import Optimizer

COEFS = ("none", "const", "coba", "ttprp", "prp+", "fr", "hz")


class UnifiedCG(Optimizer):
    """Stochastic CG optimizer with every component switchable.

    Args:
        lr: base learning rate (alpha).
        coef: conjugate coefficient rule (component B), one of COEFS.
            none  -> c = theta = 0 (plain gradient direction; ablation V1)
            const -> c = cg_const (SCG; sign as given, SCG code uses +delta)
            coba  -> CoBA rule c = -(M / t**a) * gamma_t, gamma_t from
                     `coba_formula` evaluated in CoBA's gradient-sign convention
            ttprp -> three-term PRP of Zhang, Zhou & Li (VTTCG paper Eq. 11-13)
            prp+, fr, hz -> classical two-term coefficients (ablation V2),
                     with restart D = -g whenever g^T D >= 0
        grad_scale: gamma in -(1 + gamma) g (SCG's scaled gradient).
        cg_const: constant coefficient for coef='const'.
        coba_M, coba_a, coba_formula, hz_lambda: CoBA / HZ settings.
        momentum: mu, EMA of the direction (0 disables component C).
        momentum_bias_correction: divide m by (1 - mu**t).
        zeta: decay of the second moment.
        moment_source: 'grad' (Adam/AMSGrad/CoBA/SCG) or 'dir' (VTTCG).
        amsgrad: keep the running maximum of v.
        v_bias_correction: divide v by (1 - zeta**t) (VTTCG applies this via
            lr * sqrt(1 - beta**t), which is the same thing).
        eps: added to sqrt(v).
        weight_decay: L2 penalty added to the gradient (coupled, as in all
            reference implementations). Set decoupled=True for AdamW style.
        project: PVTTCG radial projection of the direction.
        project_min_dim: only project tensors with dim >= this (2 = weights,
            skips biases and normalisation parameters).
        scope: 'global' (inner products over all parameters, as in the
            papers' equations) or 'tensor' (per parameter tensor).
        first_step_unscaled: use D_1 = -g_1 (no 1 + gamma) on the first step,
            as the public SCG code does.
        track_stats: store D_t, D_{t-1} and diagnostics for conjugacy logging.
    """

    def __init__(self, params, lr=1e-3, *, coef="none", grad_scale=0.0,
                 cg_const=0.0, coba_M=1e-4, coba_a=1.0 + 1e-5,
                 coba_formula="hz", hz_lambda=2.0, momentum=0.0,
                 momentum_bias_correction=False, zeta=0.999,
                 moment_source="grad", amsgrad=True, v_bias_correction=False,
                 eps=1e-8, weight_decay=0.0, decoupled=False, project=False,
                 project_min_dim=2, scope="global", first_step_unscaled=False,
                 track_stats=False):
        if coef not in COEFS:
            raise ValueError(f"coef must be one of {COEFS}")
        if moment_source not in ("grad", "dir"):
            raise ValueError("moment_source must be 'grad' or 'dir'")
        if scope not in ("global", "tensor"):
            raise ValueError("scope must be 'global' or 'tensor'")
        if coba_formula not in ("hs", "fr", "prp", "dy", "hz"):
            raise ValueError("coba_formula must be hs, fr, prp, dy or hz")
        defaults = dict(lr=lr, coef=coef, grad_scale=grad_scale,
                        cg_const=cg_const, coba_M=coba_M, coba_a=coba_a,
                        coba_formula=coba_formula, hz_lambda=hz_lambda,
                        momentum=momentum,
                        momentum_bias_correction=momentum_bias_correction,
                        zeta=zeta, moment_source=moment_source,
                        amsgrad=amsgrad, v_bias_correction=v_bias_correction,
                        eps=eps, weight_decay=weight_decay,
                        decoupled=decoupled, project=project,
                        project_min_dim=project_min_dim, scope=scope,
                        first_step_unscaled=first_step_unscaled)
        super().__init__(params, defaults)
        self.track_stats = track_stats
        self.last_stats: Dict[str, float] = {}
        self.restarts = 0
        self.steps = 0

    # ------------------------------------------------------------------ #
    # Coefficient computation. All quantities are 0-d tensors so that no
    # host-device synchronisation happens inside the step.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _safe(den, tiny=1e-16):
        return torch.where(den.abs() < tiny, torch.full_like(den, tiny), den)

    def _coefficients(self, group, dots, t):
        """Return (c, theta) from inner products `dots` for one scope unit."""
        coef = group["coef"]
        zero = dots["gg"] * 0
        if coef == "none" or dots.get("first", False):
            return zero, zero
        gg, gpgp = dots["gg"], self._safe(dots["gpgp"])
        gy, dy, yy, gd = dots["gy"], dots["dy"], dots["yy"], dots["gd"]
        if coef == "const":
            return zero + group["cg_const"], zero
        if coef == "ttprp":
            # D_t = -g + beta^PRP D_{t-1} - theta y_{t-1}
            return gy / gpgp, gd / gpgp
        if coef == "prp+":
            return torch.clamp(gy / gpgp, min=0.0), zero
        if coef == "fr":
            return gg / gpgp, zero
        if coef == "hz":
            dys = self._safe(dy)
            lam = group["hz_lambda"]
            return gy / dys - lam * yy * gd / (dys * dys), zero
        if coef == "coba":
            # CoBA (Kobayashi & Iiduka 2020, Alg. 1) writes the direction in
            # gradient sign: d_t = g_t - (M / t^a) gamma_t d_{t-1}, with
            # gamma_t from Eqs. (8)-(12) evaluated on that d. With D = -d:
            # D_t = -g_t - (M / t^a) gamma_t D_{t-1}, and d^T y = -D^T y.
            dgy = self._safe(-dy)          # d_{t-1}^T y in CoBA's convention
            f = group["coba_formula"]
            if f == "hs":
                gamma = gy / dgy
            elif f == "fr":
                gamma = gg / gpgp
            elif f == "prp":
                gamma = gy / gpgp
            elif f == "dy":
                gamma = gg / dgy
            else:  # hz
                lam = group["hz_lambda"]
                gamma = gy / dgy - lam * yy * (-gd) / (dgy * dgy)
            kappa = group["coba_M"] / (t ** group["coba_a"])
            return -kappa * gamma, zero
        raise AssertionError(coef)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.steps += 1
        stats_acc = {"gg": 0.0, "corr": 0.0, "gD": 0.0}

        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            # ---- 1. effective gradients (coupled weight decay) -------------
            grads = []
            for p in params:
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("sparse gradients are not supported")
                if group["weight_decay"] and not group["decoupled"]:
                    g = g.add(p, alpha=group["weight_decay"])
                grads.append(g)

            # ---- 2. inner products for the coefficient -------------------
            units = ([list(range(len(params)))] if group["scope"] == "global"
                     else [[i] for i in range(len(params))])
            coefs = [None] * len(params)
            for unit in units:
                first = any("D_prev" not in self.state[params[i]] for i in unit)
                dev = grads[unit[0]].device
                z = torch.zeros((), device=dev, dtype=torch.float32)
                dots = {k: z.clone() for k in ("gg", "gpgp", "gy", "dy", "yy", "gd")}
                dots["first"] = first
                for i in unit:
                    g = grads[i].float()
                    dots["gg"] += (g * g).sum()
                    if not first:
                        st = self.state[params[i]]
                        gp, Dp = st["g_prev"].float(), st["D_prev"].float()
                        y = g - gp
                        dots["gpgp"] += (gp * gp).sum()
                        dots["gy"] += (g * y).sum()
                        dots["dy"] += (Dp * y).sum()
                        dots["yy"] += (y * y).sum()
                        dots["gd"] += (g * Dp).sum()
                t = self.state[params[unit[0]]].get("step", 0) + 1
                c, theta = self._coefficients(group, dots, t)
                # direction for every tensor in the unit
                Ds = []
                scale = 1.0 if (first and group["first_step_unscaled"]) else 1.0 + group["grad_scale"]
                for i in unit:
                    g = grads[i]
                    D = g.mul(-scale)
                    if not first:
                        st = self.state[params[i]]
                        D.add_(st["D_prev"] * c.to(g.dtype))
                        if group["coef"] == "ttprp":
                            D.sub_((g - st["g_prev"]) * theta.to(g.dtype))
                    Ds.append(D)
                # restart for classical coefficients if not a descent direction
                if group["coef"] in ("prp+", "fr", "hz") and not first:
                    gD = sum((grads[i].float() * Ds[k].float()).sum()
                             for k, i in enumerate(unit))
                    bad = gD >= 0
                    if bool(bad):  # one sync per unit; only in V2 runs
                        self.restarts += 1
                        Ds = [grads[i].mul(-(1.0 + group["grad_scale"]))
                              for i in unit]
                for k, i in enumerate(unit):
                    coefs[i] = Ds[k]

            # ---- 3. momentum, second moment, update ----------------------
            mu, zeta = group["momentum"], group["zeta"]
            for p, g, D in zip(params, grads, coefs):
                st = self.state[p]
                if "step" not in st:
                    st["step"] = 0
                    st["v"] = torch.zeros_like(p)
                    if group["amsgrad"]:
                        st["v_max"] = torch.zeros_like(p)
                    if mu > 0:
                        st["m"] = torch.zeros_like(p)
                st["step"] += 1
                t = st["step"]

                if self.track_stats:
                    gf = g.float()
                    stats_acc["gg"] += float((gf * gf).sum())
                    corr = D.float() + (1.0 + group["grad_scale"]) * gf
                    stats_acc["corr"] += float((corr * corr).sum())
                    stats_acc["gD"] += float((gf * D.float()).sum())
                    if "D_prev" in st:
                        st["D_prev_prev"] = st["D_prev"].clone()

                if mu > 0:
                    st["m"].mul_(mu).add_(D, alpha=1 - mu)
                    m = st["m"]
                    if group["momentum_bias_correction"]:
                        m = m / (1 - mu ** t)
                else:
                    m = D

                s = g if group["moment_source"] == "grad" else D
                st["v"].mul_(zeta).addcmul_(s, s, value=1 - zeta)
                v = st["v"]
                if group["amsgrad"]:
                    torch.maximum(st["v_max"], v, out=st["v_max"])
                    v = st["v_max"]
                if group["v_bias_correction"]:
                    v = v / (1 - zeta ** t)
                denom = v.sqrt().add_(group["eps"])

                upd = m
                if group["project"] and p.dim() >= group["project_min_dim"]:
                    # PVTTCG, Kim et al. 2025, Eqs. (21)-(22) and Algorithm 1
                    # (lines 20-22): the radial component is removed from the
                    # search direction m_t BEFORE the elementwise step size
                    # alpha_t is applied, exactly as published.
                    pf = p.float()
                    nrm2 = (pf * pf).sum().clamp_min(1e-16)
                    upd = upd - p * ((pf * upd.float()).sum() / nrm2).to(p.dtype)

                if group["weight_decay"] and group["decoupled"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.addcdiv_(upd, denom, value=group["lr"])

                # store history for the next step (unprojected direction)
                st["g_prev"] = g.detach().clone()
                st["D_prev"] = D.detach().clone()

        if self.track_stats:
            gg = max(stats_acc["gg"], 1e-30)
            self.last_stats = {
                "grad_norm": math.sqrt(gg),
                "rho": math.sqrt(stats_acc["corr"] / gg),
                "gD_over_gg": stats_acc["gD"] / gg,
                "restarts": self.restarts,
            }
        return loss

    def clear_tracking(self):
        """Free the extra copies kept for conjugacy measurement."""
        for st in self.state.values():
            st.pop("D_prev_prev", None)

    def directions(self):
        """(D_t, D_{t-1}) per parameter, for conjugacy measurement."""
        cur, prev = [], []
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p, {})
                if "D_prev" in st and "D_prev_prev" in st:
                    cur.append(st["D_prev"])
                    prev.append(st["D_prev_prev"])
                else:
                    return None
        return cur, prev


class VTTCGOfficial(Optimizer):
    """Behavioural replica of the public VTTCG implementation.

    Reproduces github.com/kim-hansu/VTTCG optimizers/VTTCG.py (commit
    fdc1a59, identical in its MNIST, GAN and CIFAR folders), including:
      * coefficients computed element-wise with per-tensor norms;
      * the local name `mt` being re-bound, so state['mt'] stays zero and
        the conjugate terms are always multiplied by zero;
      * `vt = beta * vt.add_(...)`, so the stored second moment accumulates
        (1 - beta) * mt**2 without decay;
      * `return` inside the param-group loop (only the first group is
        updated and the closure's loss is not returned).
    Use only for reproduction checks; it is NOT the algorithm in the paper.
    """

    def __init__(self, params, lr=1e-3, beta=0.999, eps=1e-8, weight_decay=0):
        super().__init__(params, dict(lr=lr, beta=beta, eps=eps,
                                      weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["mt"] = group["eps"] * torch.zeros_like(p)
                    state["vt"] = torch.zeros_like(p)
                    state["og"] = group["eps"] * torch.zeros_like(grad)
                    state["max_vt"] = torch.zeros_like(p)
                mt, vt, og, max_vt = (state["mt"], state["vt"], state["og"],
                                      state["max_vt"])
                state["step"] += 1
                beta = group["beta"]
                if group["weight_decay"] != 0:
                    grad = grad.add(p, alpha=group["weight_decay"])
                pastck = (torch.sqrt(torch.sum(torch.pow(state["og"], 2)))
                          * torch.sqrt(torch.sum(torch.pow(state["og"], 2))))
                if pastck < 1e-16:
                    pastck = 1e-16
                yk = grad.sub(og)
                betaprp = grad * yk / pastck
                theta = grad * mt / pastck
                mt = -grad + betaprp * mt - theta * yk
                vt = beta * vt.add_((1 - beta) * torch.square(mt), alpha=1)
                torch.maximum(max_vt, vt, out=max_vt)
                lr_t = group["lr"] * (math.sqrt(1.0 - math.pow(beta, state["step"])))
                posts = 1 / (torch.sqrt(max_vt) + group["eps"])
                step_size = posts * lr_t
                p.add_(mt * step_size, alpha=1)
                og.copy_(grad)
            return None
        return None
