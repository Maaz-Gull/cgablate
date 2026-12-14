"""Optimizer presets, ablation variants and hyperparameter search spaces.

Every published method is expressed as UnifiedCG settings (see optim.py).
Sources for each preset are given inline; where a paper and its public code
disagree, the preset follows the code that produced the published results and
the alternative is available as an option.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Dict, Tuple

import torch

from .optim import UnifiedCG, VTTCGOfficial

BASELINES = ("sgd", "adam", "amsgrad", "adamw")
CG_METHODS = ("coba", "scg", "vttcg", "pvttcg")
VARIANTS = ("V0", "V1", "V2-prp", "V2-fr", "V2-hz", "V3", "V4")

# --------------------------------------------------------------------------- #
# Published presets (component settings, before tuning)
# --------------------------------------------------------------------------- #
PRESETS: Dict[str, dict] = {
    # Kobayashi & Iiduka 2020, Algorithm 1: CG direction fed into AMSGrad's
    # first moment; second moment from the raw gradient; no bias correction.
    "coba": dict(coef="coba", coba_formula="hz", coba_M=1e-2, coba_a=1 + 1e-4,
                 hz_lambda=2.0, momentum=0.9, zeta=0.999,
                 moment_source="grad", amsgrad=True),
    # Sato, Izumi & Iiduka 2024 (JMLR), public code optimizer/SCGAdam.py:
    # D = -(1+gamma) g + delta D_prev (note: + sign in code, - in paper Eq. 2),
    # Adam with bias correction, second moment from the raw gradient.
    # Best CIFAR-100 setting in the paper: gamma = 0.1, delta = 1e-3.
    "scg": dict(coef="const", grad_scale=0.1, cg_const=1e-3, momentum=0.9,
                momentum_bias_correction=True, zeta=0.999,
                moment_source="grad", amsgrad=False, v_bias_correction=True,
                first_step_unscaled=True),
    # Kim et al. 2023, Eqs. (11)-(18): TTPRP direction, no separate momentum,
    # second moment from the direction, AMSGrad max, lr * sqrt(1 - beta^t).
    "vttcg": dict(coef="ttprp", momentum=0.0, zeta=0.999,
                  moment_source="dir", amsgrad=True, v_bias_correction=True),
    # Kim et al. 2025, Eq. (21): VTTCG plus removal of the radial component.
    "pvttcg": dict(coef="ttprp", momentum=0.0, zeta=0.999,
                   moment_source="dir", amsgrad=True, v_bias_correction=True,
                   project=True),
}


def variant_settings(method: str, variant: str) -> dict:
    """Component settings for one (method, variant) pair."""
    if method not in PRESETS:
        raise ValueError(f"unknown CG method {method}")
    s = copy.deepcopy(PRESETS[method])
    if variant == "V0":
        return s
    if variant == "V1":            # conjugate term off
        s.update(coef="none", grad_scale=0.0)
        return s
    if variant.startswith("V2-"):  # classical coefficient, two-term
        s["coef"] = {"V2-prp": "prp+", "V2-fr": "fr", "V2-hz": "hz"}[variant]
        return s
    if variant == "V3":            # swap the source of the second moment
        s["moment_source"] = "dir" if s["moment_source"] == "grad" else "grad"
        return s
    if variant == "V4":            # momentum averaging off
        if s.get("momentum", 0.0) == 0.0:
            raise ValueError(f"V4 does not apply to {method} (no momentum)")
        s["momentum"] = 0.0
        return s
    raise ValueError(f"unknown variant {variant}")


def valid_variants(method: str):
    if method in BASELINES:
        return ["V0"]
    out = list(VARIANTS)
    if PRESETS[method].get("momentum", 0.0) == 0.0:
        out.remove("V4")
    return out


# --------------------------------------------------------------------------- #
# Search spaces (Appendix A of the paper draft)
# --------------------------------------------------------------------------- #
def _logu(rng, lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def sample_hparams(method: str, variant: str, rng: random.Random,
                   lr_only_from: dict | None = None) -> dict:
    """Draw one configuration. If `lr_only_from` is given (reduced protocol),
    copy every hyperparameter from it and re-sample only the learning rate."""
    lr_range = (1e-4, 1.0) if method == "sgd" else (1e-5, 1e-1)
    if lr_only_from is not None:
        h = dict(lr_only_from)
        h["lr"] = _logu(rng, *lr_range)
        return h
    h = {"lr": _logu(rng, *lr_range)}
    if method == "adamw":
        h["weight_decay"] = _logu(rng, 1e-4, 1e-1)
    else:
        h["weight_decay"] = _logu(rng, 1e-6, 1e-2)
    if method == "sgd":
        h["momentum"] = rng.uniform(0.8, 0.99)
        return h
    if method in ("adam", "amsgrad", "adamw"):
        h["momentum"] = rng.uniform(0.8, 0.95)
        h["zeta"] = rng.choice([0.99, 0.999])
        return h
    if method == "vttcg_official":   # optional reproduction config
        h["zeta"] = 1 - _logu(rng, 1e-4, 1e-2)
        return h
    s = variant_settings(method, variant)
    if s.get("momentum", 0.0) > 0:
        h["momentum"] = rng.uniform(0.8, 0.95)
    if method in ("vttcg", "pvttcg"):
        h["zeta"] = 1 - _logu(rng, 1e-4, 1e-2)      # beta in 0.99..0.9999
    if s["coef"] == "coba":
        h["coba_M"] = _logu(rng, 1e-5, 1e-2)
        h["coba_a"] = 1 + rng.choice([1e-7, 1e-6, 1e-5, 1e-4])
    if method == "scg" and variant != "V1":
        h["grad_scale"] = _logu(rng, 1e-3, 1.0)
        if s["coef"] == "const":
            h["cg_const"] = _logu(rng, 1e-4, 0.5)
    return h


def published_hparams(method: str) -> dict:
    """Defaults used in the original papers (for reproduction runs)."""
    return {
        "sgd": dict(lr=0.1, momentum=0.9, weight_decay=5e-4),
        "adam": dict(lr=1e-3, momentum=0.9, zeta=0.999, weight_decay=0.0),
        "amsgrad": dict(lr=1e-3, momentum=0.9, zeta=0.999, weight_decay=0.0),
        "adamw": dict(lr=1e-3, momentum=0.9, zeta=0.999, weight_decay=1e-2),
        # IMDb settings published by the authors:
        # CoBA (Kobayashi & Iiduka, text classification): alpha = 1e-2, beta1 = 0.9,
        #   beta2 = 0.999, lambda = 2, M = 1e-4, a = 1 + 1e-5
        "coba": dict(lr=1e-2, momentum=0.9, zeta=0.999, coba_M=1e-4, coba_a=1 + 1e-5),
        # SCG (Sato et al., JMLR, App. A.6.1, SCGAdam-C on IMDb): alpha = 1e-3,
        #   beta = 0.9, theta = 0.999, gamma = 1, delta = 1e-2
        "scg": dict(lr=1e-3, momentum=0.9, zeta=0.999, grad_scale=1.0, cg_const=1e-2),
        # VTTCG (Kim et al. 2023) and PVTTCG (Kim et al. 2025): alpha = 1e-3, beta = 0.999
        "vttcg": dict(lr=1e-3, zeta=0.999),
        "pvttcg": dict(lr=1e-3, zeta=0.999),
        "vttcg_official": dict(lr=1e-3, zeta=0.999),
    }[method]


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #
def build_optimizer(method: str, variant: str, params, hp: dict,
                    track_stats: bool = False):
    hp = dict(hp)
    lr = hp.pop("lr")
    wd = hp.pop("weight_decay", 0.0)
    if method == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=hp.get("momentum", 0.9),
                               nesterov=True, weight_decay=wd)
    if method in ("adam", "amsgrad"):
        return torch.optim.Adam(params, lr=lr,
                                betas=(hp.get("momentum", 0.9), hp.get("zeta", 0.999)),
                                weight_decay=wd, amsgrad=(method == "amsgrad"))
    if method == "adamw":
        return torch.optim.AdamW(params, lr=lr,
                                 betas=(hp.get("momentum", 0.9), hp.get("zeta", 0.999)),
                                 weight_decay=wd)
    if method == "vttcg_official":
        return VTTCGOfficial(params, lr=lr, beta=hp.get("zeta", 0.999),
                             weight_decay=wd)
    s = variant_settings(method, variant)
    for k in ("momentum", "zeta", "coba_M", "coba_a", "grad_scale", "cg_const"):
        if k in hp:
            s[k] = hp[k]
    # settings that define the variant always win over inherited values
    if variant == "V1":
        s["grad_scale"] = 0.0
    if variant == "V4":
        s["momentum"] = 0.0
    return UnifiedCG(params, lr=lr, weight_decay=wd, track_stats=track_stats, **s)


def config_name(method: str, variant: str) -> str:
    return method if method in BASELINES or method == "vttcg_official" else f"{method}-{variant}"


def all_configs():
    out = [(m, "V0") for m in BASELINES]
    for m in CG_METHODS:
        out += [(m, v) for v in valid_variants(m)]
    return out
