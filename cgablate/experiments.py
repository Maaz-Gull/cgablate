"""Experiments of the paper beyond the main IMDb tuning protocol, and the report.

Each experiment is resumable: finished runs are skipped when the command is
run again. Results go under <root>/<task>/<experiment>/ and `report` writes
<root>/report/summary.md and the figures of the paper.

    python -m cgablate.experiments fast10        --root R  # IMDb, 10 seeds (Sec. 5.4, 5.6, 5.8)
    python -m cgablate.experiments repro         --root R  # VTTCG on MNIST, published setup (Sec. 5.2)
    python -m cgablate.experiments defaults      --root R  # published hyperparameters, constant LR (Sec. 5.5)
    python -m cgablate.experiments kappa_control --root R  # positive control for kappa (Sec. 5.7)
    python -m cgablate.experiments diagnostics   --root R  # projected kappa, cosine, noise in y (Sec. 5.7, 6)
    python -m cgablate.experiments samehp        --root R  # V1 at the V0 setting, IMDb and CIFAR-10 (Sec. 5.4, 5.9)
    python -m cgablate.experiments batch         --root R  # batch sizes 256 and 1024 (Sec. 5.10)
    python -m cgablate.experiments cifar10       --root R  # ResNet-18 on CIFAR-10 (Sec. 5.9)
    python -m cgablate.experiments momentum      --root R  # CIFAR-10: V1 + momentum at the V0 setting (Sec. 5.9)
    python -m cgablate.experiments budget        --root R  # 24 tuning trials instead of 12 (Sec. 7)
    python -m cgablate.experiments report        --root R  # tables and figures
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import zlib

import numpy as np

from . import study
from .registry import BASELINES, CG_METHODS, config_name, published_hparams, sample_hparams

IMDB = "imdb_lstm"
MAIN_CFGS = [(m, "V0") for m in BASELINES] + [(m, v) for m in CG_METHODS for v in ("V0", "V1")]


def _load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _best_hp(root, task, name):
    r = _load(os.path.join(root, task, "tune", name, "best.json"))
    if r is None:
        raise SystemExit(f"missing tuned setting {name}: run the main study first "
                         f"({os.path.join(root, task, 'tune', name, 'best.json')})")
    return r["hp"]


def _job(task, method, variant, hp, seed, out, epochs, kw, phase="final", extra=()):
    argv = study._common_argv(task, kw) + [
        "--method", method, "--variant", variant, "--seed", str(seed),
        "--hp", json.dumps(hp), "--epochs", str(epochs), "--phase", phase,
        "--out", out, *[str(e) for e in extra]]
    return (f"{config_name(method, variant)} s{seed}", out, argv)


# --------------------------------------------------------------------------- #
# More seeds on IMDb, and ResNet-18 on CIFAR-10
# --------------------------------------------------------------------------- #
def exp_fast10(root, parallel, kw):
    study.run_protocol("fast10", root, parallel=parallel, **kw)


def exp_cifar10(root, parallel, kw):
    study.run_protocol("cifar10", root, parallel=parallel, **kw)


# --------------------------------------------------------------------------- #
# Reproduce VTTCG's published MNIST result (Kim et al. 2023, Fig. 1b)
# --------------------------------------------------------------------------- #
REPRO_CFGS = [("vttcg", "V0"), ("vttcg_official", "V0"), ("vttcg", "V1"),
              ("pvttcg", "V0"), ("pvttcg", "V1"), ("adam", "V0"), ("amsgrad", "V0")]
REPRO = dict(task="mnist_cnn", epochs=100, batch=128, seeds=[0, 1, 2])
# Values read from Fig. 1b of Kim et al. (2023), batch size 128, test accuracy
# at epoch 100 (single runs; read from the plot, about +-0.3 points).
REPRO_PUBLISHED = {"vttcg": 99.2, "amsgrad": 98.3, "adam": 91.3}


def exp_repro(root, parallel, kw):
    t = REPRO["task"]
    jobs = []
    for m, v in REPRO_CFGS:
        hp = {"lr": 1e-3}
        if m in ("vttcg", "pvttcg", "vttcg_official"):
            hp["zeta"] = 0.999
        else:
            hp.update(momentum=0.9, zeta=0.999, weight_decay=0.0)
        for s in REPRO["seeds"]:
            out = os.path.join(root, t, "repro", config_name(m, v), f"seed{s}.json")
            jobs.append(_job(t, m, v, hp, s, out, REPRO["epochs"], kw,
                             extra=["--schedule", "constant", "--batch-size", REPRO["batch"],
                                    "--conj-every", 0]))
    study._run_jobs(jobs, parallel, "reproduction check: simple CNN on MNIST (Kim et al. 2023)")


# --------------------------------------------------------------------------- #
# Published hyperparameters with a constant learning rate
# --------------------------------------------------------------------------- #
DEFAULTS = dict(epochs=20, seeds=[0, 1, 2])


def exp_defaults(root, parallel, kw):
    jobs = []
    cfgs = [(m, v) for m in CG_METHODS for v in ("V0", "V1")] + [("adam", "V0"), ("amsgrad", "V0")]
    for m, v in cfgs:
        hp = dict(published_hparams(m))
        for s in DEFAULTS["seeds"]:
            out = os.path.join(root, IMDB, "defaults", config_name(m, v), f"seed{s}.json")
            jobs.append(_job(IMDB, m, v, hp, s, out, DEFAULTS["epochs"], kw,
                             extra=["--schedule", "constant", "--conj-every", 500]))
    study._run_jobs(jobs, parallel, "published hyperparameters, constant learning rate (IMDb)")


# --------------------------------------------------------------------------- #
# Projected kappa, cosine, kappa > 1, and sampling noise in y
# --------------------------------------------------------------------------- #
def exp_diagnostics(root, parallel, kw, topk=5):
    jobs = []
    for m, v in MAIN_CFGS:
        name = config_name(m, v)
        hp = _best_hp(root, IMDB, name)
        out = os.path.join(root, IMDB, "diagnostics", name, "seed0.json")
        jobs.append(_job(IMDB, m, v, hp, 0, out, 20, kw,
                         extra=["--conj-every", 500, "--conj-topk", topk,
                                "--ynoise-every", 500]))
    study._run_jobs(jobs, min(parallel, 2), "diagnostics: projected kappa and noise in y (IMDb)")


# --------------------------------------------------------------------------- #
# Positive control: can kappa detect conjugacy when it exists?
# --------------------------------------------------------------------------- #
def exp_kappa_control(root, parallel, kw, n=256, iters=30, topk=5, seed=0):
    import torch
    import torch.nn.functional as F
    from . import data as D
    from .conjugacy import _hvp_safe, conjugacy_extended
    from .models import LSTMClassifier

    out_path = os.path.join(root, IMDB, "kappa_control", "results.json")
    if _load(out_path) and _load(out_path).get("complete"):
        print(f"skip (done): {out_path}")
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    dev = torch.device(kw.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    res = {"n": n, "iters": iters, "topk": topk}

    # (a) exact linear CG on a quadratic: kappa must be ~0
    torch.manual_seed(seed)
    d = 400
    Q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    A = Q @ torch.diag(torch.logspace(-2, 2, d, dtype=torch.float64)) @ Q.T
    b = torch.randn(d, dtype=torch.float64)
    x = torch.zeros(d, dtype=torch.float64)
    r = b - A @ x
    p = r.clone()
    kq = []
    for _ in range(25):
        Ap = A @ p
        a = (r @ r) / (p @ Ap)
        x = x + a * p
        r_new = r - a * Ap
        p_new = r_new + (r_new @ r_new) / (r @ r) * p
        kq.append(float(abs(p_new @ A @ p) / math.sqrt((p_new @ A @ p_new) * (p @ A @ p))))
        r, p = r_new, p_new
    res["quadratic_cg_kappa"] = kq
    print(f"quadratic, exact CG: median kappa {np.median(kq):.2e}")

    # (b) the IMDb LSTM: full-batch nonlinear CG vs gradient descent vs
    #     mini-batch CG, all with an exact line search, kappa from the same batch
    tr, va, te, vocab = D.imdb_loaders(os.path.join(kw.get("data", "data"), "imdb"), 64, seed,
                                       subset=kw.get("subset"))
    xs, ys = [], []
    for xb, yb in tr:
        xs.append(xb)
        ys.append(yb)
        if sum(len(t) for t in ys) >= n:
            break
    X, Y = torch.cat(xs)[:n].to(dev), torch.cat(ys)[:n].to(dev)

    torch.manual_seed(seed)
    base = LSTMClassifier(vocab).to(dev)
    # short warm-up with Adam so that the control starts away from the
    # initialisation, as the measurements in the main study do
    opt = torch.optim.Adam(base.parameters(), lr=1e-3)
    base.train()
    for k, (xb, yb) in enumerate(tr):
        if k >= 100:
            break
        opt.zero_grad()
        F.cross_entropy(base(xb.to(dev)), yb.to(dev)).backward()
        opt.step()
    state0 = {k: v.detach().clone() for k, v in base.state_dict().items()}

    def dot(a, b):
        return float(sum((u.double() * v.double()).sum() for u, v in zip(a, b)))

    def run(method, batch_fn):
        model = LSTMClassifier(vocab).to(dev)
        model.load_state_dict(state0)
        model.eval()
        params = [q for q in model.parameters() if q.requires_grad]

        def loss_grad(batch, create=False):
            with _hvp_safe(), torch.enable_grad():
                loss = F.cross_entropy(model(batch[0]), batch[1])
                g = torch.autograd.grad(loss, params, create_graph=create)
            return loss, g

        def phi_prime(alpha, dvec, batch):
            with torch.no_grad():
                for q, dd in zip(params, dvec):
                    q.add_(dd, alpha=alpha)
            loss, g = loss_grad(batch)
            with torch.no_grad():
                for q, dd in zip(params, dvec):
                    q.sub_(dd, alpha=alpha)
            return float(loss.detach()), dot([t.detach() for t in g], dvec)

        def curvature(dvec, batch):
            with _hvp_safe(), torch.enable_grad():
                loss = F.cross_entropy(model(batch[0]), batch[1])
                g = torch.autograd.grad(loss, params, create_graph=True)
                hd = torch.autograd.grad(g, params, grad_outputs=dvec)
            return dot(dvec, hd)

        def phi_value(s, dvec, batch):
            # loss only (no gradient), used by the line search
            with torch.no_grad():
                for q, dd in zip(params, dvec):
                    q.add_(dd, alpha=s)
                with _hvp_safe():
                    v = float(F.cross_entropy(model(batch[0]), batch[1]))
                for q, dd in zip(params, dvec):
                    q.sub_(dd, alpha=s)
            return v if math.isfinite(v) else float("inf")

        recs, d_prev, g_prev = [], None, None
        for it in range(iters):
            batch = batch_fn(it)
            loss, g = loss_grad(batch)
            g = [t.detach() for t in g]
            if d_prev is None or method == "gd":
                dvec = [-t for t in g]
            else:  # PRP+ with restart
                y = [a - b for a, b in zip(g, g_prev)]
                beta = max(0.0, dot(g, y) / max(dot(g_prev, g_prev), 1e-30))
                dvec = [-a + beta * b for a, b in zip(g, d_prev)]
                if dot(g, dvec) >= 0:
                    dvec = [-t for t in g]

            # conjugacy of the new direction d_k with the previous one d_{k-1},
            # with the Hessian of the measurement batch at x_k, i.e. BEFORE the
            # step along d_k is taken (fix B)
            if d_prev is not None:
                r_ = conjugacy_extended(model, params, F.cross_entropy, (X, Y),
                                        dvec, d_prev,
                                        topk=topk if it % 5 == 0 else 0, iters=10)
                r_.pop("_eig", None)
                r_.update(it=it, loss=float(loss.detach()))

            # exact line search: minimise phi(alpha) = f(x + alpha d) along d.
            # Expand while the loss keeps falling, then golden-section search;
            # this also works when phi is concave at alpha = 0.
            gd0 = dot(g, dvec)
            f0 = float(loss.detach())
            c = curvature(dvec, batch)
            nd = math.sqrt(max(dot(dvec, dvec), 1e-30))
            phi = lambda s: phi_value(s, dvec, batch)
            a = -gd0 / c if c > 0 else 1e-2 / nd
            fa = phi(a)
            while fa > f0 and a > 1e-12:          # too far: shrink
                a *= 0.5
                fa = phi(a)
            expanded = False
            for _ in range(30):                    # still going down: expand
                f2 = phi(2 * a)
                if f2 >= fa:
                    break
                a, fa, expanded = 2 * a, f2, True
            lo, hi = (a / 2 if expanded else 0.0), 2 * a
            gr = (math.sqrt(5) - 1) / 2
            x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
            f1, f2 = phi(x1), phi(x2)
            for _ in range(25):                    # golden-section search
                if f1 < f2:
                    hi, x2, f2 = x2, x1, f1
                    x1 = hi - gr * (hi - lo)
                    f1 = phi(x1)
                else:
                    lo, x1, f1 = x1, x2, f2
                    x2 = lo + gr * (hi - lo)
                    f2 = phi(x2)
            alpha = x1 if f1 < f2 else x2
            if phi(alpha) > f0:
                alpha = 0.0
            # how exact was the line search: phi'(alpha) / phi'(0), near 0 if exact
            _, dp = phi_prime(alpha, dvec, batch)
            exact = dp / gd0 if gd0 != 0 else float("nan")

            with torch.no_grad():
                for q, dd in zip(params, dvec):
                    q.add_(dd, alpha=alpha)
            if d_prev is not None:
                r_.update(alpha=alpha, curvature=c, linesearch_ratio=exact)
                recs.append(r_)
            d_prev, g_prev = [t.detach() for t in dvec], g
        return recs

    full = lambda it: (X, Y)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    mini = lambda it: (X[perm[(it * 64) % n:(it * 64) % n + 64]],
                       Y[perm[(it * 64) % n:(it * 64) % n + 64]])
    for name, method, fn in (("fullbatch_cg", "cg", full), ("fullbatch_gd", "gd", full),
                             ("minibatch_cg", "cg", mini)):
        print(f"kappa control: {name} ({iters} iterations) ...", flush=True)
        res[name] = run(method, fn)
        ks = [r_["kappa"] for r_ in res[name]]
        cs = [r_["cosine"] for r_ in res[name]]
        ls = [abs(r_["linesearch_ratio"]) for r_ in res[name]]
        print(f"  median kappa {np.median(ks):.3f}, median cosine {np.median(cs):.3f}, "
              f"median |phi'(alpha)/phi'(0)| {np.median(ls):.3f}", flush=True)
    res["complete"] = True
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)


# --------------------------------------------------------------------------- #
# V1 at exactly the hyperparameters selected for V0: separates the effect of
# the conjugate term from the outcome of tuning V0 and V1 separately
# --------------------------------------------------------------------------- #
CIFAR = "cifar10_resnet18"
SAMEHP = {IMDB: dict(methods=("coba", "scg"), seeds=list(range(10)), epochs=20, parallel=None),
          CIFAR: dict(methods=("coba", "scg", "pvttcg"), seeds=[0, 1, 2], epochs=20, parallel=2)}


def _samehp_jobs(root, task, methods, seeds, epochs, kw, folder, extra_hp=None):
    jobs = []
    for m in methods:
        hp = dict(_best_hp(root, task, config_name(m, "V0")), **(extra_hp or {}))
        for s in seeds:
            out = os.path.join(root, task, folder, config_name(m, "V1"), f"seed{s}.json")
            jobs.append(_job(task, m, "V1", hp, s, out, epochs, kw, extra=["--conj-every", 500]))
    return jobs


def exp_samehp(root, parallel, kw):
    for task, c in SAMEHP.items():
        if not os.path.isdir(os.path.join(root, task, "tune")):
            print(f"skip {task}: run its main study first", flush=True)
            continue
        jobs = _samehp_jobs(root, task, c["methods"], c["seeds"], c["epochs"], kw, "samehp")
        study._run_jobs(jobs, min(parallel, c["parallel"] or parallel),
                        f"{task}: V1 at the V0 setting")


def exp_momentum(root, parallel, kw):
    """CIFAR-10: VTTCG and PVTTCG without the conjugate term but with plain
    momentum (mu = 0.9), at the V0 setting. VTTCG and PVTTCG have no momentum,
    so V1 removes their only memory term; this checks whether that memory, not
    the conjugate term, explains a difference."""
    jobs = _samehp_jobs(root, CIFAR, ("vttcg", "pvttcg"), [0, 1, 2], 20, kw, "samehp_mom",
                        extra_hp={"momentum": 0.9})
    study._run_jobs(jobs, min(parallel, 2), f"{CIFAR}: V1 + momentum at the V0 setting")


# --------------------------------------------------------------------------- #
# Larger batches: does the harm of a large conjugate term shrink?
# --------------------------------------------------------------------------- #
BATCH = dict(sizes=[256, 1024], cfgs=[("adam", "V0"), ("vttcg", "V0"), ("vttcg", "V1"),
                                      ("pvttcg", "V0"), ("pvttcg", "V1")],
             trials=6, tune_epochs=5, epochs=20, seeds=[0, 1, 2])


def exp_batch(root, parallel, kw):
    for bs in BATCH["sizes"]:
        base = os.path.join(root, IMDB, f"batch{bs}")
        steps = 22500 // bs * BATCH["epochs"]
        every = max(20, steps // 30)
        jobs = []
        for m, v in BATCH["cfgs"]:
            name = config_name(m, v)
            inherit = _best_hp(root, IMDB, name)
            for k in range(BATCH["trials"]):
                rng = random.Random(zlib.crc32(f"bs{bs}|{name}|{k}".encode()))
                hp = sample_hparams(m, v, rng, lr_only_from=inherit)
                out = os.path.join(base, "tune", name, f"trial{k}.json")
                jobs.append(_job(IMDB, m, v, hp, 0, out, BATCH["tune_epochs"], kw, phase="tune",
                                 extra=["--batch-size", bs, "--prune-dir",
                                        os.path.join(base, "tune", name)]))
        study._run_jobs(jobs, parallel, f"batch size {bs}: learning-rate tuning")
        jobs = []
        for m, v in BATCH["cfgs"]:
            name = config_name(m, v)
            trials = [_load(os.path.join(base, "tune", name, f"trial{k}.json"))
                      for k in range(BATCH["trials"])]
            best = max((t for t in trials if t), key=lambda t: t.get("best_val_acc", -1)
                       if math.isfinite(t.get("best_val_acc", float("nan"))) else -1)
            for s in BATCH["seeds"]:
                out = os.path.join(base, "final", name, f"seed{s}.json")
                jobs.append(_job(IMDB, m, v, best["hp"], s, out, BATCH["epochs"], kw,
                                 extra=["--batch-size", bs, "--conj-every", every,
                                        "--ynoise-every", every]))
        study._run_jobs(jobs, parallel, f"batch size {bs}: final runs")


# --------------------------------------------------------------------------- #
# Twice the tuning budget (24 trials for baselines and V0, 12 for V1)
# --------------------------------------------------------------------------- #
BUDGET = dict(trials=24, variant_trials=12, tune_epochs=5, epochs=20, seeds=[0, 1, 2])


def exp_budget(root, parallel, kw):
    broot = os.path.join(root, "budget24")
    tdir = lambda r, name: os.path.join(r, IMDB, "tune", name)
    # trials 0-11 are identical to the main study (same random seed per trial)
    for m, v in MAIN_CFGS:
        if v != "V0":
            continue
        name = config_name(m, v)
        os.makedirs(tdir(broot, name), exist_ok=True)
        for f in glob.glob(os.path.join(tdir(root, name), "trial*.json")):
            dst = os.path.join(tdir(broot, name), os.path.basename(f))
            if not os.path.exists(dst):
                shutil.copy(f, dst)
    first = [(m, v) for m, v in MAIN_CFGS if v == "V0"]
    rest = [(m, v) for m, v in MAIN_CFGS if v != "V0"]
    jobs, meta = [], []
    for m, v in first:
        j, info = study._trial_jobs(IMDB, m, v, BUDGET["trials"], BUDGET["tune_epochs"], False,
                                    broot, True, kw)
        jobs += j
        meta.append((m, v, info))
    study._run_jobs(jobs, parallel, "budget x2: tuning baselines and V0 (24 trials)")
    for m, v, info in meta:
        study._write_best(IMDB, m, v, broot, BUDGET["trials"], BUDGET["tune_epochs"], False)
    # V1 re-uses the main study's trials when its V0 setting did not change
    for m, v in rest:
        name, n0 = config_name(m, v), config_name(m, "V0")
        same = _best_hp(broot, IMDB, n0) == _best_hp(root, IMDB, n0)
        os.makedirs(tdir(broot, name), exist_ok=True)
        if same:
            for f in glob.glob(os.path.join(tdir(root, name), "trial*.json")):
                dst = os.path.join(tdir(broot, name), os.path.basename(f))
                if not os.path.exists(dst):
                    shutil.copy(f, dst)
    jobs, meta = [], []
    for m, v in rest:
        j, info = study._trial_jobs(IMDB, m, v, BUDGET["variant_trials"], BUDGET["tune_epochs"],
                                    True, broot, True, kw)
        jobs += j
        meta.append((m, v, info))
    study._run_jobs(jobs, parallel, "budget x2: tuning V1 (12 learning-rate trials)")
    for m, v, info in meta:
        study._write_best(IMDB, m, v, broot, BUDGET["variant_trials"], BUDGET["tune_epochs"],
                          info["inherit"])
    jobs = []
    for m, v in MAIN_CFGS:
        jobs += study._final_jobs(IMDB, m, v, BUDGET["seeds"], broot, BUDGET["epochs"], kw)
    study._run_jobs(jobs, parallel, "budget x2: final runs (3 seeds)")
    while True:
        redo = study._fallback_diverged(IMDB, MAIN_CFGS, broot, BUDGET["seeds"])
        if not redo:
            break
        jobs = []
        for m, v in redo:
            jobs += study._final_jobs(IMDB, m, v, BUDGET["seeds"], broot, BUDGET["epochs"], kw)
        study._run_jobs(jobs, parallel, "budget x2: re-running diverged settings")


# --------------------------------------------------------------------------- #
# report: every table and figure the revised paper needs
# --------------------------------------------------------------------------- #
def _runs(folder):
    out = {}
    for f in glob.glob(os.path.join(folder, "*", "seed*.json")):
        r = _load(f)
        if r and r.get("complete"):
            out.setdefault(r["config"], {})[r["seed"]] = r
    return out


def _acc(r, chance=50.0):
    a = r.get("test_acc_at_best_val", float("nan"))
    return 100 * a if math.isfinite(a) else chance


def _failed(r, chance=50.0, margin=10.0):
    bv = r.get("best_val_acc", float("nan"))
    return bool(r.get("diverged")) or not math.isfinite(bv) or 100 * bv < chance + margin


def _ci(a):
    from scipy import stats
    a = np.asarray(a, float)
    if len(a) < 2:
        return float(a.mean()) if len(a) else float("nan"), float("nan")
    return float(a.mean()), float(stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a)))


def _fmt(a):
    m, h = _ci(a)
    return f"{m:.2f} ± {h:.2f}" if math.isfinite(h) else (f"{m:.2f}" if math.isfinite(m) else "-")


def _paired(runs, m, chance=50.0):
    from scipy import stats
    c0, c1 = f"{m}-V0", f"{m}-V1"
    if c0 not in runs or c1 not in runs:
        return None
    seeds = sorted(set(runs[c0]) & set(runs[c1]))
    if len(seeds) < 2:
        return None
    a0 = np.array([_acc(runs[c0][s], chance) for s in seeds])
    a1 = np.array([_acc(runs[c1][s], chance) for s in seeds])
    d = a0 - a1
    p = float(stats.ttest_rel(a0, a1).pvalue) if np.std(d) > 0 else 1.0
    ok = [s for s in seeds if not _failed(runs[c0][s], chance) and not _failed(runs[c1][s], chance)]
    dok = [_acc(runs[c0][s], chance) - _acc(runs[c1][s], chance) for s in ok]
    return dict(n=len(seeds), v0=list(a0), v1=list(a1), diff=_ci(d), p=p,
                diff_ok=float(np.mean(dok)) if dok else float("nan"), n_ok=len(ok))


def _median_conj(rs, key, half=True):
    vals = []
    for r in rs:
        tot = r["epochs"] * r["steps_per_epoch"]
        for x in r.get("conjugacy", []):
            if (not half or x["step"] >= tot / 2) and key in x and x[key] is not None \
                    and isinstance(x[key], (int, float)) and math.isfinite(x[key]):
                vals.append(x[key])
    return vals


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.edgecolor": "#52514e",
        "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42})
    return plt


C_ON, C_OFF, INK, INK2 = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
METHOD_COLORS = {"sgd": "#52514e", "adam": "#1baf7a", "amsgrad": "#eda100", "adamw": "#e87ba4",
                 "coba": "#2a78d6", "scg": "#eb6834", "vttcg": "#6250d6", "pvttcg": "#e34948"}
NICE = {"sgd": "SGD", "adam": "Adam", "amsgrad": "AMSGrad", "adamw": "AdamW", "coba": "CoBA",
        "scg": "SCG", "vttcg": "VTTCG", "pvttcg": "PVTTCG"}


def _fig_curves(runs, path, title_task="IMDb"):
    """Validation accuracy curves, mean and 95% CI band."""
    from scipy import stats
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    groups = [(axes[0], lambda c: "-" not in c or c.endswith("-V0"), "Baselines and published methods (V0)"),
              (axes[1], lambda c: c.endswith("-V0") or c.endswith("-V1"), "Conjugate term on (V0, solid) and off (V1, dashed)")]
    lo_all, hi_all = [], []
    for ax, keep, title in groups:
        for c in sorted(runs):
            if not keep(c):
                continue
            hs = [r["history"] for r in runs[c].values() if r["history"]]
            if not hs:
                continue
            n = min(len(h) for h in hs)
            acc = np.array([[e["val_acc"] for e in h[:n]] for h in hs]) * 100
            ep = np.arange(1, n + 1)
            mu = acc.mean(0)
            half = (stats.t.ppf(0.975, len(hs) - 1) * acc.std(0, ddof=1) / math.sqrt(len(hs))
                    if len(hs) > 1 else np.zeros(n))
            lo_all.append(float(np.min(mu - half)))
            hi_all.append(float(np.max(mu + half)))
            m = c.split("-")[0]
            col = METHOD_COLORS.get(m, INK2)
            ls = "--" if c.endswith("-V1") else "-"
            lab = NICE.get(m, m) + (" V1" if c.endswith("-V1") else (" V0" if c.endswith("-V0") else ""))
            ax.plot(ep, mu, ls, color=col, lw=1.6, label=lab)
            ax.fill_between(ep, mu - half, mu + half, color=col, alpha=0.12, lw=0)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("epoch")
    if lo_all:   # y-limits from the data, so no task's curves are cut off
        lo, hi = max(0.0, min(lo_all) - 2), min(100.0, max(hi_all) + 2)
        axes[0].set_ylim(lo, hi)
    axes[0].set_ylabel(f"validation accuracy (%), {title_task}")
    axes[0].legend(fontsize=7, ncol=2, loc="lower right")
    axes[1].legend(fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path[:-4] + ".png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def _fig_v0v1(pairs, base_mean, path, ylabel="Test accuracy (%)", base_name="Adam"):
    plt = _style()
    from matplotlib.lines import Line2D
    ms = [m for m in CG_METHODS if pairs.get(m)]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    x = np.arange(len(ms))
    for off, key, col, mk, lab in ((-0.14, "v0", C_ON, "o", "V0: conjugate term on"),
                                   (0.14, "v1", C_OFF, "s", "V1: conjugate term off")):
        mu = [_ci(pairs[m][key])[0] for m in ms]
        h = [_ci(pairs[m][key])[1] for m in ms]
        med = [float(np.median(pairs[m][key])) for m in ms]
        ax.errorbar(x + off, mu, yerr=h, fmt=mk, color=col, ms=6, lw=1.5, capsize=3,
                    mec="white", mew=1.0, label=lab, zorder=3)
        ax.scatter(x + off, med, marker="_", s=90, color=INK, lw=1.2, zorder=4)
    if base_mean is not None:
        ax.axhline(base_mean, color=INK2, lw=1, ls="--")
        ax.text(len(ms) - 0.55, base_mean + 0.6, f"{base_name} ({base_mean:.2f})", color=INK2,
                ha="right", va="bottom", fontsize=8)
    ax.set_xticks(x, [NICE[m] for m in ms])
    ax.set_xlim(-0.5, len(ms) - 0.5)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    hd, lb = ax.get_legend_handles_labels()
    hd.append(Line2D([], [], color=INK, marker="_", ls="none", ms=10, mew=1.2))
    lb.append("median")
    ax.legend(hd, lb, loc="lower left", ncol=3, fontsize=8, bbox_to_anchor=(0, -0.32))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path[:-4] + ".png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def _fig_rho(pairs, rho, path):
    plt = _style()
    ms = [m for m in CG_METHODS if pairs.get(m) and rho.get(m)]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.axhline(0, color=INK2, lw=1)
    xs = [rho[m] for m in ms]
    ax.errorbar(xs, [pairs[m]["diff"][0] for m in ms], yerr=[pairs[m]["diff"][1] for m in ms],
                fmt="o", color=C_ON, ms=6, lw=1.5, capsize=3, mec="white", mew=1.0, zorder=3,
                label="all seeds (mean ± 95% CI)")
    ax.scatter(xs, [pairs[m]["diff_ok"] for m in ms], marker="D", s=26, facecolor="white",
               edgecolor=INK, lw=1.0, zorder=4, label="seeds where both trained")
    for m in ms:
        right = rho[m] < 0.1
        ax.text(rho[m] * (1.6 if right else 0.62), pairs[m]["diff"][0], NICE[m], color=INK,
                ha="left" if right else "right", va="center", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(min(xs) / 3, max(xs) * 10)
    lim = max(abs(pairs[m]["diff"][0]) + pairs[m]["diff"][1] for m in ms) * 1.15
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"$\rho = \Vert$conjugate correction$\Vert\,/\,\Vert g_t \Vert$  (median, V0)")
    ax.set_ylabel("V0 − V1 test accuracy (pp),\nV1 learning rate retuned")
    ax.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path[:-4] + ".png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def _fig_kappa(runs, path):
    plt = _style()
    x = np.arange(len(CG_METHODS))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    base = [np.median(_median_conj(list(runs[b].values()), "step_kappa"))
            for b in BASELINES if b in runs and _median_conj(list(runs[b].values()), "step_kappa")]
    for ax, key, title in ((axes[0], "step_kappa", r"$\kappa$ of successive steps"),
                           (axes[1], "dir_kappa", r"$\kappa$ of CG directions $d_t, d_{t-1}$")):
        for off, v, col, mk in ((-0.12, "V0", C_ON, "o"), (0.12, "V1", C_OFF, "s")):
            ys = []
            for m in CG_METHODS:
                vals = _median_conj(list(runs.get(f"{m}-{v}", {}).values()), key)
                ys.append(np.median(vals) if vals else np.nan)
            ax.scatter(x + off, ys, color=col, marker=mk, s=40, edgecolor="white", lw=1.0, zorder=3,
                       label=f"{v}: conjugate term {'on' if v == 'V0' else 'off'}")
        ax.set_xticks(x, [NICE[m] for m in CG_METHODS])
        ax.set_title(title, fontsize=9, color=INK)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, 3.5)
    if base:
        axes[0].axhspan(min(base), max(base), color="#e4e3df", alpha=0.9, zorder=1)
        axes[0].text(-0.45, min(base) - 0.01, f"baselines\n({min(base):.3f}–{max(base):.3f})",
                     fontsize=7, color=INK2, va="top")
    axes[0].set_ylabel(r"median $\kappa$ (0 = conjugate, 1 = parallel)")
    axes[0].legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path[:-4] + ".png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def _fig_cost(runs, timing, target, path):
    from matplotlib.patches import Patch
    plt = _style()
    names = ["sgd", "adam", "amsgrad", "adamw"] + list(CG_METHODS)
    xx = np.arange(len(names))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))

    def ep_to_target(c):
        eps = []
        for r in runs.get(c, {}).values():
            hit = next((h for h in r["history"] if h["val_acc"] >= target), None)
            if hit:
                eps.append(hit["epoch"])
        return (np.mean(eps) if eps else None), len(eps), len(runs.get(c, {}))
    for i, n in enumerate(names):
        cfgs = [n] if n in BASELINES else [f"{n}-V0", f"{n}-V1"]
        for j, c in enumerate(cfgs):
            pos = xx[i] if len(cfgs) == 1 else xx[i] + (j - 0.5) * (w + 0.02)
            col = C_ON if j == 0 else C_OFF
            if c in timing:
                axes[0].bar(pos, 1000 * timing[c]["sec_per_step"], width=w, color=col,
                            edgecolor="white", lw=0.8)
            e, k, tot = ep_to_target(c)
            if e is not None:
                axes[1].bar(pos, e, width=w, color=col, edgecolor="white", lw=0.8)
                if k < tot:
                    axes[1].text(pos, e + 0.15, f"{k}/{tot}", ha="center", fontsize=6.5, color=INK2)
            elif tot:
                axes[1].text(pos, 0.15, "never\nreached", ha="center", va="bottom", fontsize=6.5,
                             color=INK2)
    for ax, lab in ((axes[0], "ms per step (solo timing, T4)"), (axes[1], "epochs to target (mean)")):
        ax.set_xticks(xx, [NICE[n] for n in names], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    fig.legend([Patch(color=C_ON), Patch(color=C_OFF)],
               ["baseline or V0 (conjugate term on)", "V1 (conjugate term off)"],
               loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path[:-4] + ".png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def report(root, out_dir=None):
    from scipy import stats
    out_dir = out_dir or os.path.join(root, "report")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    L = ["# Results", ""]

    # ---- main IMDb study (all seeds available) ----------------------------
    runs = _runs(os.path.join(root, IMDB, "final"))
    if runs:
        n_seeds = max(len(v) for v in runs.values())
        L += [f"## IMDb main study ({n_seeds} seeds)", "",
              "| Config | Test acc. | Median | n | Failed (60%) |", "| --- | --- | --- | --- | --- |"]
        for c in sorted(runs):
            a = [_acc(r) for r in runs[c].values()]
            L.append(f"| {c} | {_fmt(a)} | {np.median(a):.2f} | {len(a)} | "
                     f"{sum(_failed(r) for r in runs[c].values())} |")
        pairs = {m: _paired(runs, m) for m in CG_METHODS}
        pv = [pairs[m]["p"] for m in CG_METHODS if pairs[m]]
        adj = study._holm(pv) if pv else []
        L += ["", "V0 − V1 (paired by seed):", "",
              "| Method | V0 − V1 | p | p (Holm) | Wilcoxon p | both trained | n |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        k = 0
        for m in CG_METHODS:
            P = pairs[m]
            if not P:
                continue
            try:
                pw = float(stats.wilcoxon(P["v0"], P["v1"]).pvalue)
            except ValueError:
                pw = float("nan")
            L.append(f"| {m} | {P['diff'][0]:+.2f} ± {P['diff'][1]:.2f} | {P['p']:.4f} | "
                     f"{adj[k]:.4f} | {pw:.4f} | {P['diff_ok']:+.2f} (n={P['n_ok']}) | {P['n']} |")
            k += 1
        # failure-threshold sensitivity
        L += ["", "Failure threshold sensitivity (failed V0 / V1 runs):", "",
              "| Method | 55% | 60% | 65% |", "| --- | --- | --- | --- |"]
        for m in CG_METHODS:
            row = []
            for thr in (5.0, 10.0, 15.0):
                f0 = sum(_failed(r, margin=thr) for r in runs.get(f"{m}-V0", {}).values())
                f1 = sum(_failed(r, margin=thr) for r in runs.get(f"{m}-V1", {}).values())
                row.append(f"{f0} / {f1}")
            L.append(f"| {m} | " + " | ".join(row) + " |")
        # kappa > 1 counts
        L += ["", "Conjugacy measurements with kappa > 1 (second half of training):", "",
              "| Config | kappa(step) > 1 | kappa(dir) > 1 | median kappa(step) | median rho |",
              "| --- | --- | --- | --- | --- |"]
        for c in sorted(runs):
            rs = list(runs[c].values())
            ks, kd = _median_conj(rs, "step_kappa"), _median_conj(rs, "dir_kappa")
            rho = _median_conj(rs, "rho")
            L.append(f"| {c} | {sum(x > 1 for x in ks)}/{len(ks)} | "
                     f"{sum(x > 1 for x in kd)}/{len(kd) if kd else 0} | "
                     f"{np.median(ks) if ks else float('nan'):.3f} | "
                     f"{np.median(rho) if rho else float('nan'):.3g} |")
        base = {b: np.mean([_acc(r) for r in runs[b].values()]) for b in BASELINES if b in runs}
        bstar = max(base, key=base.get) if base else None
        val_adamw = (100 * np.mean([r["best_val_acc"] for r in runs["adamw"].values()])
                     if "adamw" in runs else float("nan"))
        L += ["", f"Best baseline: {bstar} ({base.get(bstar, float('nan')):.2f}); time-to-target "
              f"threshold = 0.95 x mean best validation accuracy of AdamW = 0.95 x {val_adamw:.2f} "
              f"= {0.95 * val_adamw:.2f}%."]
        _fig_curves(runs, os.path.join(fig_dir, "fig_val_accuracy.pdf"))
        _fig_v0v1({m: p for m, p in pairs.items() if p}, base.get(bstar),
                  os.path.join(fig_dir, "fig_v0_v1.pdf"), base_name=NICE.get(bstar, bstar))
        rho = {}
        for m in CG_METHODS:
            v = _median_conj(list(runs.get(f"{m}-V0", {}).values()), "rho")
            if v:
                rho[m] = float(np.median(v))
        if rho:
            _fig_rho({m: p for m, p in pairs.items() if p}, rho,
                     os.path.join(fig_dir, "fig_rho_effect.pdf"))
            _fig_kappa(runs, os.path.join(fig_dir, "fig_kappa.pdf"))
        timing = {}
        for f in glob.glob(os.path.join(root, IMDB, "timing", "*.json")):
            r = _load(f)
            if r and r.get("complete"):
                timing[r["config"]] = r
        if math.isfinite(val_adamw):
            _fig_cost(runs, timing, 0.95 * val_adamw / 100, os.path.join(fig_dir, "fig_cost.pdf"))
        # pairs that favour V1 (sign consistency)
        L += ["", "Seed pairs on which V1 is better than V0:", ""]
        for m in CG_METHODS:
            P = pairs[m]
            if P:
                L.append(f"- {m}: {sum(a < b for a, b in zip(P['v0'], P['v1']))}/{P['n']}")

    # ---- CIFAR-10 ----------------------------------------------------------
    cr = _runs(os.path.join(root, "cifar10_resnet18", "final"))
    if cr:
        L += ["", "## CIFAR-10, ResNet-18 (20 epochs)", "",
              "| Config | Test acc. | Median | n | Failed |", "| --- | --- | --- | --- | --- |"]
        for c in sorted(cr):
            a = [_acc(r, 10.0) for r in cr[c].values()]
            L.append(f"| {c} | {_fmt(a)} | {np.median(a):.2f} | {len(a)} | "
                     f"{sum(_failed(r, 10.0) for r in cr[c].values())} |")
        cp = {m: _paired(cr, m, 10.0) for m in CG_METHODS}
        L += ["", "| Method | V0 − V1 | p | rho (V0) | kappa step (V0) |", "| --- | --- | --- | --- | --- |"]
        for m in CG_METHODS:
            P = cp[m]
            if not P:
                continue
            rs = list(cr.get(f"{m}-V0", {}).values())
            rho, ks = _median_conj(rs, "rho"), _median_conj(rs, "step_kappa")
            L.append(f"| {m} | {P['diff'][0]:+.2f} ± {P['diff'][1]:.2f} | {P['p']:.4f} | "
                     f"{np.median(rho) if rho else float('nan'):.3g} | "
                     f"{np.median(ks) if ks else float('nan'):.3f} |")
        cb = {b: np.mean([_acc(r, 10.0) for r in cr[b].values()]) for b in BASELINES if b in cr}
        cbest = max(cb, key=cb.get) if cb else None
        _fig_v0v1({m: p for m, p in cp.items() if p}, cb.get(cbest),
                  os.path.join(fig_dir, "fig_cifar_v0_v1.pdf"), base_name=NICE.get(cbest, cbest))
        _fig_curves(cr, os.path.join(fig_dir, "fig_cifar_val_accuracy.pdf"), "CIFAR-10")

    # ---- reproduction check -------------------------------------------------
    rr = _runs(os.path.join(root, REPRO["task"], "repro"))
    if rr:
        L += ["", "## Reproduction check: simple CNN on MNIST, batch 128, 100 epochs, "
              "lr 1e-3, constant", "",
              "| Config | Test acc. at epoch 100 | Best-val test acc. | Published (Fig. 1b) | n |",
              "| --- | --- | --- | --- | --- |"]
        for c in sorted(rr):
            a = [100 * r.get("test_acc_final", float("nan")) for r in rr[c].values()]
            b = [_acc(r, 10.0) for r in rr[c].values()]
            pub = {"vttcg_official": REPRO_PUBLISHED["vttcg"], "adam": REPRO_PUBLISHED["adam"],
                   "amsgrad": REPRO_PUBLISHED["amsgrad"]}.get(c, "")
            L.append(f"| {c} | {_fmt(a)} | {_fmt(b)} | {pub} | {len(a)} |")
        L.append("\nPublished values are read from Kim et al. (2023), Fig. 1b, for VTTCG as "
                 "released (the code the authors ran) and the baselines.")

    # ---- published defaults ---------------------------------------------------
    dr = _runs(os.path.join(root, IMDB, "defaults"))
    if dr:
        L += ["", "## Published hyperparameters, constant learning rate (IMDb, 20 epochs)", "",
              "| Config | Test acc. | Failed | median rho | median kappa(step) |",
              "| --- | --- | --- | --- | --- |"]
        for c in sorted(dr):
            rs = list(dr[c].values())
            a = [_acc(r) for r in rs]
            rho, ks = _median_conj(rs, "rho"), _median_conj(rs, "step_kappa")
            L.append(f"| {c} | {_fmt(a)} | {sum(_failed(r) for r in rs)} | "
                     f"{np.median(rho) if rho else float('nan'):.3g} | "
                     f"{np.median(ks) if ks else float('nan'):.3f} |")
        L += ["", "| Method | V0 − V1 | p |", "| --- | --- | --- |"]
        for m in CG_METHODS:
            P = _paired(dr, m)
            if P:
                L.append(f"| {m} | {P['diff'][0]:+.2f} ± {P['diff'][1]:.2f} | {P['p']:.4f} |")

    # ---- diagnostics ------------------------------------------------------------
    gr = _runs(os.path.join(root, IMDB, "diagnostics"))
    if gr:
        L += ["", "## Diagnostics (IMDb, seed 0, second half of training)", "",
              "| Config | kappa | kappa, top-5 eigvecs removed | cosine | kappa > 1 | "
              "mass of u on top-5 | noise fraction of y |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for c in sorted(gr):
            rs = list(gr[c].values())
            k, kp = _median_conj(rs, "step_kappa"), _median_conj(rs, "step_kappa_proj")
            cs, mt = _median_conj(rs, "step_cosine"), _median_conj(rs, "step_mass_top_u")
            nf = [y["noise_frac"] for r in rs for y in r.get("ynoise", [])
                  if math.isfinite(y.get("noise_frac", float("nan")))]
            f = lambda v, d=3: f"{np.median(v):.{d}f}" if v else "-"
            L.append(f"| {c} | {f(k)} | {f(kp)} | {f(cs)} | {sum(x > 1 for x in k)}/{len(k)} | "
                     f"{f(mt)} | {f(nf)} |")

    # ---- kappa control -----------------------------------------------------------
    kc = _load(os.path.join(root, IMDB, "kappa_control", "results.json"))
    if kc and kc.get("complete"):
        L += ["", "## Positive control for kappa", "",
              f"Exact CG on a 400-dimensional quadratic: median kappa "
              f"{np.median(kc['quadratic_cg_kappa']):.2e}.", "",
              "| Method on the IMDb LSTM (n = {}) | median kappa | median kappa, top-5 removed | "
              "median cosine | median abs(phi'(alpha) / phi'(0)) |".format(kc["n"]),
              "| --- | --- | --- | --- | --- |"]
        for name in ("fullbatch_cg", "fullbatch_gd", "minibatch_cg"):
            rs = kc.get(name, [])
            k = [r["kappa"] for r in rs if math.isfinite(r["kappa"])]
            kp = [r["kappa_proj"] for r in rs if "kappa_proj" in r and math.isfinite(r["kappa_proj"])]
            cs = [r["cosine"] for r in rs if math.isfinite(r["cosine"])]
            ls = [abs(r["linesearch_ratio"]) for r in rs
                  if "linesearch_ratio" in r and math.isfinite(r["linesearch_ratio"])]
            f = lambda v: f"{np.median(v):.3f}" if v else "-"
            L.append(f"| {name} | {f(k)} | {f(kp)} | {f(cs)} | {f(ls)} |")
        L.append("\nThe last column checks the line search: near 0 means exact. For exact "
                 "gradient descent the cosine between successive directions should then be near 0.")
        plt = _style()
        fig, ax = plt.subplots(figsize=(4.8, 2.8))
        for name, col, lab in (("fullbatch_cg", C_ON, "full-batch nonlinear CG"),
                               ("fullbatch_gd", INK2, "full-batch gradient descent"),
                               ("minibatch_cg", C_OFF, "mini-batch CG (64)")):
            rs = kc.get(name, [])
            ax.plot([r["it"] for r in rs], [r["kappa"] for r in rs], "o-", ms=3, lw=1.3,
                    color=col, label=lab)
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_ylabel(r"$\kappa$ (successive directions)")
        ax.legend(fontsize=7.5)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig_kappa_control.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(fig_dir, "fig_kappa_control.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)

    # ---- batch size -----------------------------------------------------------------
    rows = []
    for bs in [64] + BATCH["sizes"]:
        folder = (os.path.join(root, IMDB, "final") if bs == 64
                  else os.path.join(root, IMDB, f"batch{bs}", "final"))
        br = _runs(folder)
        if not br:
            continue
        for m in ("vttcg", "pvttcg"):
            P = _paired(br, m)
            if P:
                rs = list(br.get(f"{m}-V0", {}).values())
                nf = [y["noise_frac"] for r in rs for y in r.get("ynoise", [])
                      if math.isfinite(y.get("noise_frac", float("nan")))]
                rho = _median_conj(rs, "rho")
                rows.append((bs, m, P, np.median(nf) if nf else float("nan"),
                             np.median(rho) if rho else float("nan"),
                             np.mean([_acc(r) for r in br["adam"].values()]) if "adam" in br else float("nan")))
    if rows:
        L += ["", "## Batch size (IMDb)", "",
              "| Batch | Method | V0 − V1 | p | Adam | noise fraction of y (V0) | rho (V0) |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for bs, m, P, nf, rho, ad in rows:
            L.append(f"| {bs} | {m} | {P['diff'][0]:+.2f} ± {P['diff'][1]:.2f} | {P['p']:.4f} | "
                     f"{ad:.2f} | {nf:.3f} | {rho:.3g} |")

    # ---- budget ---------------------------------------------------------------------
    bu = _runs(os.path.join(root, "budget24", IMDB, "final"))
    if bu:
        L += ["", "## Tuning budget x2 (24/12 trials, 3 seeds)", "",
              "| Config | Test acc. | selected lr (12 trials) | selected lr (24 trials) |",
              "| --- | --- | --- | --- |"]
        for c in sorted(bu):
            a = [_acc(r) for r in bu[c].values()]
            lr12 = (_load(os.path.join(root, IMDB, "tune", c, "best.json")) or {}).get("hp", {}).get("lr")
            lr24 = (_load(os.path.join(root, "budget24", IMDB, "tune", c, "best.json")) or {}).get("hp", {}).get("lr")
            L.append(f"| {c} | {_fmt(a)} | {lr12 if lr12 is None else f'{lr12:.2e}'} | "
                     f"{lr24 if lr24 is None else f'{lr24:.2e}'} |")
        L += ["", "| Method | V0 − V1 (24 trials) | p |", "| --- | --- | --- |"]
        for m in CG_METHODS:
            P = _paired(bu, m)
            if P:
                L.append(f"| {m} | {P['diff'][0]:+.2f} ± {P['diff'][1]:.2f} | {P['p']:.4f} |")

    # ---- same-setting checks --------------------------------------------------------
    rows = []
    for task, chance in ((IMDB, 50.0), (CIFAR, 10.0)):
        fin = _runs(os.path.join(root, task, "final"))
        for folder, label in (("samehp", "V1 at the V0 setting"),
                              ("samehp_mom", "V1 + momentum at the V0 setting")):
            other = _runs(os.path.join(root, task, folder))
            for m in CG_METHODS:
                c0, c1 = f"{m}-V0", f"{m}-V1"
                if c0 in fin and c1 in other:
                    P = _paired({c0: fin[c0], c1: other[c1]}, m, chance)
                    if P:
                        rows.append((task, label, m, P, other[c1]))
    if rows:
        L += ["", "## Same-setting checks (V0 from the main study, V1 rerun at the V0 setting)", "",
              "| Task | Check | Method | V1 test acc. | V0 − V1 | p | n |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for task, label, m, P, rs in rows:
            chance = 50.0 if task == IMDB else 10.0
            a1 = [_acc(r, chance) for r in rs.values()]
            L.append(f"| {task} | {label} | {m} | {_fmt(a1)} | {P['diff'][0]:+.2f} ± "
                     f"{P['diff'][1]:.2f} | {P['p']:.4f} | {P['n']} |")

    # ---- run count --------------------------------------------------------------------
    n_runs = len(glob.glob(os.path.join(root, "**", "*.json"), recursive=True))
    L += ["", f"Result files under the results folder: {n_runs} (includes summaries)."]
    md = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write(md)
    print(md)
    print(f"written: {os.path.join(out_dir, 'summary.md')} and figures in {fig_dir}")
    return md


EXPERIMENTS = {"fast10": exp_fast10, "cifar10": exp_cifar10, "repro": exp_repro,
               "defaults": exp_defaults, "kappa_control": exp_kappa_control,
               "diagnostics": exp_diagnostics, "samehp": exp_samehp, "batch": exp_batch,
               "momentum": exp_momentum, "budget": exp_budget}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=list(EXPERIMENTS) + ["report"])
    ap.add_argument("--root", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--subset", type=int, help="smoke tests only")
    ap.add_argument("--device")
    a = ap.parse_args()
    kw = dict(data=a.data, workers=a.workers, subset=a.subset, device=a.device)
    if a.experiment == "report":
        report(a.root)
    else:
        EXPERIMENTS[a.experiment](a.root, a.parallel, kw)


if __name__ == "__main__":
    main()
