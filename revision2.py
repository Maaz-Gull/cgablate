"""New runs for the second review (comments M2, M5, M8, M15, M18, M21, M23,
M24, M27 and m15) and their analysis.

Every experiment reads the tuned settings of the main study, is resumable
(finished runs are skipped) and writes under <root>/rev2/.

    python -m cgablate.revision2 matched      --root R  # M2: V1 at the V0 setting, VTTCG/PVTTCG
    python -m cgablate.revision2 scg_parts    --root R  # M5, M8: SCG with delta = 0 and with -delta
    python -m cgablate.revision2 interaction  --root R  # M21: correction x projection, common setting
    python -m cgablate.revision2 momentum     --root R  # M24: other momentum values, tuned lr, 5 seeds
    python -m cgablate.revision2 hessian      --root R  # M15: kappa on several Hessian batches
    python -m cgablate.revision2 control      --root R  # M18: deterministic control, seeds 1 and 2
    python -m cgablate.revision2 horizon      --root R  # M27: 5-epoch vs 20-epoch ranking of trials
    python -m cgablate.revision2 searchseeds  --root R  # M23: tuning repeated with new search seeds
    python -m cgablate.revision2 timing       --root R  # m15: timing repeated three times
    python -m cgablate.revision2 analyze      --root R  # all numbers for the paper
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import zlib

import numpy as np

from . import study
from .experiments import CIFAR, IMDB, _best_hp, _job, _load, exp_kappa_control
from .registry import config_name, sample_hparams

IMDB_SEEDS = list(range(10))
CIFAR_SEEDS = [0, 1, 2]


def R2(root, *parts):
    return os.path.join(root, "rev2", *parts)


def _out(root, task, folder, name, seed):
    return R2(root, task, folder, name, f"seed{seed}.json")


def _run(jobs, parallel, title):
    if jobs:
        study._run_jobs(jobs, parallel, title)


# --------------------------------------------------------------------------- #
# M2: ordinary V1 at exactly the V0 setting, for the methods not yet covered
# --------------------------------------------------------------------------- #
def exp_matched(root, parallel, kw):
    jobs = []
    for m in ("vttcg", "pvttcg"):
        hp = _best_hp(root, IMDB, config_name(m, "V0"))
        for s in IMDB_SEEDS:
            jobs.append(_job(IMDB, m, "V1", hp, s, _out(root, IMDB, "matched", f"{m}-V1", s),
                             20, kw, extra=["--conj-every", 500]))
    _run(jobs, parallel, "M2: IMDb V1 at the V0 setting (VTTCG, PVTTCG)")
    hp = _best_hp(root, CIFAR, "vttcg-V0")
    jobs = [_job(CIFAR, "vttcg", "V1", hp, s, _out(root, CIFAR, "matched", "vttcg-V1", s),
                 20, kw, extra=["--conj-every", 500]) for s in CIFAR_SEEDS]
    _run(jobs, min(parallel, 2), "M2: CIFAR-10 VTTCG-V1 at the V0 setting")


# --------------------------------------------------------------------------- #
# M5, M8: SCG with the previous-direction term removed but the scaling kept
# (delta = 0), and with the paper's sign (-delta), at the V0 setting
# --------------------------------------------------------------------------- #
def exp_scg_parts(root, parallel, kw):
    for task, seeds, par in ((IMDB, IMDB_SEEDS, parallel), (CIFAR, CIFAR_SEEDS, min(parallel, 2))):
        hp = _best_hp(root, task, "scg-V0")
        jobs = []
        for folder, delta in (("scg_delta0", 0.0), ("scg_minus_delta", -hp["cg_const"])):
            h = dict(hp, cg_const=delta)
            for s in seeds:
                jobs.append(_job(task, "scg", "V0", h, s, _out(root, task, folder, "scg-V0", s),
                                 20, kw, extra=["--conj-every", 500]))
        _run(jobs, par, f"M5/M8: SCG parts on {task}")


# --------------------------------------------------------------------------- #
# M21: all four correction/projection combinations at one common setting
# (the PVTTCG-V0 setting). PVTTCG-V0 (final runs) and PVTTCG-V1 at this
# setting (samehp on CIFAR, matched on IMDb) already exist or come from
# `matched`; this adds VTTCG-V0 and VTTCG-V1 at the same setting.
# --------------------------------------------------------------------------- #
def exp_interaction(root, parallel, kw):
    for task, seeds, par in ((IMDB, IMDB_SEEDS, parallel), (CIFAR, CIFAR_SEEDS, min(parallel, 2))):
        hp = _best_hp(root, task, "pvttcg-V0")
        jobs = [_job(task, "vttcg", v, hp, s, _out(root, task, "interaction", f"vttcg-{v}", s),
                     20, kw, extra=["--conj-every", 500])
                for v in ("V0", "V1") for s in seeds]
        _run(jobs, par, f"M21: VTTCG at the PVTTCG-V0 setting on {task}")


# --------------------------------------------------------------------------- #
# M24: CIFAR-10 momentum control with other momentum values, with a tuned
# learning rate, and seeds 3 and 4 for the PVTTCG contrasts
# --------------------------------------------------------------------------- #
MOM = dict(values=(0.5, 0.95), trials=4, tune_epochs=4, extra_seeds=[3, 4])


def exp_momentum(root, parallel, kw):
    par = min(parallel, 2)
    base = _best_hp(root, CIFAR, "pvttcg-V0")
    jobs = []
    for mu in MOM["values"]:
        for s in CIFAR_SEEDS:
            jobs.append(_job(CIFAR, "pvttcg", "V1", dict(base, momentum=mu), s,
                             _out(root, CIFAR, f"mom{mu}", "pvttcg-V1", s), 20, kw,
                             extra=["--conj-every", 500]))
    _run(jobs, par, "M24: PVTTCG-V1 + momentum 0.5 and 0.95 at the V0 setting")
    # learning rate retuned for V1 + momentum 0.9
    tdir = R2(root, CIFAR, "mom0.9_tuned", "tune")
    jobs = []
    for k in range(MOM["trials"]):
        rng = random.Random(zlib.crc32(f"rev2|momtune|{k}".encode()))
        hp = sample_hparams("pvttcg", "V1", rng, lr_only_from=dict(base, momentum=0.9))
        jobs.append(_job(CIFAR, "pvttcg", "V1", hp, 0, os.path.join(tdir, f"trial{k}.json"),
                         MOM["tune_epochs"], kw, phase="tune", extra=["--prune-dir", tdir]))
    _run(jobs, par, "M24: tuning the learning rate of PVTTCG-V1 + momentum 0.9")
    trials = [t for t in (_load(os.path.join(tdir, f"trial{k}.json")) for k in range(MOM["trials"])) if t]
    if not trials:
        print("no finished tuning trials; run this cell again")
        return
    best = max(trials, key=lambda t: t.get("best_val_acc", -1)
               if math.isfinite(t.get("best_val_acc", float("nan"))) else -1)
    jobs = [_job(CIFAR, "pvttcg", "V1", best["hp"], s,
                 _out(root, CIFAR, "mom0.9_tuned", "pvttcg-V1", s), 20, kw,
                 extra=["--conj-every", 500]) for s in CIFAR_SEEDS]
    _run(jobs, par, "M24: PVTTCG-V1 + momentum 0.9, tuned learning rate")
    # two more seeds for the three PVTTCG runs at the V0 setting
    jobs = []
    for s in MOM["extra_seeds"]:
        jobs.append(_job(CIFAR, "pvttcg", "V0", base, s, _out(root, CIFAR, "seeds34", "pvttcg-V0", s),
                         20, kw, extra=["--conj-every", 500]))
        jobs.append(_job(CIFAR, "pvttcg", "V1", base, s, _out(root, CIFAR, "seeds34", "pvttcg-V1", s),
                         20, kw, extra=["--conj-every", 500]))
        jobs.append(_job(CIFAR, "pvttcg", "V1", dict(base, momentum=0.9), s,
                         _out(root, CIFAR, "seeds34", "pvttcg-V1-mom0.9", s), 20, kw,
                         extra=["--conj-every", 500]))
    _run(jobs, par, "M24: seeds 3 and 4 for the PVTTCG contrasts")


# --------------------------------------------------------------------------- #
# M15: kappa on three further validation batches and one training batch
# (seed 0, IMDb, one run per configuration)
# --------------------------------------------------------------------------- #
HESS_CFGS = [("adam", "V0"), ("sgd", "V0"), ("coba", "V0"), ("scg", "V0"),
             ("vttcg", "V0"), ("pvttcg", "V0"), ("vttcg", "V1"), ("pvttcg", "V1")]


def exp_hessian(root, parallel, kw):
    jobs = []
    for m, v in HESS_CFGS:
        name = config_name(m, v)
        hp = _best_hp(root, IMDB, name)
        jobs.append(_job(IMDB, m, v, hp, 0, _out(root, IMDB, "hessian_batches", name, 0), 20, kw,
                         extra=["--conj-every", 500, "--conj-extra", 3]))
    _run(jobs, min(parallel, 2), "M15: kappa on several Hessian batches (IMDb, seed 0)")


# --------------------------------------------------------------------------- #
# M18: the deterministic control with two more seeds (other batch of 256)
# --------------------------------------------------------------------------- #
def exp_control(root, parallel, kw):
    for s in (1, 2):
        exp_kappa_control(R2(root, f"control_seed{s}"), parallel, kw, seed=s)


# --------------------------------------------------------------------------- #
# M27: rerun every tuning trial of three configurations for 20 epochs and
# compare the ranking with the 5-epoch tuning runs
# --------------------------------------------------------------------------- #
HORIZON_CFGS = [("adam", "V0"), ("coba", "V0"), ("scg", "V0")]


def exp_horizon(root, parallel, kw):
    jobs = []
    for m, v in HORIZON_CFGS:
        name = config_name(m, v)
        for f in sorted(glob.glob(os.path.join(root, IMDB, "tune", name, "trial*.json"))):
            t = _load(f)
            if not t:
                continue
            out = R2(root, IMDB, "horizon", name, os.path.basename(f))
            jobs.append(_job(IMDB, m, v, t["hp"], 0, out, 20, kw, phase="tune"))
    _run(jobs, parallel, "M27: tuning trials rerun for 20 epochs")


# --------------------------------------------------------------------------- #
# M23: the tuning search repeated with two new search seeds (12 trials each)
# for Adam, CoBA-V0 and SCG-V0, then three final seeds per search
# --------------------------------------------------------------------------- #
SEARCH = dict(cfgs=[("adam", "V0"), ("coba", "V0"), ("scg", "V0")], searches=(1, 2),
              trials=12, tune_epochs=5, seeds=[0, 1, 2])


def exp_searchseeds(root, parallel, kw):
    for r in SEARCH["searches"]:
        jobs = []
        for m, v in SEARCH["cfgs"]:
            name = config_name(m, v)
            tdir = R2(root, IMDB, f"search{r}", "tune", name)
            for k in range(SEARCH["trials"]):
                rng = random.Random(zlib.crc32(f"rev2|search{r}|{name}|{k}".encode()))
                hp = sample_hparams(m, v, rng)
                jobs.append(_job(IMDB, m, v, hp, 0, os.path.join(tdir, f"trial{k}.json"),
                                 SEARCH["tune_epochs"], kw, phase="tune",
                                 extra=["--prune-dir", tdir]))
        _run(jobs, parallel, f"M23: search {r}, tuning")
        jobs = []
        for m, v in SEARCH["cfgs"]:
            name = config_name(m, v)
            tdir = R2(root, IMDB, f"search{r}", "tune", name)
            trials = [t for t in (_load(f) for f in glob.glob(os.path.join(tdir, "trial*.json"))) if t]
            if not trials:
                print(f"no finished tuning trials for {name}; run this cell again")
                continue
            best = max(trials, key=lambda t: t.get("best_val_acc", -1)
                       if math.isfinite(t.get("best_val_acc", float("nan"))) else -1)
            with open(os.path.join(tdir, "best.json"), "w") as fh:
                json.dump(dict(hp=best["hp"], val_acc=best.get("best_val_acc")), fh, indent=1)
            for s in SEARCH["seeds"]:
                jobs.append(_job(IMDB, m, v, best["hp"], s,
                                 R2(root, IMDB, f"search{r}", "final", name, f"seed{s}.json"),
                                 20, kw, extra=["--conj-every", 0]))
        _run(jobs, parallel, f"M23: search {r}, final runs")


# --------------------------------------------------------------------------- #
# m15: every configuration timed alone for one epoch, three times
# --------------------------------------------------------------------------- #
def exp_timing(root, parallel, kw):
    from .train import run
    from .experiments import MAIN_CFGS
    for rep in (1, 2, 3):
        for m, v in MAIN_CFGS:
            name = config_name(m, v)
            out = R2(root, IMDB, "timing", f"{name}_rep{rep}.json")
            if (_load(out) or {}).get("complete"):
                continue
            run(IMDB, m, v, _best_hp(root, IMDB, name), 0, out, epochs=1, phase="tune",
                data_root=kw.get("data", "data"), workers=kw.get("workers", 4),
                log=lambda s: None)
            print(f"  timing {name} repeat {rep}: {_load(out)['sec_per_step'] * 1000:.1f} ms/step",
                  flush=True)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
CHANCE = {IMDB: 50.0, CIFAR: 10.0}


def _acc(r, task):
    a = r.get("test_acc_at_best_val", float("nan"))
    return 100 * a if a is not None and math.isfinite(a) else CHANCE[task]


def _seeds(folder, task):
    out = {}
    for f in glob.glob(os.path.join(folder, "seed*.json")):
        r = _load(f)
        if r and r.get("complete"):
            out[r["seed"]] = _acc(r, task)
    return out


def _paired(a, b, label):
    from scipy import stats
    S = sorted(set(a) & set(b))
    if len(S) < 2:
        print(f"  {label}: not enough runs ({len(S)})")
        return None
    d = np.array([a[s] - b[s] for s in S])
    h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    p = stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else 1.0
    print(f"  {label}: {d.mean():+.2f} +- {h:.2f} pp (n={len(S)}, p={p:.4f}); "
          f"means {np.mean([a[s] for s in S]):.2f} vs {np.mean([b[s] for s in S]):.2f}")
    return d


def analyze(root):
    from scipy import stats
    F = lambda task, name: os.path.join(root, task, "final", name)
    print("[M2] V0 - V1 with V1 at the V0 setting")
    for m in ("vttcg", "pvttcg"):
        _paired(_seeds(F(IMDB, f"{m}-V0"), IMDB),
                _seeds(R2(root, IMDB, "matched", f"{m}-V1"), IMDB), f"IMDb {m}")
    _paired(_seeds(F(CIFAR, "vttcg-V0"), CIFAR),
            _seeds(R2(root, CIFAR, "matched", "vttcg-V1"), CIFAR), "CIFAR-10 vttcg")

    print("\n[M5, M8] SCG at the V0 setting: full vs delta = 0 vs -delta vs V1")
    for task in (IMDB, CIFAR):
        full = _seeds(F(task, "scg-V0"), task)
        d0 = _seeds(R2(root, task, "scg_delta0", "scg-V0"), task)
        mn = _seeds(R2(root, task, "scg_minus_delta", "scg-V0"), task)
        v1 = _seeds(os.path.join(root, task, "samehp", "scg-V1"), task)
        _paired(full, d0, f"{task}: full - (delta = 0)  [effect of the delta term]")
        _paired(d0, v1, f"{task}: (delta = 0) - V1      [effect of the scaling 1 + gamma]")
        _paired(full, mn, f"{task}: (+delta) - (-delta)  [sign of delta]")

    print("\n[M21] interaction I = [PVTTCG-V0 - PVTTCG-V1] - [VTTCG-V0 - VTTCG-V1], common setting")
    for task, v1dir in ((IMDB, R2(root, IMDB, "matched", "pvttcg-V1")),
                        (CIFAR, os.path.join(root, CIFAR, "samehp", "pvttcg-V1"))):
        p0, p1 = _seeds(F(task, "pvttcg-V0"), task), _seeds(v1dir, task)
        q0 = _seeds(R2(root, task, "interaction", "vttcg-V0"), task)
        q1 = _seeds(R2(root, task, "interaction", "vttcg-V1"), task)
        S = sorted(set(p0) & set(p1) & set(q0) & set(q1))
        if len(S) >= 2:
            I = {s: (p0[s] - p1[s]) - (q0[s] - q1[s]) for s in S}
            _paired(I, {s: 0.0 for s in S}, f"{task}: I")
            _paired(q0, q1, f"{task}: VTTCG V0 - V1 at the PVTTCG-V0 setting")
        else:
            print(f"  {task}: not enough runs")

    print("\n[M24] CIFAR-10 PVTTCG-V0 minus momentum controls")
    p0 = _seeds(F(CIFAR, "pvttcg-V0"), CIFAR)
    for lab, d in (("V1 + mu 0.9 (V0 lr)", os.path.join(root, CIFAR, "samehp_mom", "pvttcg-V1")),
                   ("V1 + mu 0.5 (V0 lr)", R2(root, CIFAR, "mom0.5", "pvttcg-V1")),
                   ("V1 + mu 0.95 (V0 lr)", R2(root, CIFAR, "mom0.95", "pvttcg-V1")),
                   ("V1 + mu 0.9 (tuned lr)", R2(root, CIFAR, "mom0.9_tuned", "pvttcg-V1"))):
        _paired(p0, _seeds(d, CIFAR), lab)
    tb = [_load(f) for f in glob.glob(R2(root, CIFAR, "mom0.9_tuned", "tune", "trial*.json"))]
    tb = [t for t in tb if t]
    if tb:
        b = max(tb, key=lambda t: t.get("best_val_acc", -1) or -1)
        print(f"  tuned lr for V1 + mu 0.9: {b['hp']['lr']:.3g}")
    print("  five seeds (0-4):")
    s34 = lambda n: _seeds(R2(root, CIFAR, "seeds34", n), CIFAR)
    five = lambda a, b: {**a, **b}
    v0 = five(p0, s34("pvttcg-V0"))
    _paired(v0, five(_seeds(os.path.join(root, CIFAR, "samehp", "pvttcg-V1"), CIFAR), s34("pvttcg-V1")),
            "PVTTCG V0 - V1 (V0 setting)")
    _paired(v0, five(_seeds(os.path.join(root, CIFAR, "samehp_mom", "pvttcg-V1"), CIFAR),
                     s34("pvttcg-V1-mom0.9")), "PVTTCG V0 - (V1 + mu 0.9)")

    print("\n[M15] median kappa(step), second half, by Hessian batch (IMDb, seed 0)")
    for m, v in HESS_CFGS:
        r = _load(_out(root, IMDB, "hessian_batches", config_name(m, v), 0))
        if not r:
            continue
        half = r.get("epochs", 20) / 2
        by = {"val0": []}
        for x in r.get("conjugacy", []):
            if x.get("epoch", 0) < half:
                continue
            by["val0"].append(x.get("step_kappa"))
            for e in x.get("extra", []):
                by.setdefault(e["batch"], []).append(e.get("kappa"))
        med = {k: float(np.nanmedian([y for y in vals if y is not None])) for k, vals in by.items() if vals}
        print(f"  {config_name(m, v)}: " + ", ".join(f"{k} {val:.3f}" for k, val in med.items()))

    print("\n[M18] deterministic control: median kappa over all pairs | last 15, by seed")
    for s, path in ((0, os.path.join(root, IMDB, "kappa_control", "results.json")),
                    (1, R2(root, "control_seed1", IMDB, "kappa_control", "results.json")),
                    (2, R2(root, "control_seed2", IMDB, "kappa_control", "results.json"))):
        kc = _load(path) or {}
        parts = []
        for nm in ("fullbatch_cg", "fullbatch_gd", "minibatch_cg"):
            k = [x["kappa"] for x in kc.get(nm, [])]
            if k:
                parts.append(f"{nm} {np.median(k):.3f} | {np.median(k[-15:]):.3f}")
        print(f"  seed {s}: " + "; ".join(parts))

    print("\n[M27] 5-epoch vs 20-epoch validation accuracy of the same trials (Spearman)")
    for m, v in HORIZON_CFGS:
        name = config_name(m, v)
        a, b = [], []
        for f in glob.glob(R2(root, IMDB, "horizon", name, "trial*.json")):
            t20 = _load(f)
            t5 = _load(os.path.join(root, IMDB, "tune", name, os.path.basename(f)))
            if t20 and t5 and t20.get("complete"):
                # 5-epoch value of a pruned trial is its value when it stopped
                a.append(t5.get("best_val_acc", float("nan")))
                b.append(t20.get("best_val_acc", float("nan")))
        ok = [(x, y) for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y)]
        if len(ok) >= 3:
            rho = stats.spearmanr([x for x, _ in ok], [y for _, y in ok]).correlation
            top5 = int(np.argmax([x for x, _ in ok]))
            rank20 = 1 + sum(y > ok[top5][1] for _, y in ok)
            print(f"  {name}: Spearman {rho:.2f} over {len(ok)} trials; the 5-epoch winner ranks "
                  f"{rank20} of {len(ok)} at 20 epochs")

    print("\n[M23] tuning repeated with new search seeds: selected lr and mean test accuracy")
    for m, v in SEARCH["cfgs"]:
        name = config_name(m, v)
        row = [f"main: lr {_best_hp(root, IMDB, name)['lr']:.2e}, "
               f"{np.mean(list(_seeds(F(IMDB, name), IMDB).values())):.2f}"]
        for r in SEARCH["searches"]:
            b = _load(R2(root, IMDB, f"search{r}", "tune", name, "best.json"))
            acc = _seeds(R2(root, IMDB, f"search{r}", "final", name), IMDB)
            if b and acc:
                row.append(f"search {r}: lr {b['hp']['lr']:.2e}, {np.mean(list(acc.values())):.2f}")
        print(f"  {name}: " + "; ".join(row))

    print("\n[m15] ms per step over three timing repeats: mean +- sd")
    rows = {}
    for f in glob.glob(R2(root, IMDB, "timing", "*_rep*.json")):
        r = _load(f)
        if r and r.get("sec_per_step"):
            rows.setdefault(os.path.basename(f).rsplit("_rep", 1)[0], []).append(1000 * r["sec_per_step"])
    for k in sorted(rows):
        x = np.array(rows[k])
        print(f"  {k}: {x.mean():.1f} +- {x.std(ddof=1) if len(x) > 1 else 0:.1f} (n={len(x)})")


EXPERIMENTS = dict(matched=exp_matched, scg_parts=exp_scg_parts, interaction=exp_interaction,
                   momentum=exp_momentum, hessian=exp_hessian, control=exp_control,
                   horizon=exp_horizon, searchseeds=exp_searchseeds, timing=exp_timing)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=list(EXPERIMENTS) + ["analyze"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--device")
    a = ap.parse_args()
    if a.experiment == "analyze":
        analyze(a.root)
        return
    kw = dict(data=a.data, workers=a.workers, device=a.device)
    EXPERIMENTS[a.experiment](a.root, a.parallel, kw)


if __name__ == "__main__":
    main()
