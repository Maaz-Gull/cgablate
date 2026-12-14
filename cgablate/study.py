"""Study orchestration: tuning, final multi-seed runs, plan generation, analysis.

    python -m cgablate.study plan --protocol minimal          # writes run_all.sh
    python -m cgablate.study tune  --task imdb_lstm --config coba:V0
    python -m cgablate.study final --task imdb_lstm --config coba:V0
    python -m cgablate.study analyze --task imdb_lstm
    python -m cgablate.study run --protocol fast --parallel 3 # RQ1 on IMDb, a few hours
    python -m cgablate.study run --protocol fast-plus --parallel 3   # add V2-V4 later
    python -m cgablate.study estimate --protocol fast         # projected GPU-hours

Directory layout (all resumable; finished runs are skipped):
    results/<task>/tune/<config>/trial<k>.json
    results/<task>/tune/<config>/best.json
    results/<task>/final/<config>/seed<s>.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import random
import zlib

import numpy as np

from .registry import (BASELINES, CG_METHODS, all_configs, config_name,
                       sample_hparams)
from .train import TASKS, run

PROTOCOLS = {
    # fast: answers RQ1 (conjugate term on vs off) on IMDb in a few hours.
    #   Only V0, V1 and the baselines; shorter training; 3 seeds; weak tuning
    #   trials are stopped early (median pruning); runs share the GPU.
    "fast": dict(tasks=["imdb_lstm"], variants=("V0", "V1"), trials=12,
                 variant_trials=6, lr_only=True, tune_frac=0.25,
                 epochs={"imdb_lstm": 20, "cifar100_resnet18": 50,
                         "cifar10_resnet18": 50, "cifar10_vit": 50},
                 seeds=[0, 1, 2], prune=True),
    # fast5: "fast" with five seeds (adds seeds 3 and 4; seeds 0-2 are reused).
    "fast5": dict(tasks=["imdb_lstm"], variants=("V0", "V1"), trials=12,
                  variant_trials=6, lr_only=True, tune_frac=0.25,
                  epochs={"imdb_lstm": 20, "cifar100_resnet18": 50,
                          "cifar10_resnet18": 50, "cifar10_vit": 50},
                  seeds=[0, 1, 2, 3, 4], prune=True),
    # fast10: "fast5" with ten seeds (the IMDb study reported in the paper)
    "fast10": dict(tasks=["imdb_lstm"], variants=("V0", "V1"), trials=12,
                   variant_trials=6, lr_only=True, tune_frac=0.25,
                   epochs={"imdb_lstm": 20}, seeds=list(range(10)), prune=True),
    # cifar10: ResNet-18 on CIFAR-10, V0/V1 and baselines (paper, Section 5.9).
    #   Same rules as "fast" with a smaller budget so that it fits a free T4.
    "cifar10": dict(tasks=["cifar10_resnet18"], variants=("V0", "V1"), trials=8,
                    variant_trials=4, lr_only=True, tune_frac=0.2,
                    epochs={"cifar10_resnet18": 20}, seeds=[0, 1, 2], prune=True),
    # fast-plus: same budget, adds the other ablations (RQ2, V3, V4). Run it
    #   after "fast" with the same results folder; finished runs are reused.
    "fast-plus": dict(tasks=["imdb_lstm"], variants=None, trials=12,
                      variant_trials=6, lr_only=True, tune_frac=0.25,
                      epochs={"imdb_lstm": 20, "cifar100_resnet18": 50,
                              "cifar10_resnet18": 50, "cifar10_vit": 50},
                      seeds=[0, 1, 2, 3, 4], prune=True),
    # the protocols described in the paper draft (much more compute)
    "minimal": dict(tasks=["cifar100_resnet18", "imdb_lstm"], variants=None,
                    trials=20, variant_trials=8, lr_only=True, tune_frac=0.25,
                    epochs=None, seeds=[0, 1, 2, 3, 4], prune=False),
    "reduced": dict(tasks=["cifar100_resnet18", "imdb_lstm", "cifar10_resnet18",
                           "cifar10_vit"], variants=None, trials=20,
                    variant_trials=8, lr_only=True, tune_frac=0.25, epochs=None,
                    seeds=[0, 1, 2, 3, 4], prune=False),
    "full": dict(tasks=["cifar100_resnet18", "imdb_lstm", "cifar10_resnet18",
                        "cifar10_vit"], variants=None, trials=20, variant_trials=20,
                 lr_only=False, tune_frac=1.0, epochs=None,
                 seeds=[0, 1, 2, 3, 4], prune=False),
}
SEEDS = [0, 1, 2, 3, 4]
PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_config(s):
    m, _, v = s.partition(":")
    return m, (v or "V0")


def full_epochs(task, p=None):
    if p and p.get("epochs") and task in p["epochs"]:
        return p["epochs"][task]
    return TASKS[task]["epochs"]


def tune_epochs(task, frac, p=None):
    return max(1, round(full_epochs(task, p) * frac))


def configs_for(p):
    keep = p.get("variants")
    return [(m, v) for m, v in all_configs() if keep is None or v in keep]


# ------------------------------------------------------------------------- #
# Running jobs: each training run is its own process; up to `parallel` run
# at the same time on the GPU. Their output is streamed with a prefix.
# ------------------------------------------------------------------------- #
def _run_jobs(jobs, parallel=1, title="", retry=True):
    """jobs: list of (tag, out_path, argv for cgablate.train). Skips done ones.
    Failed runs are retried once, one at a time (a failure is usually GPU
    memory when several runs share the GPU); their last output is shown."""
    import collections
    import subprocess
    import sys
    import threading
    import time
    todo = []
    for tag, out, argv in jobs:
        if os.path.exists(out):
            try:
                with open(out) as fh:
                    if json.load(fh).get("complete"):
                        continue
            except (OSError, ValueError):
                pass
        todo.append((tag, out, argv))
    if title:
        print(f"\n=== {title}: {len(todo)} runs to do, {len(jobs) - len(todo)} already "
              f"done, {parallel} at a time ===", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = PKG_PARENT + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    lock = threading.Lock()
    running, failed, done = [], [], 0
    t0 = time.time()

    def pump(tag, proc, tail):
        for line in proc.stdout:
            tail.append(line)
            with lock:
                print(f"[{tag}] {line}", end="", flush=True)

    queue = list(todo)
    while queue or running:
        while queue and len(running) < max(1, parallel):
            tag, out, argv = queue.pop(0)
            proc = subprocess.Popen([sys.executable, "-m", "cgablate.train", *argv],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, env=env, cwd=PKG_PARENT)
            tail = collections.deque(maxlen=25)
            th = threading.Thread(target=pump, args=(tag, proc, tail), daemon=True)
            th.start()
            running.append((tag, out, argv, proc, th, tail))
        time.sleep(0.5)
        for item in list(running):
            tag, out, argv, proc, th, tail = item
            if proc.poll() is not None:
                th.join()
                running.remove(item)
                done += 1
                with lock:
                    if proc.returncode != 0:
                        failed.append((tag, out, argv, list(tail)))
                        print(f"--- FAILED {tag} ({done}/{len(todo)}); last output:", flush=True)
                        print("".join("    " + l for l in list(tail)[-8:]), end="", flush=True)
                    else:
                        print(f"--- finished {tag} ({done}/{len(todo)}, "
                              f"{(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
    if failed and retry:
        print(f"\n=== retrying {len(failed)} failed runs one at a time ===", flush=True)
        _run_jobs([(t, o, a) for t, o, a, _ in failed], parallel=1, retry=False)
    elif failed:
        tag, _, _, tail = failed[0]
        raise SystemExit(f"{len(failed)} runs failed again: {[f[0] for f in failed][:5]}\n"
                         f"Error from {tag}:\n" + "".join(tail[-15:]))


def _common_argv(task, kw):
    a = ["--task", task, "--data", kw.get("data", "data"),
         "--workers", str(kw.get("workers", 4))]
    if kw.get("subset"):
        a += ["--subset", str(kw["subset"])]
    if kw.get("device"):
        a += ["--device", kw["device"]]
    if not kw.get("amp", True):
        a += ["--no-amp"]
    return a


def _trial_jobs(task, method, variant, trials, epochs, lr_only, root, prune, kw):
    name = config_name(method, variant)
    d = os.path.join(root, task, "tune", name)
    inherit = None
    if lr_only and method in CG_METHODS and variant != "V0":
        best0 = os.path.join(root, task, "tune", config_name(method, "V0"), "best.json")
        if not os.path.exists(best0):
            raise SystemExit(f"tune {method}:V0 first (needed by lr-only tuning): {best0}")
        with open(best0) as fh:
            inherit = json.load(fh)["hp"]
    jobs = []
    for k in range(trials):
        rng = random.Random(zlib.crc32(f"{task}|{name}|{k}".encode()))
        hp = sample_hparams(method, variant, rng, lr_only_from=inherit)
        out = os.path.join(d, f"trial{k}.json")
        argv = _common_argv(task, kw) + [
            "--method", method, "--variant", variant, "--seed", "0",
            "--hp", json.dumps(hp), "--epochs", str(epochs), "--phase", "tune",
            "--out", out]
        if prune:
            argv += ["--prune-dir", d]
        jobs.append((f"{name} trial {k}", out, argv))
    return jobs, dict(inherit=inherit is not None)


def _rejected(d):
    f = os.path.join(d, "rejected.json")
    if os.path.exists(f):
        with open(f) as fh:
            return set(json.load(fh))
    return set()


def _fallback_diverged(task, cfgs, root, seeds, max_fallbacks=2):
    """Pre-declared rule: if the selected setting of a configuration diverges in
    any final seed, its trial is rejected, its final runs are moved to
    final_rejected/, and the next-best tuning trial is used instead (at most
    `max_fallbacks` times per configuration). Returns the configs to re-run."""
    redo = []
    for m, v in cfgs:
        name = config_name(m, v)
        tdir = os.path.join(root, task, "tune", name)
        fdir = os.path.join(root, task, "final", name)
        bf = os.path.join(tdir, "best.json")
        if not os.path.exists(bf):
            continue
        div = False
        for s in seeds:
            f = os.path.join(fdir, f"seed{s}.json")
            if os.path.exists(f):
                with open(f) as fh:
                    r = json.load(fh)
                div |= bool(r.get("complete") and r.get("diverged"))
        rej = _rejected(tdir)
        if not div or len(rej) >= max_fallbacks:
            continue
        with open(bf) as fh:
            best = json.load(fh)
        if len(best.get("all", [])) - len(rej) <= 1:
            continue
        rej.add(best["trial"])
        with open(os.path.join(tdir, "rejected.json"), "w") as fh:
            json.dump(sorted(rej), fh)
        dest = os.path.join(root, task, "final_rejected", f"{name}_trial{best['trial']}")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest):
            shutil.rmtree(dest)
        shutil.move(fdir, dest)
        _write_best(task, m, v, root, best["trials"], best["tune_epochs"], best["lr_only"])
        print(f"--- {name}: trial {best['trial']} diverged in final runs -> using the "
              f"next-best trial (old runs kept in {dest})", flush=True)
        redo.append((m, v))
    return redo


def _write_best(task, method, variant, root, trials, epochs, lr_only):
    name = config_name(method, variant)
    d = os.path.join(root, task, "tune", name)
    results = []
    for k in range(trials):
        with open(os.path.join(d, f"trial{k}.json")) as fh:
            r = json.load(fh)
        acc = r.get("best_val_acc", float("nan"))
        results.append((acc if math.isfinite(acc) else -1.0, k, r["hp"],
                        r.get("pruned_at")))
    rejected = _rejected(d)
    best = max((r for r in results if r[1] not in rejected), key=lambda t: t[0])
    with open(os.path.join(d, "best.json"), "w") as fh:
        json.dump(dict(task=task, config=name, hp=best[2], trial=best[1],
                       val_acc=best[0], trials=trials, tune_epochs=epochs,
                       lr_only=lr_only, rejected=sorted(rejected),
                       all=[dict(trial=k, val_acc=a, hp=h, pruned_at=pa)
                            for a, k, h, pa in results]), fh, indent=1)
    n_pruned = sum(1 for r in results if r[3])
    note = f"; rejected trials {sorted(rejected)} (diverged in final runs)" if rejected else ""
    print(f"best {name}: val {best[0]:.4f} (trial {best[1]}, lr {best[2]['lr']:.2e}); "
          f"{n_pruned}/{trials} trials stopped early{note}", flush=True)
    return best


def tune(task, method, variant, trials, epochs, lr_only, root, parallel=1,
         prune=False, **kw):
    jobs, info = _trial_jobs(task, method, variant, trials, epochs, lr_only,
                             root, prune, kw)
    _run_jobs(jobs, parallel, f"tuning {config_name(method, variant)}")
    return _write_best(task, method, variant, root, trials, epochs, info["inherit"])


def _final_jobs(task, method, variant, seeds, root, epochs, kw):
    name = config_name(method, variant)
    with open(os.path.join(root, task, "tune", name, "best.json")) as fh:
        hp = json.load(fh)["hp"]
    jobs = []
    for s in seeds:
        out = os.path.join(root, task, "final", name, f"seed{s}.json")
        argv = _common_argv(task, kw) + [
            "--method", method, "--variant", variant, "--seed", str(s),
            "--hp", json.dumps(hp), "--phase", "final", "--out", out,
            "--conj-every", str(kw.get("conj_every", 500))]
        if epochs:
            argv += ["--epochs", str(epochs)]
        jobs.append((f"{name} seed {s}", out, argv))
    return jobs


def final(task, method, variant, seeds, root, parallel=1, **kw):
    jobs = _final_jobs(task, method, variant, seeds, root, kw.get("epochs"), kw)
    _run_jobs(jobs, parallel, f"final runs {config_name(method, variant)}")


def benchmark(task, root, configs, **kw):
    """Time each configuration alone for one epoch (parallel runs distort timing)."""
    print(f"\n=== timing each optimizer alone on {task} (1 epoch each) ===", flush=True)
    for m, v in configs:
        name = config_name(m, v)
        best = os.path.join(root, task, "tune", name, "best.json")
        if not os.path.exists(best):
            continue
        with open(best) as fh:
            hp = json.load(fh)["hp"]
        r = run(task, m, v, hp, 0, os.path.join(root, task, "timing", f"{name}.json"),
                epochs=1, phase="tune", data_root=kw.get("data", "data"),
                workers=kw.get("workers", 4), device=kw.get("device"),
                amp=kw.get("amp", True), subset=kw.get("subset"), log=lambda s: None)
        mem = r.get("peak_mem_gb")
        print(f"  {name}: {r['sec_per_step'] * 1000:.1f} ms/step"
              + (f", peak memory {mem:.2f} GB" if mem else ""), flush=True)


def plan(protocol, path, root):
    p = PROTOCOLS[protocol]
    lines = ["#!/usr/bin/env bash", "set -e",
             f"# protocol: {protocol}. Safe to stop and re-run: finished runs are skipped.",
             f"R={root}"]
    n_runs = 0
    for task in p["tasks"]:
        te = tune_epochs(task, p["tune_frac"], p)
        lines.append(f"\n# ===== {task}: tuning ({te} epochs per trial) =====")
        for m, v in configs_for(p):
            n = p["trials"] if v == "V0" else p["variant_trials"]
            flag = " --lr-only" if p["lr_only"] and v != "V0" else ""
            flag += " --prune" if p.get("prune") else ""
            lines.append(f"python -m cgablate.study tune --task {task} --config {m}:{v} "
                         f"--trials {n} --epochs {te}{flag} --root $R")
            n_runs += n
        lines.append(f"\n# ===== {task}: final runs ({len(p['seeds'])} seeds) =====")
        for m, v in configs_for(p):
            lines.append(f"python -m cgablate.study final --task {task} --config {m}:{v} "
                         f"--epochs {full_epochs(task, p)} --seeds {' '.join(map(str, p['seeds']))} --root $R")
            n_runs += len(p["seeds"])
        lines.append(f"python -m cgablate.study analyze --task {task} --root $R")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    os.chmod(path, 0o755)
    print(f"wrote {path}: {n_runs} training runs")


def run_protocol(protocol, root, tasks=None, parallel=1, **kw):
    """Run a whole protocol: tune V0 and baselines, tune the other variants,
    final multi-seed runs, timing, analysis. Resumable."""
    p = PROTOCOLS[protocol]
    for task in tasks or p["tasks"]:
        te, E = tune_epochs(task, p["tune_frac"], p), full_epochs(task, p)
        cfgs = configs_for(p)
        first = [(m, v) for m, v in cfgs if v == "V0"]
        rest = [(m, v) for m, v in cfgs if v != "V0"]
        print(f"\n##### {task}: protocol {protocol}, {len(cfgs)} optimizer settings, "
              f"tuning {te} epochs, final {E} epochs x {len(p['seeds'])} seeds #####",
              flush=True)
        for stage, group, n_trials in (("1/4 tuning baselines and published methods", first, p["trials"]),
                                       ("2/4 tuning ablation variants", rest, p["variant_trials"])):
            if not group:
                continue
            jobs, meta = [], []
            for m, v in group:
                j, info = _trial_jobs(task, m, v, n_trials, te, p["lr_only"] and v != "V0",
                                      root, p.get("prune"), kw)
                jobs += j
                meta.append((m, v, info))
            _run_jobs(jobs, parallel, f"{task} step {stage}")
            for m, v, info in meta:
                _write_best(task, m, v, root, n_trials, te, info["inherit"])
        jobs = []
        for m, v in cfgs:
            jobs += _final_jobs(task, m, v, p["seeds"], root, E, kw)
        _run_jobs(jobs, parallel, f"{task} step 3/4 final runs")
        while True:
            redo = _fallback_diverged(task, cfgs, root, p["seeds"])
            if not redo:
                break
            jobs = []
            for m, v in redo:
                jobs += _final_jobs(task, m, v, p["seeds"], root, E, kw)
            _run_jobs(jobs, parallel, f"{task} step 3/4 re-running diverged settings")
        benchmark(task, root, cfgs, **kw)
        print(f"\n=== {task} step 4/4 analysis ===", flush=True)
        analyze(task, root)


def estimate(protocol, root, parallel=1, **kw):
    """Time one epoch per task with AdamW and project the protocol's GPU-hours."""
    p = PROTOCOLS[protocol]
    total_h = 0.0
    print(f"protocol {protocol}: timing 1 epoch per task (AdamW) ...")
    for task in p["tasks"]:
        r = run(task, "adamw", "V0", {"lr": 1e-3, "weight_decay": 1e-2}, 0,
                os.path.join(root, "_estimate", f"{task}.json"), epochs=1,
                phase="tune", data_root=kw.get("data", "data"),
                workers=kw.get("workers", 4), device=kw.get("device"),
                amp=kw.get("amp", True), log=lambda s: None)
        sec_ep = r["train_time_s"]
        te, E = tune_epochs(task, p["tune_frac"], p), full_epochs(task, p)
        cfgs = configs_for(p)
        n_tune = sum(p["trials"] if v == "V0" else p["variant_trials"] for _, v in cfgs)
        tune_ep = n_tune * te * (0.6 if p.get("prune") else 1.0)
        epochs = tune_ep + len(cfgs) * len(p["seeds"]) * E
        h = epochs * sec_ep * 1.2 / 3600          # +20% for CG overhead and evaluation
        total_h += h
        print(f"  {task}: {sec_ep:.1f} s/epoch, about {epochs:.0f} epochs -> "
              f"about {h:.1f} hours one at a time")
    print(f"total: about {total_h:.1f} hours one run at a time. With {parallel} runs in "
          "parallel it is usually 1.5-2.5x faster for small models; the progress "
          "messages show the real speed.")


# ------------------------------------------------------------------------- #
# Analysis
# ------------------------------------------------------------------------- #
def _ci(x):
    from scipy import stats
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(np.mean(x)), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def _holm(pvals):
    order = np.argsort(pvals)
    adj, m, running = [0.0] * len(pvals), len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def load_finals(task, root):
    out = {}
    for f in glob.glob(os.path.join(root, task, "final", "*", "seed*.json")):
        with open(f) as fh:
            r = json.load(fh)
        if r.get("complete"):
            out.setdefault(r["config"], {})[r["seed"]] = r
    return out


def analyze(task, root, n_boot=10000):
    from scipy import stats
    runs = load_finals(task, root)
    if not runs:
        raise SystemExit(f"no finished final runs for {task}")
    chance = 100.0 / TASKS[task]["classes"]

    def _test(r):   # a run that diverged before any evaluation scores at chance
        a = r.get("test_acc_at_best_val", float("nan"))
        return 100 * a if math.isfinite(a) else chance

    def _failed(r):  # diverged, or never more than 10 points above chance
        bv = r.get("best_val_acc", float("nan"))
        return bool(r.get("diverged")) or not math.isfinite(bv) or 100 * bv < chance + 10

    acc = {c: {s: _test(r) for s, r in d.items()} for c, d in runs.items()}
    ok = {c: {s: _test(r) for s, r in d.items() if not _failed(r)} for c, d in runs.items()}
    lines = [f"# Results: {task}", "",
             "Test accuracy (%) at the best-validation epoch: mean ± 95% CI (t), median, "
             "number of seeds. All runs count; a run that diverged before its first "
             f"evaluation scores at chance ({chance:.0f}%). *Failed* = diverged or best "
             f"validation accuracy below {chance + 10:.0f}% (chance + 10). The last column "
             "repeats the mean over the runs that did not fail (sensitivity check).", "",
             "| Config | Test acc. | Median | n | Failed | Final train loss | Sec/step | Peak mem (GB) | Test acc., runs that trained |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rej_notes = []
    for c in sorted(runs):
        tdir = os.path.join(root, task, "tune", c)
        if _rejected(tdir):
            rej_notes.append(f"{c} (trials {sorted(_rejected(tdir))})")
    timing = {}
    for f in glob.glob(os.path.join(root, task, "timing", "*.json")):
        with open(f) as fh:
            r = json.load(fh)
        if r.get("complete"):
            timing[r["config"]] = r
    for c in sorted(acc):
        a = list(acc[c].values())
        mu, h = _ci(a)
        rs = list(runs[c].values())
        tl = np.mean([r["final_train_loss"] for r in rs])
        src = [timing[c]] if c in timing else rs   # timing runs ran alone on the GPU
        sps = np.mean([r["sec_per_step"] for r in src])
        mem = [r["peak_mem_gb"] for r in src if r.get("peak_mem_gb")]
        nf = sum(_failed(r) for r in rs)
        tl = np.nanmean([r["final_train_loss"] for r in rs])
        b = list(ok[c].values())
        okc = (f"{np.mean(b):.2f} (n={len(b)})" if b else "-")
        memc = f"{np.mean(mem):.2f}" if mem else "-"
        lines.append(f"| {c} | {mu:.2f} ± {h:.2f} | {np.median(a):.2f} | {len(a)} | {nf} | "
                     f"{tl:.4g} | {sps:.4f} | {memc} | {okc} |")
    if rej_notes:
        lines.append("\nSettings replaced after diverging in final runs (pre-declared "
                     "fallback to the next-best tuning trial): " + ", ".join(rej_notes) + ".")

    # ---- RQ1: V0 vs V1, paired by seed ------------------------------------
    base_means = {b: np.nanmean(list(acc[b].values())) for b in BASELINES if b in acc}
    best_base = max(base_means, key=base_means.get) if base_means else None
    rows, pvals = [], []
    rng = np.random.default_rng(0)
    for m in CG_METHODS:
        c0, c1 = f"{m}-V0", f"{m}-V1"
        if c0 not in acc or c1 not in acc:
            continue
        seeds = sorted(set(acc[c0]) & set(acc[c1]))
        if len(seeds) < 2:
            continue
        a0 = np.array([acc[c0][s] for s in seeds])
        a1 = np.array([acc[c1][s] for s in seeds])
        diff = a0 - a1
        p_t = float(stats.ttest_rel(a0, a1).pvalue) if np.std(diff) > 0 else 1.0
        try:
            p_w = float(stats.wilcoxon(a0, a1).pvalue)
        except ValueError:
            p_w = float("nan")
        dmu, dh = _ci(diff)
        cell_c = "-"
        if best_base:
            bb = np.array(list(acc[best_base].values()))
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, len(seeds), len(seeds))
                j = rng.integers(0, len(bb), len(bb))
                den = a0[i].mean() - bb[j].mean()
                if den != 0:
                    boots.append(((a0[i] - a1[i]).mean() / den, den))
            dens = np.array([b[1] for b in boots])
            if len(dens) and (np.quantile(dens, 0.025) > 0 or np.quantile(dens, 0.975) < 0):
                cs = np.array([b[0] for b in boots])
                cpt = diff.mean() / (a0.mean() - bb.mean())
                cell_c = f"{cpt:.2f} [{np.quantile(cs, .025):.2f}, {np.quantile(cs, .975):.2f}]"
            else:
                cell_c = "n/a (V0 not different from best baseline)"
        s_ok = sorted(set(ok[c0]) & set(ok[c1]))
        d_ok = [ok[c0][s] - ok[c1][s] for s in s_ok]
        cell_ok = (f"{np.mean(d_ok):.2f} (n={len(s_ok)})" if d_ok else "-")
        rows.append([m, f"{dmu:.2f} ± {dh:.2f}", p_t, p_w, cell_c, len(seeds), cell_ok])
        pvals.append(p_t)
    if rows:
        adj = _holm(pvals)
        lines += ["", "## RQ1: does the conjugate term matter? (V0 − V1, paired by seed)", "",
                  f"Best tuned baseline: **{best_base}**. C = (V0 − V1) / (V0 − best baseline), "
                  "bootstrap 95% CI; reported only when V0 differs from the best baseline.", "",
                  "| Method | V0 − V1 (pp) | p (paired t) | p (Holm) | p (Wilcoxon) | C | n | V0 − V1, seeds where both trained |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r, pa in zip(rows, adj):
            lines.append(f"| {r[0]} | {r[1]} | {r[2]:.4f} | {pa:.4f} | {r[3]:.4f} | {r[4]} | {r[5]} | {r[6]} |")
        n_min = min(r[5] for r in rows)
        lines.append(f"\nNote: with n = {n_min} the smallest possible two-sided Wilcoxon p is "
                     f"{2 / 2 ** n_min:.4g}, so it serves only as a robustness check.")

    # ---- Time to target -----------------------------------------------------
    if "adamw" in runs:
        target = 0.95 * np.mean([r["best_val_acc"] for r in runs["adamw"].values()])
        lines += ["", f"## Time to target (val acc ≥ {100 * target:.2f}%, 95% of AdamW)", "",
                  "| Config | Epochs (mean) | Train time to target, min (mean) | Runs reaching target |",
                  "| --- | --- | --- | --- |"]
        for c in sorted(runs):
            eps_, ts = [], []
            for r in runs[c].values():
                hit = next((h for h in r["history"] if h["val_acc"] >= target), None)
                if hit:
                    eps_.append(hit["epoch"])
                    if c in timing:  # epochs x steps x time per step measured alone
                        ts.append(hit["epoch"] * r["steps_per_epoch"]
                                  * timing[c]["sec_per_step"] / 60)
                    else:
                        ts.append(hit["train_time"] / 60)
            lines.append(f"| {c} | {np.mean(eps_):.1f} | {np.mean(ts):.1f} | {len(eps_)}/{len(runs[c])} |"
                         if eps_ else f"| {c} | - | - | 0/{len(runs[c])} |")

    # ---- RQ3: conjugacy -----------------------------------------------------
    lines += ["", "## RQ3: conjugacy (median over the second half of training)", "",
              "kappa near 0 = conjugate. `step` uses successive parameter updates (all optimizers); "
              "`dir` uses the raw CG directions D_t, D_{t-1}. rho = |CG correction| / |g|.", "",
              "| Config | kappa (step) | kappa (dir) | rho | Negative-curvature steps |",
              "| --- | --- | --- | --- | --- |"]
    for c in sorted(runs):
        ks, kd, rho, neg, tot = [], [], [], 0, 0
        for r in runs[c].values():
            recs = r.get("conjugacy", [])
            half = [x for x in recs if x["step"] >= r["epochs"] * r["steps_per_epoch"] / 2]
            for x in half:
                tot += 1
                if math.isfinite(x.get("step_kappa", float("nan"))):
                    ks.append(x["step_kappa"])
                if "dir_kappa" in x and math.isfinite(x["dir_kappa"]):
                    kd.append(x["dir_kappa"])
                if "rho" in x:
                    rho.append(x["rho"])
                neg += bool(x.get("step_uHu_negative") or x.get("step_wHw_negative"))
        if tot:
            f = lambda v: f"{np.median(v):.3g}" if v else "-"
            lines.append(f"| {c} | {f(ks)} | {f(kd)} | {f(rho)} | {neg}/{tot} |")

    md = "\n".join(lines) + "\n"
    path = os.path.join(root, f"summary_{task}.md")
    with open(path, "w") as fh:
        fh.write(md)
    print(md)
    print(f"written: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default="results")
    common.add_argument("--data", default="data")
    common.add_argument("--subset", type=int, help="smoke tests only")
    common.add_argument("--workers", type=int, default=4)
    common.add_argument("--device")
    common.add_argument("--no-amp", action="store_true")
    common.add_argument("--parallel", type=int, default=1,
                        help="training runs at the same time on the GPU")
    t = sub.add_parser("tune", parents=[common])
    t.add_argument("--task", required=True, choices=TASKS)
    t.add_argument("--config", required=True, help="method:variant, e.g. vttcg:V1")
    t.add_argument("--trials", type=int, default=20)
    t.add_argument("--epochs", type=int)
    t.add_argument("--lr-only", action="store_true")
    t.add_argument("--prune", action="store_true", help="stop weak trials early")
    f = sub.add_parser("final", parents=[common])
    f.add_argument("--task", required=True, choices=TASKS)
    f.add_argument("--config", required=True)
    f.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    f.add_argument("--epochs", type=int)
    f.add_argument("--conj-every", type=int, default=500)
    p = sub.add_parser("plan")
    p.add_argument("--protocol", choices=PROTOCOLS, default="minimal")
    p.add_argument("--out", default="run_all.sh")
    p.add_argument("--root", default="results")
    rp = sub.add_parser("run", parents=[common], help="run a whole protocol")
    rp.add_argument("--protocol", choices=PROTOCOLS, default="fast")
    rp.add_argument("--tasks", nargs="+", choices=list(TASKS))
    es = sub.add_parser("estimate", parents=[common], help="time 1 epoch, project GPU-hours")
    es.add_argument("--protocol", choices=PROTOCOLS, default="fast")
    a_ = sub.add_parser("analyze")
    a_.add_argument("--task", required=True)
    a_.add_argument("--root", default="results")
    a = ap.parse_args()
    if a.cmd == "plan":
        return plan(a.protocol, a.out, a.root)
    if a.cmd == "analyze":
        return analyze(a.task, a.root)
    kw = dict(data=a.data, subset=a.subset, workers=a.workers,
              device=a.device, amp=not a.no_amp)
    if a.cmd == "run":
        return run_protocol(a.protocol, a.root, a.tasks, parallel=a.parallel, **kw)
    if a.cmd == "estimate":
        return estimate(a.protocol, a.root, parallel=a.parallel, **kw)
    m, v = parse_config(a.config)
    if a.cmd == "tune":
        tune(a.task, m, v, a.trials, a.epochs or TASKS[a.task]["epochs"],
             a.lr_only, a.root, parallel=a.parallel, prune=a.prune, **kw)
    else:
        final(a.task, m, v, a.seeds, a.root, parallel=a.parallel, epochs=a.epochs,
              conj_every=a.conj_every, **kw)


if __name__ == "__main__":
    main()
