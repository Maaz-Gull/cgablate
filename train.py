"""Train one (task, optimizer, variant, hyperparameters, seed) configuration.

Writes a JSON result file with the full per-epoch history and a summary.
Runs are resumable: a checkpoint is written every few epochs and a finished
result file makes the run a no-op.

Example:
    python -m cgablate.train --task cifar100_resnet18 --method vttcg \
        --variant V1 --seed 0 --lr 1e-3 --out results/test.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import conjugacy as _conj
from . import data as D
from .conjugacy import _hvp_safe, conjugacy, conjugacy_extended
from .models import LSTMClassifier, ResNet18, SimpleCNN, ViTTiny, count_params
from .optim import UnifiedCG
from .registry import build_optimizer, config_name

TASKS = {
    # amp: "auto" = bfloat16 autocast when torch reports support (used for the
    # IMDb study); "fp16" = float16 autocast with loss scaling unless the GPU
    # has native bfloat16 (T4 has not); "none" = full float32.
    "cifar100_resnet18": dict(kind="cifar", classes=100, model="resnet18", epochs=200, bs=128, conj_bs=256, amp="fp16"),
    "imdb_lstm": dict(kind="imdb", classes=2, model="lstm", epochs=50, bs=64, conj_bs=128),
    "cifar10_resnet18": dict(kind="cifar", classes=10, model="resnet18", epochs=200, bs=128, conj_bs=256, amp="fp16"),
    # Kim et al. (2023), simple CNN on MNIST: reproduction check of VTTCG
    "mnist_cnn": dict(kind="mnist", classes=10, model="simplecnn", epochs=100, bs=128, conj_bs=512, amp="none"),
    "cifar10_vit": dict(kind="cifar", classes=10, model="vit", epochs=200, bs=128, conj_bs=512),
    # smoke-test task: random data, tiny CNN with batch norm, runs on CPU
    "synthetic": dict(kind="synthetic", classes=10, model="tiny", epochs=3, bs=64, conj_bs=128),
}


class TinyCNN(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, 2, 1)
        self.b1 = nn.BatchNorm2d(16)
        self.c2 = nn.Conv2d(16, 32, 3, 2, 1)
        self.b2 = nn.BatchNorm2d(32)
        self.fc = nn.Linear(32, classes)

    def forward(self, x):
        x = F.relu(self.b1(self.c1(x)))
        x = F.relu(self.b2(self.c2(x)))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_task(task, data_root, seed, subset=None, workers=4, batch_size=None):
    cfg = TASKS[task]
    bs = batch_size or cfg["bs"]
    if cfg["kind"] == "cifar":
        tr, va, te = D.cifar_loaders(os.path.join(data_root, "cifar"), cfg["classes"], bs,
                                     seed, workers=workers, subset=subset)
        model = ResNet18(cfg["classes"]) if cfg["model"] == "resnet18" else ViTTiny(cfg["classes"])
    elif cfg["kind"] == "mnist":
        tr, va, te = D.mnist_loaders(os.path.join(data_root, "mnist"), bs, seed, subset=subset)
        model = SimpleCNN(cfg["classes"])
    elif cfg["kind"] == "imdb":
        tr, va, te, vocab = D.imdb_loaders(os.path.join(data_root, "imdb"), bs, seed, subset=subset)
        model = LSTMClassifier(vocab)
    else:
        tr, va, te = D.synthetic_loaders(bs, seed)
        model = TinyCNN(cfg["classes"])
    return cfg, model, tr, va, te


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype):
    model.eval()
    tot, correct, loss = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        loss += F.cross_entropy(out.float(), y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        tot += y.numel()
    model.train()
    return loss / tot, correct / tot


def fixed_batch(loader, n, device):
    xs, ys, got = [], [], 0
    for x, y in loader:
        xs.append(x)
        ys.append(y)
        got += len(y)
        if got >= n:
            break
    return torch.cat(xs)[:n].to(device), torch.cat(ys)[:n].to(device)


def offset_batch(loader, n, skip, device):
    """Examples skip .. skip+n-1 of a loader in its iteration order."""
    xs, ys, got = [], [], 0
    for x, y in loader:
        xs.append(x)
        ys.append(y)
        got += len(y)
        if got >= skip + n:
            break
    return (torch.cat(xs)[skip:skip + n].to(device),
            torch.cat(ys)[skip:skip + n].to(device))


def _is_oom(err):
    return isinstance(err, torch.cuda.OutOfMemoryError) or "out of memory" in str(err).lower()


def _safe_conjugacy(model, params, batch, u, w, log, min_size=16):
    """Conjugacy measurement that never kills the training run: on GPU
    out-of-memory it halves the measurement batch (kept for later
    measurements) and retries; returns (result or None, batch)."""
    while True:
        try:
            out = conjugacy(model, params, F.cross_entropy, batch, u, w)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()   # give the memory back to other runs
            return out, batch
        except RuntimeError as err:
            if not _is_oom(err):
                raise
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            n = len(batch[1])
            if n // 2 < min_size:
                log(f"conjugacy measurement skipped: out of GPU memory even with {n} examples")
                return None, batch
            batch = (batch[0][: n // 2], batch[1][: n // 2])
            log(f"conjugacy measurement: GPU memory full, using {n // 2} examples instead of {n}")


def _median_at(folder, epoch, exclude=None, min_refs=3):
    """Median validation accuracy at `epoch` over finished, unpruned trials."""
    vals = []
    for f in os.listdir(folder) if os.path.isdir(folder) else []:
        path = os.path.join(folder, f)
        if not f.startswith("trial") or not f.endswith(".json") or path == exclude:
            continue
        try:
            with open(path) as fh:
                r = json.load(fh)
        except (OSError, ValueError):
            continue
        if r.get("complete") and not r.get("pruned") and len(r["history"]) >= epoch:
            vals.append(r["history"][epoch - 1]["val_acc"])
    return float(np.median(vals)) if len(vals) >= min_refs else None


def len_bs(loader):
    return getattr(loader, "batch_size", None)


def _flat_grad(model, params, batch):
    x, y = batch
    with _hvp_safe(), torch.enable_grad():
        loss = F.cross_entropy(model(x), y)
        return [g.detach() for g in torch.autograd.grad(loss, params)]


def _ynoise(model, params, prev, cur_batch, step, epoch):
    """How much of y_{t-1} = g_t - g_{t-1} is sampling noise?
    y_cons uses consecutive mini-batches (what the optimizer sees), y_same
    evaluates both gradients on the current batch (curvature only). Model in
    eval mode so dropout does not add noise."""
    was = model.training
    model.eval()
    try:
        x_prev, b_prev = prev
        g1 = _flat_grad(model, params, cur_batch)            # g(x_t; B_t)
        saved = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, q in zip(params, x_prev):
                p.copy_(q)
        g0_same = _flat_grad(model, params, cur_batch)       # g(x_{t-1}; B_t)
        g0_cons = _flat_grad(model, params, b_prev)          # g(x_{t-1}; B_{t-1})
        with torch.no_grad():
            for p, q in zip(params, saved):
                p.copy_(q)

        def n2(vs):
            return float(sum((v.float() ** 2).sum() for v in vs))
        y_cons = [a - b for a, b in zip(g1, g0_cons)]
        y_same = [a - b for a, b in zip(g1, g0_same)]
        noise = [a - b for a, b in zip(g0_same, g0_cons)]     # y_same - y_cons, sign-flipped
        nc, ns, nn_ = n2(y_cons), n2(y_same), n2(noise)
        return dict(step=step, epoch=epoch, y_cons=math.sqrt(nc), y_same=math.sqrt(ns),
                    noise_frac=math.sqrt(nn_ / nc) if nc > 0 else float("nan"),
                    g_norm=math.sqrt(n2(g1)))
    finally:
        model.train(was)


def run(task, method, variant, hp, seed, out, *, epochs=None, phase="tune",
        data_root="data", conj_every=500, subset=None, amp=True, device=None,
        workers=4, batch_size=None, ckpt_every=5, log=print,
        prune_dir=None, prune_after=2, prune_min_refs=3, schedule="cosine",
        conj_topk=0, conj_iters=10, ynoise_every=0, conj_bs=None, conj_extra=0):
    """Train one configuration. With `prune_dir` (tuning only), the run stops
    early when, at epoch >= prune_after, its validation accuracy is below the
    median of the finished trials in that folder at the same epoch (median
    pruning, as in Optuna's MedianPruner)."""
    if os.path.exists(out):
        with open(out) as fh:
            res = json.load(fh)
        if res.get("complete"):
            log(f"skip (done): {out}")
            return res
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(seed)
    torch.backends.cudnn.benchmark = True
    cfg, model, tr, va, te = make_task(task, data_root, seed, subset, workers, batch_size)
    _conj.HVP_DISABLE_CUDNN = cfg["model"] == "lstm"   # see conjugacy.HVP_DISABLE_CUDNN
    epochs = epochs or cfg["epochs"]
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = build_optimizer(method, variant, params, hp)
    steps_per_epoch = len(tr)
    total = epochs * steps_per_epoch
    if schedule == "constant":   # the published methods used constant rates
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    else:                        # cosine decay over this run's own length
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    amp_mode = cfg.get("amp", "auto") if amp else "none"
    native_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    if device.type != "cuda" or amp_mode == "none":
        amp_dtype = None
    elif amp_mode == "fp16":
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    else:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    track_conj = phase == "final" and conj_every > 0
    conj_batch = (fixed_batch(va, conj_bs or cfg["conj_bs"], device)
                  if track_conj or ynoise_every else None)
    # optional extra Hessian batches (revision 2, comment M15): further disjoint
    # validation batches and one fixed training batch, all in evaluation mode
    extra_batches = []
    if track_conj and conj_extra:
        nb = conj_bs or cfg["conj_bs"]
        for k in range(1, conj_extra + 1):
            extra_batches.append((f"val{k}", offset_batch(va, nb, k * nb, device)))
        extra_batches.append(("train", fixed_batch(tr, nb, device)))

    res = dict(task=task, method=method, variant=variant,
               config=config_name(method, variant), hp=hp, seed=seed,
               phase=phase, epochs=epochs, steps_per_epoch=steps_per_epoch,
               n_params=count_params(model), device=str(device),
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               torch=torch.__version__, amp=str(amp_dtype), history=[],
               conjugacy=[], ynoise=[], schedule=schedule, batch_size=len_bs(tr),
               diverged=False, complete=False)
    best_val, start_epoch, train_time, step = -1.0, 0, 0.0, 0
    ckpt = out + ".ckpt"
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if "scaler" in st:
            scaler.load_state_dict(st["scaler"])
        sched.load_state_dict(st["sched"])
        res, best_val, start_epoch = st["res"], st["best_val"], st["epoch"]
        train_time, step = st["train_time"], st["step"]
        # RNG states must be CPU ByteTensors; map_location=device moved them
        # to the GPU, so bring them back before restoring.
        _cpu = lambda t: t.detach().to("cpu", torch.uint8) if torch.is_tensor(t) else t
        torch.set_rng_state(_cpu(st["rng_cpu"]))
        if device.type == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([_cpu(t) for t in st["rng_cuda"]])
        if getattr(tr, "generator", None) is not None and st.get("rng_loader") is not None:
            tr.generator.set_state(_cpu(st["rng_loader"]))
        log(f"resumed from epoch {start_epoch}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.train()
    ny_prev = None
    meas = None  # conjugacy measurement in progress: snapshots x0, x1
    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        run_loss = torch.zeros((), device=device)
        run_correct = torch.zeros((), device=device)
        run_n = 0
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if track_conj and meas is None and step > 0 and step % conj_every == 0:
                meas = {"x0": [p.detach().clone() for p in params]}
                if isinstance(opt, UnifiedCG):
                    opt.track_stats = True
            if ynoise_every and step > 0 and step % ynoise_every == 0 and ny_prev is not None:
                res["ynoise"].append(_ynoise(model, params, ny_prev, (x, y), step, epoch))
                ny_prev = None
            if ynoise_every and (step + 1) % ynoise_every == 0:
                # remember x_{t-1} and B_{t-1} for the measurement at the next step
                ny_prev = ([p.detach().clone() for p in params], (x, y))
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out_ = model(x)
                loss = F.cross_entropy(out_.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_loss += loss.detach() * len(y)
            run_correct += (out_.argmax(1) == y).sum()
            run_n += len(y)
            if meas is not None:
                if "x1" not in meas:
                    meas["x1"] = [p.detach().clone() for p in params]
                else:
                    # successive parameter steps: w = x1 - x0, u = x2 - x1
                    x1 = meas["x1"]
                    u = [p.detach() - a for p, a in zip(params, x1)]
                    w = [a - b for a, b in zip(x1, meas["x0"])]
                    rec = dict(step=step, epoch=epoch)
                    eig = None
                    if conj_topk:
                        r1 = conjugacy_extended(model, params, F.cross_entropy, conj_batch,
                                                u, w, topk=conj_topk, iters=conj_iters)
                        eig = r1.pop("_eig", None)
                    else:
                        r1, conj_batch = _safe_conjugacy(model, params, conj_batch, u, w, log)
                    rec.update({f"step_{k}": v for k, v in (r1 or {}).items()})
                    rec["conj_batch"] = len(conj_batch[1])
                    if extra_batches:
                        rec["extra"] = []
                        for lab, eb in extra_batches:
                            r_e, _ = _safe_conjugacy(model, params, eb, u, w, log)
                            rec["extra"].append(dict(batch=lab, **(r_e or {})))
                    del u, w
                    if isinstance(opt, UnifiedCG):
                        dirs = opt.directions()
                        if dirs is not None:  # raw CG directions D_t, D_{t-1}
                            if conj_topk:
                                r2 = conjugacy_extended(model, params, F.cross_entropy,
                                                        conj_batch, dirs[0], dirs[1],
                                                        topk=conj_topk, eig=eig)
                                r2.pop("_eig", None)
                            else:
                                r2, conj_batch = _safe_conjugacy(model, params, conj_batch,
                                                                 dirs[0], dirs[1], log)
                            rec.update({f"dir_{k}": v for k, v in (r2 or {}).items()})
                        rec.update(opt.last_stats)
                        opt.track_stats = False
                        opt.clear_tracking()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    res["conjugacy"].append(rec)
                    meas = None
        if run_n and not math.isfinite(float(run_loss)):
            res["diverged"] = True
        run_loss, run_correct = float(run_loss), float(run_correct)
        if res["diverged"]:
            log(f"diverged at epoch {epoch}")
            break
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time += time.perf_counter() - t0
        val_loss, val_acc = evaluate(model, va, device, amp_dtype)
        rec = dict(epoch=epoch + 1, train_loss=run_loss / max(run_n, 1),
                   train_acc=run_correct / max(run_n, 1), val_loss=val_loss,
                   val_acc=val_acc, train_time=train_time,
                   lr=sched.get_last_lr()[0])
        if not math.isfinite(rec["train_loss"]):
            res["diverged"] = True
        if val_acc > best_val:
            best_val = val_acc
            res["best_val_acc"], res["best_epoch"] = val_acc, epoch + 1
            if phase == "final":  # test is evaluated only at best-val checkpoints
                _, res["test_acc_at_best_val"] = evaluate(model, te, device, amp_dtype)
        res["history"].append(rec)
        if prune_dir and epoch + 1 >= prune_after and not res.get("pruned"):
            med = _median_at(prune_dir, epoch + 1, exclude=out, min_refs=prune_min_refs)
            if med is not None and val_acc < med:
                res["pruned"] = True
                res["pruned_at"] = epoch + 1
                log(f"[{res['config']} s{seed}] ep {epoch + 1}: val {val_acc:.4f} below "
                    f"median {med:.4f} of finished trials -> stopped early")
                break
        log(f"[{res['config']} s{seed}] ep {epoch + 1}/{epochs} loss {rec['train_loss']:.4f} "
            f"val {val_acc:.4f} best {best_val:.4f} t {train_time:.0f}s")
        if ckpt_every and (epoch + 1) % ckpt_every == 0 and epoch + 1 < epochs:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), res=res, best_val=best_val,
                            epoch=epoch + 1, train_time=train_time, step=step,
                            rng_cpu=torch.get_rng_state(),
                            rng_cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                            rng_loader=tr.generator.get_state() if getattr(tr, "generator", None) else None,
                            scaler=scaler.state_dict()),
                       ckpt)
        if res["diverged"]:
            break

    if phase == "final" and not res["diverged"]:
        _, res["test_acc_final"] = evaluate(model, te, device, amp_dtype)
    hist = res["history"]
    res["final_train_loss"] = (float(np.mean([h["train_loss"] for h in hist[-5:]]))
                               if hist else float("nan"))
    res.setdefault("best_val_acc", float("nan"))
    res["train_time_s"] = train_time
    res["sec_per_step"] = train_time / max(step, 1)
    res["peak_mem_gb"] = (torch.cuda.max_memory_allocated() / 1e9
                          if device.type == "cuda" else None)
    if isinstance(opt, UnifiedCG):
        res["restarts"] = opt.restarts
    res["complete"] = True
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--method", required=True)
    ap.add_argument("--variant", default="V0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hp", default="{}", help="JSON dict of hyperparameters")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--phase", default="tune", choices=["tune", "final"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--subset", type=int)
    ap.add_argument("--conj-every", type=int, default=500)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device")
    ap.add_argument("--prune-dir", help="median pruning against finished trials here")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "constant"])
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--conj-bs", type=int, help="examples in the Hessian batch")
    ap.add_argument("--conj-topk", type=int, default=0,
                    help="also report kappa after projecting out the top-k Hessian eigenvectors")
    ap.add_argument("--ynoise-every", type=int, default=0,
                    help="measure the sampling noise in y_{t-1} every N steps")
    ap.add_argument("--conj-extra", type=int, default=0,
                    help="also measure kappa on N further validation batches and one training batch")
    a = ap.parse_args()
    hp = json.loads(a.hp)
    if a.lr is not None:
        hp["lr"] = a.lr
    run(a.task, a.method, a.variant, hp, a.seed, a.out, epochs=a.epochs,
        phase=a.phase, data_root=a.data, conj_every=a.conj_every,
        subset=a.subset, amp=not a.no_amp, device=a.device, workers=a.workers,
        prune_dir=a.prune_dir, schedule=a.schedule, batch_size=a.batch_size,
        conj_topk=a.conj_topk, ynoise_every=a.ynoise_every, conj_bs=a.conj_bs,
        conj_extra=a.conj_extra)


if __name__ == "__main__":
    main()
