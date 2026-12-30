# Isolating the Conjugate Term in Stochastic Conjugate Gradient Methods for Deep Learning

Code, tests and experiment scripts for the paper

> Maaz ur Rehman, Shuaibu Muhammad Audu and Hayoung Choi. *Isolating the Conjugate Term in Stochastic Conjugate Gradient Methods for Deep Learning.*

Stochastic conjugate gradient (CG) optimizers for deep learning attribute their gains to the conjugate search direction, but they also contain momentum and adaptive step sizes. This repository implements four published methods (CoBA, SCG, VTTCG and PVTTCG) as **one optimizer with switchable components**, so that the conjugate term can be switched off while everything else stays the same. It also contains the tuning protocol, the conjugacy diagnostics and every experiment reported in the paper.

## Contents

```
cgablate/
  optim.py        UnifiedCG (all four methods and their ablations) and a replica of the public VTTCG code
  registry.py     presets of the published methods, ablation variants, search spaces, published hyperparameters
  models.py       2-layer LSTM (IMDb), CIFAR ResNet-18, simple CNN of Kim et al. (2023) (MNIST)
  data.py         IMDb, CIFAR-10/100 and MNIST with fixed train/validation splits
  conjugacy.py    kappa (Hessian-based conjugacy measure), projected kappa, top Hessian eigenvectors
  train.py        one training run: evaluation, rho and kappa logging, checkpoints for resuming
  study.py        equal-budget tuning, final multi-seed runs, fallback rule, paired tests with Holm correction
  experiments.py  all further experiments of the paper and the report (tables and figures)
  revision2.py    additional experiments requested in the revision, and their analysis
tests/
  test_optim.py   correctness tests of the optimizers and of kappa
notebooks/
  run_all_colab.ipynb   runs everything on a free Colab T4 GPU, step by step
```

## Installation

```bash
git clone https://github.com/Maaz-Gull/cgablate.git
cd cgablate
pip install -r requirements.txt
python -m pytest -q tests        # expected: 12 passed, 3 skipped
```

The three skipped tests compare our implementation with the authors' public code. To run them, clone the authors' repositories into one folder, with the subfolders `VTTCG` ([kim-hansu/VTTCG](https://github.com/kim-hansu/VTTCG)), `202210-izumi` ([iiduka-researches/202210-izumi](https://github.com/iiduka-researches/202210-izumi)) and `202008-cg-like` (the CG-like Adam code of Iiduka and Kobayashi, 2020), and set `CGABLATE_REFS` to that folder.

## Quick start

On Google Colab, open `notebooks/run_all_colab.ipynb`, and run the cells in order. Results are kept in Google Drive, and every experiment can be resumed after a disconnect.

From the command line:

```bash
# one training run
python -m cgablate.train --task imdb_lstm --method vttcg --variant V1 \
    --lr 1e-3 --phase final --out results/test.json --data data

# the main IMDb study: tuning, 10 seeds, timing and analysis
python -m cgablate.experiments fast10 --root results --data data --parallel 3

# tables and figures
python -m cgablate.experiments report --root results
```

`V0` is the published method and `V1` the same method with its conjugate term switched off. Baselines are `sgd`, `adam`, `amsgrad` and `adamw`; CG methods are `coba`, `scg`, `vttcg` and `pvttcg`.

## Experiments in the paper

| Command (`python -m cgablate.experiments ...`) | Paper | Time on a T4 |
| --- | --- | --- |
| `fast10` | IMDb main study, 10 seeds (Sections 5.4, 5.6, 5.8, 5.11) | about 25 h |
| `repro` | Reproduction check, VTTCG on MNIST (Section 5.2) | about 3 h |
| `defaults` | Published hyperparameters, constant learning rate (Section 5.5) | about 4 h |
| `kappa_control` | Positive control for kappa (Section 5.7) | under 1 h |
| `diagnostics` | Projected kappa, cosine, noise fraction of y (Sections 5.7, 6) | about 9 h |
| `samehp` | V1 at the hyperparameters of V0, IMDb and CIFAR-10 (Sections 5.4, 5.9) | about 8 h |
| `batch` | Batch sizes 256 and 1024 (Section 5.10) | about 5 h |
| `cifar10` | ResNet-18 on CIFAR-10 (Section 5.9) | about 18 h |
| `momentum` | CIFAR-10, V1 with momentum at the V0 setting (Section 5.9) | about 3 h |
| `budget` | Twice the tuning budget (Section 7) | about 12 h |
| `report` | All tables and figures, written to `<root>/report/` | minutes |

Additional experiments of the revision (`python -m cgablate.revision2 ... --root <results> --data <data>`):

| Command | Paper |
| --- | --- |
| `matched` | V1 at the exact V0 setting for VTTCG and PVTTCG (Sections 5.4, 5.9) |
| `scg_parts` | SCG with delta = 0 and with -delta (Sections 4.1, 5.4, 5.9) |
| `interaction` | correction x projection on IMDb (Section 6) |
| `momentum` | CIFAR-10 PVTTCG-V1 + momentum 0.5/0.9/0.95, tuned learning rate, seeds 3-4 (Section 5.9) |
| `hessian` | kappa on several Hessian batches (Section 7) |
| `control` | deterministic control with more seeds (Section 5.7) |
| `horizon` | 5-epoch vs 20-epoch ranking of tuning trials (Section 7) |
| `searchseeds` | tuning repeated with new search seeds (Section 5.8) |
| `timing` | three timing repeats per configuration (Section 5.11) |
| `analyze` | prints all numbers of the revision experiments |

The per-seed JSON results used in the paper are in `cg_paper_results_20261230_0650.zip` (repository root).

Times are summed training time; with two or three runs sharing the GPU the wall-clock time is lower. `samehp` and `momentum` need the tuned settings of `fast10` and `cifar10`, and `diagnostics`, `batch` and `budget` need those of `fast10`. All experiments are resumable: finished runs are skipped.

Results are written as one JSON file per run, with the full per-epoch history, the conjugacy measurements and a summary:

```
results/<task>/tune/<config>/trial<k>.json     tuning trials
results/<task>/tune/<config>/best.json         selected setting
results/<task>/final/<config>/seed<s>.json     final runs
results/<task>/<experiment>/...                further experiments
results/report/summary.md, results/report/figures/
```

## Implementation notes

- **SCG**: `V0` follows the authors' public code, which uses `+delta` where the paper writes `-delta`. Our implementation matches that code exactly in float64 tests.
- **VTTCG**: `V0` implements the equations of the paper. The public code differs from them: its stored direction is never updated, so it performs an AdaGrad-type update. `vttcg_official` is an exact replica of that code and is used only in the reproduction check.
- **PVTTCG**: no public code exists. We follow Algorithm 1 of the paper, with the projection applied per weight tensor of dimension two or more. As in the paper, the radial component is removed before the elementwise step size, which makes the update unstable for weights whose gradient has been zero (Section 5.2).
- **CoBA**: implemented from the paper with the Hager–Zhang coefficient.
- **Precision**: IMDb runs use bfloat16 autocast when PyTorch reports support for it; CIFAR-10 runs use float16 with loss scaling on GPUs without native bfloat16, such as the T4. MNIST runs use float32.
- **Hessian-vector products** use double backpropagation; cuDNN is switched off for them only for the LSTM, whose cuDNN kernels cannot be differentiated twice in evaluation mode.

## Data

IMDb is downloaded from the Stanford archive (with the fast.ai copy of the same archive as a fallback), and CIFAR-10 and MNIST through torchvision. All three are cached in the data folder.

## Citation

The citation will be added when the paper is published.
