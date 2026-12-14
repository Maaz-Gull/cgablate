"""Datasets with a fixed train/validation split (split seed independent of run seed).

CIFAR-10/100: torchvision download, 5,000 training images held out for validation.
IMDb: Stanford aclImdb archive, simple word tokenizer, 20k vocabulary, length 256,
2,500 training reviews held out for validation.
"""
from __future__ import annotations

import collections
import os
import re
import tarfile
import urllib.request

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

SPLIT_SEED = 12345
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
# The same archive (same files and file names) as repackaged by fast.ai; used
# when the Stanford server cannot be reached.
IMDB_MIRRORS = [IMDB_URL, "https://s3.amazonaws.com/fast-ai-nlp/imdb.tgz"]


def _download(urls, dest, tries=3):
    """Download the first reachable URL to `dest` (atomic: write, then rename)."""
    import time
    errors = []
    for url in urls:
        for k in range(tries):
            tmp = f"{dest}.part{os.getpid()}"
            try:
                print(f"downloading {url} ...", flush=True)
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, dest)
                return url
            except Exception as err:  # network errors of any kind
                errors.append(f"{url}: {err}")
                if os.path.exists(tmp):
                    os.remove(tmp)
                time.sleep(5 * (k + 1))
    raise RuntimeError("could not download from any mirror:\n  " + "\n  ".join(errors))


def _fetch_imdb(root):
    """Download and extract aclImdb into root/aclImdb (Stanford, else mirror)."""
    import shutil
    tgz = os.path.join(root, "aclImdb.tgz")
    if not os.path.exists(tgz):
        _download(IMDB_MIRRORS, tgz)
    tmp_dir = os.path.join(root, f"_extract{os.getpid()}")
    with tarfile.open(tgz) as tf:
        try:
            tf.extractall(tmp_dir, filter="data")
        except TypeError:  # Python < 3.11.4
            tf.extractall(tmp_dir)
    top = next(os.path.join(tmp_dir, d) for d in os.listdir(tmp_dir)
               if os.path.isdir(os.path.join(tmp_dir, d, "train", "neg")))
    for split in ("train", "test"):
        for lab in ("neg", "pos"):
            n = len(os.listdir(os.path.join(top, split, lab)))
            if n != 12500:
                raise RuntimeError(f"IMDb archive looks wrong: {split}/{lab} has {n} files")
    dest = os.path.join(root, "aclImdb")
    if not os.path.isdir(dest):
        os.replace(top, dest)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def _split(n, n_val):
    g = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(n, generator=g).tolist()
    return perm[n_val:], perm[:n_val]


# ------------------------------- CIFAR ------------------------------------- #
def cifar_loaders(root, num_classes, batch_size, seed, workers=4, subset=None):
    import torchvision
    import torchvision.transforms as T
    if num_classes == 10:
        ds, mean, std = torchvision.datasets.CIFAR10, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    else:
        ds, mean, std = torchvision.datasets.CIFAR100, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(mean, std)])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    full_aug = ds(root, train=True, download=True, transform=train_tf)
    full_plain = ds(root, train=True, download=True, transform=test_tf)
    test = ds(root, train=False, download=True, transform=test_tf)
    tr_idx, va_idx = _split(len(full_aug), 5000)
    if subset:  # smoke tests only
        tr_idx, va_idx = tr_idx[:subset], va_idx[: max(subset // 5, 64)]
        test = Subset(test, list(range(max(subset // 5, 64))))
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=workers > 0)
    train = DataLoader(Subset(full_aug, tr_idx), batch_size, shuffle=True,
                       drop_last=True, generator=g, **kw)
    val = DataLoader(Subset(full_plain, va_idx), 512, shuffle=False, **kw)
    test = DataLoader(test, 512, shuffle=False, **kw)
    return train, val, test


# ------------------------------- IMDb -------------------------------------- #
_TOKEN = re.compile(r"[a-z0-9']+")


def _read_imdb(root, split):
    texts, labels = [], []
    for lab, name in ((0, "neg"), (1, "pos")):
        d = os.path.join(root, "aclImdb", split, name)
        for f in sorted(os.listdir(d)):
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                texts.append(fh.read().lower().replace("<br />", " "))
            labels.append(lab)
    return texts, labels


def _imdb_tensors(root, vocab_size=20000, max_len=256):
    cache = os.path.join(root, f"imdb_v{vocab_size}_l{max_len}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    os.makedirs(root, exist_ok=True)
    if not os.path.isdir(os.path.join(root, "aclImdb")):
        _fetch_imdb(root)
    tr_t, tr_y = _read_imdb(root, "train")
    te_t, te_y = _read_imdb(root, "test")
    tr_idx, _ = _split(len(tr_t), 2500)
    counts = collections.Counter()
    for i in tr_idx:  # vocabulary from the training part only
        counts.update(_TOKEN.findall(tr_t[i]))
    itos = [w for w, _ in counts.most_common(vocab_size - 2)]
    stoi = {w: i + 2 for i, w in enumerate(itos)}  # 0 pad, 1 unk

    def enc(texts):
        out = torch.zeros(len(texts), max_len, dtype=torch.long)
        for r, t in enumerate(texts):
            ids = [stoi.get(w, 1) for w in _TOKEN.findall(t)][:max_len]
            if ids:
                out[r, : len(ids)] = torch.tensor(ids)
        return out

    data = dict(xtr=enc(tr_t), ytr=torch.tensor(tr_y), xte=enc(te_t),
                yte=torch.tensor(te_y), vocab=vocab_size)
    torch.save(data, cache)
    return data


def imdb_loaders(root, batch_size, seed, subset=None):
    d = _imdb_tensors(root)
    tr_idx, va_idx = _split(len(d["ytr"]), 2500)
    if subset:
        tr_idx, va_idx = tr_idx[:subset], va_idx[: max(subset // 5, 64)]
    train = TensorDataset(d["xtr"][tr_idx], d["ytr"][tr_idx])
    val = TensorDataset(d["xtr"][va_idx], d["ytr"][va_idx])
    te_idx = torch.arange(len(d["yte"]))
    if subset:  # labels are sorted, so take a random sample
        te_idx = torch.randperm(len(d["yte"]), generator=torch.Generator().manual_seed(0))
        te_idx = te_idx[: max(subset // 5, 64)]
    test = TensorDataset(d["xte"][te_idx], d["yte"][te_idx])
    g = torch.Generator().manual_seed(seed)
    return (DataLoader(train, batch_size, shuffle=True, drop_last=True, generator=g),
            DataLoader(val, 512), DataLoader(test, 512), d["vocab"])


# ------------------------------- MNIST ------------------------------------- #
def _mnist_tensors(root):
    """MNIST as uint8 tensors, cached in root/mnist_tensors.pt."""
    cache = os.path.join(root, "mnist_tensors.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    import torchvision
    os.makedirs(root, exist_ok=True)
    tr = torchvision.datasets.MNIST(root, train=True, download=True)
    te = torchvision.datasets.MNIST(root, train=False, download=True)
    d = dict(xtr=tr.data.clone(), ytr=tr.targets.clone(),
             xte=te.data.clone(), yte=te.targets.clone())
    torch.save(d, cache)
    return d


def mnist_loaders(root, batch_size, seed, subset=None):
    """MNIST with 5,000 training images held out for validation; images are
    scaled to [0, 1] and normalised with the usual mean/std (no augmentation),
    as in the simple-CNN experiment of Kim et al. (2023)."""
    d = _mnist_tensors(root)

    def prep(x):
        return ((x.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    tr_idx, va_idx = _split(len(d["ytr"]), 5000)
    if subset:
        tr_idx, va_idx = tr_idx[:subset], va_idx[: max(subset // 5, 64)]
    xtr = prep(d["xtr"])
    train = TensorDataset(xtr[tr_idx], d["ytr"][tr_idx])
    val = TensorDataset(xtr[va_idx], d["ytr"][va_idx])
    te = TensorDataset(prep(d["xte"]), d["yte"])
    if subset:
        te = Subset(te, list(range(max(subset // 5, 64))))
    g = torch.Generator().manual_seed(seed)
    return (DataLoader(train, batch_size, shuffle=True, drop_last=True, generator=g),
            DataLoader(val, 1000), DataLoader(te, 1000))


# ------------------------------- synthetic --------------------------------- #
def synthetic_loaders(batch_size, seed, n=2048):
    """Small learnable image task for smoke tests (no download): each class
    shifts the per-channel mean of Gaussian noise images."""
    g = torch.Generator().manual_seed(SPLIT_SEED)
    y = torch.randint(0, 10, (n,), generator=g)
    means = torch.randn(10, 3, generator=g)
    x = torch.randn(n, 3, 32, 32, generator=g) + 0.5 * means[y][:, :, None, None]
    tr, va = _split(n, n // 5)
    ds = TensorDataset(x, y)
    gs = torch.Generator().manual_seed(seed)
    return (DataLoader(Subset(ds, tr), batch_size, shuffle=True, drop_last=True, generator=gs),
            DataLoader(Subset(ds, va), 256), DataLoader(Subset(ds, va), 256))


def prepare(data_root, which=("imdb", "mnist", "cifar10")):
    """Download and cache the datasets once, before parallel runs start."""
    if "imdb" in which:
        _imdb_tensors(os.path.join(data_root, "imdb"))
        print("IMDb ready", flush=True)
    if "mnist" in which:
        _mnist_tensors(os.path.join(data_root, "mnist"))
        print("MNIST ready", flush=True)
    if "cifar10" in which or "cifar100" in which:
        import torchvision
        for name, ds in (("cifar10", torchvision.datasets.CIFAR10),
                         ("cifar100", torchvision.datasets.CIFAR100)):
            if name in which:
                for train in (True, False):
                    ds(os.path.join(data_root, "cifar"), train=train, download=True)
                print(f"{name} ready", flush=True)


if __name__ == "__main__":
    import sys
    prepare(sys.argv[1], tuple(sys.argv[2:]) or ("imdb", "mnist", "cifar10"))
