#!/usr/bin/env python3
"""Best case by window length: the simgen.py genome subset (same --frac and --seed), each genome's windows redrawn at
another length L from its own pooled 5-mer frequencies, as many windows per genome as it has real 10 kb windows.

  mult_L  Multinomial(T, p), T = 1000 L - 4 k-mers: sampling noise only
  dm_L    Dirichlet-multinomial with the genome's alpha0 fitted on its trimmed 10 kb windows (simgen.py): the window's
          own frequency vector varies around the genome's by a fixed amount in frequency space, so its share of the
          total variance grows as sampling noise shrinks with L

usage: simlen.py LIST GENOMES OUT --kb L [--frac 0.1] [--seed 3]
  OUT/mult_<L>k.fsb, OUT/dm_<L>k.fsb (FSB2)
"""
import argparse, os, struct, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("list"); ap.add_argument("genomes"); ap.add_argument("out")
ap.add_argument("--kb", type=int, required=True)
ap.add_argument("--frac", type=float, default=0.1); ap.add_argument("--seed", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
rng = np.random.default_rng(a.seed)
G = pd.read_csv(a.genomes, sep="\t", usecols=["accession"], dtype=str)
keep = set(G.accession[rng.random(len(G)) < a.frac])         # the same draw as simgen.py
rng = np.random.default_rng(a.seed * 1000 + a.kb)
T = 1000 * a.kb - 4
log(f"{len(keep)} genomes, {a.kb} kb windows ({T} k-mers)")

SETS = ("mult", "dm")
name = {s: f"{s}_{a.kb}k" for s in SETS}
tmp = {s: open(os.path.join(a.out, name[s] + ".rows"), "wb") for s in SETS}
ids = {s: [] for s in SETS}

def emit(s, X, I):
    tmp[s].write(X.astype(np.uint16).tobytes()); ids[s].extend(I)

def genome(X, I):
    n = len(X); Tw = X.sum(1)
    p = X.sum(0) / X.sum(); f = X / Tw[:, None]
    d = np.sqrt(((np.sqrt(f) - np.sqrt(f).mean(0)) ** 2).sum(1))
    inner = d <= np.quantile(d, 0.9) if n >= 10 else np.ones(n, bool)
    vm = (p * (1 - p) / Tw.mean()).sum()
    phi = f[inner].var(0, ddof=1).sum() / vm if inner.sum() > 1 else 1.0
    pp = np.maximum(p, 1e-12); pp /= pp.sum()
    emit("mult", rng.multinomial(T, pp, size=n), I)
    if phi > 1.0001 and np.isfinite(phi):
        a0 = max((Tw.mean() - phi) / (phi - 1), 1.0)
        emit("dm", rng.multinomial(T, rng.dirichlet(a0 * pp + 1e-9, size=n)), I)
    else:
        emit("dm", rng.multinomial(T, pp, size=n), I)

paths = [l.strip() for l in open(a.list) if l.strip()]
ng = 0
for si, path in enumerate(paths):
    with open(path, "rb") as fh:
        mg = fh.read(4); D, N = struct.unpack("<iq", fh.read(12))
        vt = {b"FSB1": np.float32, b"FSB2": np.uint16}[mg]
        X = np.fromfile(fh, vt, count=D * N).reshape(N, D)
        I = fh.read().decode().split("\n")[:N]
    acc = np.array(["_".join(s.split("_", 2)[:2]) for s in I])
    starts = np.flatnonzero(np.r_[True, acc[1:] != acc[:-1]]); ends = np.r_[starts[1:], N]
    for s0, e0 in zip(starts, ends):
        if acc[s0] in keep: genome(X[s0:e0].astype(np.float64), I[s0:e0]); ng += 1
    log(f"shard {si}: {ng} genomes, {len(ids['mult'])} windows")
    del X

for s in SETS:
    tmp[s].close()
    n = len(ids[s]); rows = os.path.join(a.out, name[s] + ".rows")
    assert os.path.getsize(rows) == n * 512 * 2
    with open(os.path.join(a.out, name[s] + ".fsb"), "wb") as o, open(rows, "rb") as r:
        o.write(b"FSB2"); o.write(struct.pack("<iq", 512, n))
        while True:
            b = r.read(1 << 26)
            if not b: break
            o.write(b)
        o.write("\n".join(ids[s]).encode())
    os.remove(rows)
    log(f"{name[s]}: {n} windows")
