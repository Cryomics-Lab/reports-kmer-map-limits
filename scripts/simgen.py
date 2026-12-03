#!/usr/bin/env python3
"""Best-case data for k-mer + t-SNE: windows drawn from each real genome's own 5-mer distribution, for a random subset
of genomes, beside the real windows of the same genomes.

  real   the subset's real windows
  trim   the same without each genome's 10% of windows farthest from its mean (sqrt-frequency space): real genomes with
         their compositional outliers (islands, phage, plasmids) removed
  mult   each window redrawn as a multinomial from its genome's pooled 5-mer frequencies, same k-mer total: sampling
         noise only (one canonical count per k-mer position, so a window of T counts is Multinomial(T, p))
  dm     Dirichlet-multinomial: the window's frequencies vary around the genome's as much as the trimmed real
         windows do (variance inflation phi over multinomial, fitted per genome), but without their direction:
         real genome-wide heterogeneity, no islands
Overlapping k-mers along a real sequence are not independent, so mult slightly understates real sampling noise; dm
absorbs that through phi.

usage: simgen.py LIST GENOMES OUT [--frac 0.1] [--seed 3]
  OUT/{real,trim,mult,dm}.fsb (FSB2), OUT/sim_genomes.tsv (accession, windows, phi_all, phi_trim, alpha0)
"""
import argparse, os, struct, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("list"); ap.add_argument("genomes"); ap.add_argument("out")
ap.add_argument("--frac", type=float, default=0.1); ap.add_argument("--seed", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
rng = np.random.default_rng(a.seed)
G = pd.read_csv(a.genomes, sep="\t", usecols=["accession"], dtype=str)
keep = set(G.accession[rng.random(len(G)) < a.frac])
log(f"{len(keep)} of {len(G)} genomes")

SETS = ("real", "trim", "mult", "dm")
tmp = {s: open(os.path.join(a.out, s + ".rows"), "wb") for s in SETS}
ids = {s: [] for s in SETS}
gout = []

def emit(s, X, I):
    tmp[s].write(np.rint(X).astype(np.uint16).tobytes()); ids[s].extend(I)

def genome(acc, X, I):
    n = len(X); T = X.sum(1); m = np.rint(T).astype(np.int64)
    p = X.sum(0) / X.sum()
    f = X / T[:, None]
    emit("real", X, I)
    d = np.sqrt(((np.sqrt(f) - np.sqrt(f).mean(0)) ** 2).sum(1))
    inner = d <= np.quantile(d, 0.9) if n >= 10 else np.ones(n, bool)
    emit("trim", X[inner], [I[j] for j in np.flatnonzero(inner)])
    vm = (p * (1 - p) / T.mean()).sum()
    phi_all = f.var(0, ddof=1).sum() / vm if n > 1 else np.nan
    phi = f[inner].var(0, ddof=1).sum() / vm if inner.sum() > 1 else 1.0
    pp = np.maximum(p, 1e-12); pp /= pp.sum()
    emit("mult", rng.multinomial(m, pp), I)
    mbar = m.mean()
    if phi > 1.0001 and np.isfinite(phi):
        a0 = max((mbar - phi) / (phi - 1), 1.0)
        P = rng.dirichlet(a0 * pp + 1e-9, size=n)
        emit("dm", rng.multinomial(m, P), I)
    else:
        a0 = np.inf; emit("dm", rng.multinomial(m, pp), I)
    gout.append((acc, n, phi_all, phi, a0))

paths = [l.strip() for l in open(a.list) if l.strip()]
for si, path in enumerate(paths):
    with open(path, "rb") as fh:
        mg = fh.read(4); D, N = struct.unpack("<iq", fh.read(12))
        vt = {b"FSB1": np.float32, b"FSB2": np.uint16}[mg]
        X = np.fromfile(fh, vt, count=D * N).reshape(N, D)
        I = fh.read().decode().split("\n")[:N]
    acc = np.array(["_".join(s.split("_", 2)[:2]) for s in I])
    starts = np.flatnonzero(np.r_[True, acc[1:] != acc[:-1]]); ends = np.r_[starts[1:], N]
    for s0, e0 in zip(starts, ends):
        if acc[s0] in keep: genome(acc[s0], X[s0:e0].astype(np.float64), I[s0:e0])
    log(f"shard {si}: {sum(1 for g in gout)} genomes so far, {len(ids['real'])} windows")
    del X

for s in SETS:
    tmp[s].close()
    n = len(ids[s]); rows = os.path.join(a.out, s + ".rows")
    assert os.path.getsize(rows) == n * 512 * 2
    with open(os.path.join(a.out, s + ".fsb"), "wb") as o, open(rows, "rb") as r:
        o.write(b"FSB2"); o.write(struct.pack("<iq", 512, n))
        while True:
            b = r.read(1 << 26)
            if not b: break
            o.write(b)
        o.write("\n".join(ids[s]).encode())
    os.remove(rows)
    log(f"{s}: {n} windows")
pd.DataFrame(gout, columns=["accession", "windows", "phi_all", "phi_trim", "alpha0"]).to_csv(
    os.path.join(a.out, "sim_genomes.tsv"), sep="\t", index=False, float_format="%.5g")
g = pd.DataFrame(gout, columns=["accession", "windows", "phi_all", "phi_trim", "alpha0"])
log("variance inflation over multinomial, median (all windows / trimmed): %.2f / %.2f" % (g.phi_all.median(), g.phi_trim.median()))
