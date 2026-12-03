#!/usr/bin/env python3
"""Neighbourhood votes for every fragment of one GTDB map: its k nearest neighbours on the map (self excluded), how
many of them come from its own genome and its own genus, and the majority genome and genus among them (a tie that
includes its own counts as its own).

Maps are fastsne output: "id x y" (2D), "id x y z" (3D) or "id lon lat" (sphere, compared as unit vectors). The genome
of a fragment is the first two '_' fields of its id (accession_contig_offset).

usage: bench_knn.py MAP.tsv GENOMES.tsv OUT.npz [--k 15]
  writes gen (genome index per fragment, in GENOMES.tsv order), own_g/own_ge (neighbours from the own genome/genus,
  uint8) and pred_g/pred_ge (majority genome index / genus index; genus names in genera)
"""
import argparse, time
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("map"); ap.add_argument("genomes"); ap.add_argument("out"); ap.add_argument("--k", type=int, default=15)
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)

G = pd.read_csv(a.genomes, sep="\t", usecols=["accession", "genus"], dtype=str, keep_default_na=False)
genera, gg = np.unique(G.genus.to_numpy(), return_inverse=True)   # genome -> genus index
gix = pd.Series(np.arange(len(G), dtype=np.int32), index=G.accession)

M = pd.read_csv(a.map, sep="\t", engine="c")
ids = M.iloc[:, 0]
acc = ids.str.slice(0, 15)
if not (ids.str.slice(15, 16) == "_").all():                      # accessions are GCA_/GCF_ + 9 digits + .v
    acc = ids.str.split("_", n=2).str[:2].str.join("_")
gen = gix.reindex(acc.to_numpy())
if gen.isna().any(): raise SystemExit(f"{int(gen.isna().sum())} fragments of genomes missing from {a.genomes}")
gen = gen.to_numpy(np.int32)
cols = list(M.columns[1:])
if cols == ["lon", "lat"]:
    lo, la = np.radians(M.lon.to_numpy()), np.radians(M.lat.to_numpy())
    X = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
else:
    X = M[cols].to_numpy(np.float64)
N = len(X)
del M, ids, acc
log(f"{a.map}: {N} fragments, {len(cols)} columns ({' '.join(cols)}), {len(G)} genomes, {len(genera)} genera")

tree = cKDTree(X, leafsize=32, balanced_tree=False, compact_nodes=False)
log("tree built")
k = a.k
own_g, own_ge = np.empty(N, np.uint8), np.empty(N, np.uint8)
pred_g, pred_ge = np.empty(N, np.int32), np.empty(N, np.int32)

def vote(lab, own):
    """per row: neighbours sharing own label, and the majority label (own wins ties)"""
    s = np.sort(lab, axis=1)
    c = np.stack([(s == s[:, j:j + 1]).sum(1) for j in range(lab.shape[1])], 1)
    best = c.max(1)
    pred = s[np.arange(len(s)), c.argmax(1)]
    n_own = (lab == own[:, None]).sum(1)
    pred[n_own == best] = own[n_own == best]
    return n_own.astype(np.uint8), pred

B = 2_000_000
for s in range(0, N, B):
    e = min(N, s + B)
    _, idx = tree.query(X[s:e], k=k + 1, workers=-1)
    m = idx == np.arange(s, e)[:, None]
    m[~m.any(1), -1] = True                                       # self not among them (ties at distance 0): drop the last
    nb = idx[~m].reshape(-1, k)
    own_g[s:e], pred_g[s:e] = vote(gen[nb], gen[s:e])
    own_ge[s:e], pred_ge[s:e] = vote(gg[gen[nb]], gg[gen[s:e]])
    if (s // B) % 5 == 0: log(f"{e} / {N}")

np.savez(a.out, gen=gen, own_g=own_g, own_ge=own_ge, pred_g=pred_g, pred_ge=pred_ge, genera=genera.astype(str), k=k)
log(f"genome: {(pred_g == gen).mean():.4f} majority own, {own_g.mean() / k:.4f} of neighbours own; "
    f"genus: {(pred_ge == gg[gen]).mean():.4f} majority own, {own_ge.mean() / k:.4f} of neighbours own -> {a.out}")
