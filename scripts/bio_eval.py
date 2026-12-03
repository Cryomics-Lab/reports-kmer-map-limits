#!/usr/bin/env python3
"""Score the bio_windows.py versions: exact 15-neighbour genus / genome votes for fixed query windows against every
window of the sample, the within-genome variance each feature group explains, and annotation-based corrections.

  knn     per version (real, syn, syn_ig, aa; gene- and leading-strand-oriented 5-mers), sqrt frequencies -> PCA 128
          (fitted on 100k rows of that version), queries split by how many of the 9 benchmark maps missed their genus
  var     within-genome deviations of real windows (sqrt 5-mer space), sampling-noise share, and the share of the rest
          explained by each feature group (alone, and lost when it is left out)
  corr    real windows minus a linear prediction of their deviation from annotation features, coefficients fitted on
          half the genomes: 'oracle' centres features on the window's own genome (needs to know the genome), 'blind'
          on the sample-wide mean (what a window alone allows)

usage: bio_eval.py BIODIR WINDOW_MISS.tsv.gz OUTDIR [--queries 30000]
  OUTDIR/knn.tsv, knn_hist.csv, var.tsv, corr.tsv
"""
import argparse, gzip, os, time, zlib
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("bio"); ap.add_argument("miss"); ap.add_argument("out")
ap.add_argument("--queries", type=int, default=30000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

Wn = pd.read_csv(os.path.join(a.bio, "windows.tsv"), sep="\t")
N = len(Wn)
gen = pd.factorize(Wn.accession)[0]; gns = pd.factorize(Wn.genus)[0]
comp1 = Wn.complete.to_numpy(bool) & Wn.lead_share.notna().to_numpy()
log(f"{N} windows, {gen.max() + 1} genomes, {gns.max() + 1} genera, {comp1.sum()} windows on single-contig complete genomes")

# benchmark miss counts (genus level, 0..9 maps) for these windows
want = set(Wn.id)
miss = {}
with gzip.open(a.miss, "rt") as f:
    hdr = next(f).rstrip("\n").split("\t"); ig = hdr.index("miss_genus")
    for l in f:
        i = l.split("\t", 1)[0]
        if i in want: miss[i] = int(l.rstrip("\n").split("\t")[ig])
mg = Wn.id.map(miss).to_numpy(dtype=float)
log(f"benchmark miss counts found for {np.isfinite(mg).sum()} of {N} windows")
grp = np.select([mg == 0, (mg > 0) & (mg < 9), mg == 9], ["missed by none", "missed by 1-8", "missed by all 9"], "unmatched")

rng = np.random.default_rng(5)
Q = np.sort(rng.choice(N, a.queries, replace=False))
Qc = np.sort(rng.choice(np.flatnonzero(comp1), min(a.queries, comp1.sum()), replace=False))

def sqrtf(X):
    X = X.astype(np.float32); return np.sqrt(X / np.maximum(X.sum(1, keepdims=True), 1))

def pca(Y, k=128):
    s = Y[np.random.default_rng(1).choice(len(Y), min(100000, len(Y)), replace=False)].astype(np.float64)
    mu = s.mean(0); ev, V = np.linalg.eigh(np.cov(s - mu, rowvar=False)); V = V[:, np.argsort(ev)[::-1][:k]]
    return ((Y - mu) @ V).astype(np.float32)

def knn_labels(Y, q, rows=None):
    """15 nearest (self excluded) of Y[q] among Y[rows] (all rows if None) -> neighbour row indices [len(q) x 15]."""
    rows = np.arange(len(Y)) if rows is None else rows
    D = Y[rows]; dn = (D * D).sum(1)
    out = np.empty((len(q), 15), np.int64)
    for lo in range(0, len(q), 4000):
        qq = q[lo:lo + 4000]; X = Y[qq]
        bd = np.full((len(qq), 15), np.inf, np.float32); bi = np.zeros((len(qq), 15), np.int64)
        for c0 in range(0, len(rows), 100000):
            d2 = dn[c0:c0 + 100000][None, :] - 2 * X @ D[c0:c0 + 100000].T
            self_ = rows[c0:c0 + 100000][None, :] == qq[:, None]; d2[self_] = np.inf
            j = np.argpartition(d2, 14, axis=1)[:, :15]
            cd = np.take_along_axis(d2, j, 1); ci = rows[c0 + j]
            Dc = np.concatenate([bd, cd], 1); Ic = np.concatenate([bi, ci], 1)
            o = np.argsort(Dc, 1)[:, :15]; bd = np.take_along_axis(Dc, o, 1); bi = np.take_along_axis(Ic, o, 1)
        out[lo:lo + len(qq)] = bi
    return out

def vote(own, nb):
    cnt = (nb == own[:, None]).sum(1); ok = np.zeros(len(own), bool)
    for r in range(len(own)):
        _, c = np.unique(nb[r], return_counts=True); ok[r] = cnt[r] == c.max()
    return ok, cnt

KNN, HIST = [], []
def score(name, Y, q, rows=None, subset="all genomes"):
    nb = knn_labels(Y, q, rows)
    okg, cg = vote(gns[q], gns[nb]); oke, ce = vote(gen[q], gen[nb])
    for gname in ["all", "missed by none", "missed by 1-8", "missed by all 9"]:
        m = np.ones(len(q), bool) if gname == "all" else grp[q] == gname
        if not m.any(): continue
        KNN.append((name, subset, gname, int(m.sum()), okg[m].mean(), oke[m].mean(), cg[m].mean() / 15, ce[m].mean() / 15))
        for lvl, c in (("genus", cg), ("genome", ce)):
            b = np.bincount(c[m], minlength=16); HIST.extend((name, subset, gname, lvl, k, int(b[k])) for k in range(16))
    log(f"{name} [{subset}]: genus {okg.mean():.4f} genome {oke.mean():.4f}")
    pd.DataFrame(KNN, columns=["version", "subset", "queries", "n", "genus_acc", "genome_acc", "own_genus_nb", "own_genome_nb"]).to_csv(
        os.path.join(a.out, "knn.tsv"), sep="\t", index=False, float_format="%.4f")
    pd.DataFrame(HIST, columns=["version", "subset", "queries", "level", "own", "n"]).to_csv(os.path.join(a.out, "knn_hist.csv"), index=False)

# ---- knn over versions
crow = np.flatnonzero(comp1)
for v in ("real", "syn", "syn_ig", "aa"):
    Y = pca(sqrtf(np.load(os.path.join(a.bio, v + ".npy"))))
    score(v, Y, Q)
    if v == "real":
        score("real", Y, Qc, crow, "single-contig complete")
        S5 = sqrtf(np.load(os.path.join(a.bio, "real.npy"))); score("real (512, no PCA)", S5, Q); del S5
    del Y
for v in ("gene", "lead"):
    X = np.load(os.path.join(a.bio, v + ".npy"))
    if v == "gene":
        Y = pca(sqrtf(X)); score("gene-oriented 1024", Y, Q); score("gene-oriented 1024", Y, Qc, crow, "single-contig complete")
    else:
        Y = np.zeros((N, 128), np.float32); Y[crow] = pca(sqrtf(X[crow])); score("leading-strand 1024", Y, Qc, crow, "single-contig complete")
    del X, Y

# ---- variance decomposition (real, sqrt 5-mers, 512)
X = sqrtf(np.load(os.path.join(a.bio, "real.npy"))).astype(np.float64)
T = np.load(os.path.join(a.bio, "real.npy")).sum(1).astype(np.float64)
def centre(M, g):
    s = np.zeros((g.max() + 1, M.shape[1])); np.add.at(s, g, M); n = np.bincount(g)[:, None]
    return M - (s / n)[g]
Xc = centre(X, gen)
nwin = np.bincount(gen)[gen]
total = (Xc ** 2).sum(1).mean()
p = np.zeros((gen.max() + 1, 512)); np.add.at(p, gen, X ** 2); p /= np.bincount(gen)[:, None]
noise = (((1 - p[gen]) / (4 * T[:, None])).sum(1) * (1 - 1 / nwin)).mean()
log(f"within-genome variance {total:.5f}, expected sampling noise {noise:.5f} ({noise / total:.1%})")

F = Wn.copy()
for c in ("cai", "gc3"):
    F[c] = F[c].fillna(F.groupby("accession")[c].transform("mean")).fillna(F[c].mean())
AAc = [c for c in F.columns if c.startswith("aa_") and len(c) == 4]
COGc = [c for c in F.columns if c.startswith("cog_")]
GROUPS = {"GC": ["gc"], "gene layout": ["coding", "plus_share", "genes"], "codon bias (CAI, GC3)": ["cai", "gc3"],
          "amino acids": AAc, "COG functions": COGc}
def r2(cols, rows=None):
    rows = np.arange(N) if rows is None else rows
    A = centre(F[cols].to_numpy(np.float64)[rows], pd.factorize(gen[rows])[0]); Y = Xc[rows]
    B, *_ = np.linalg.lstsq(A, Y, rcond=None)
    return ((A @ B) ** 2).sum(1).mean()
VAR = [("all windows", "total within-genome", total, 1.0, np.nan), ("all windows", "sampling noise (expected)", noise, noise / total, np.nan)]
allc = sum(GROUPS.values(), [])
full = r2(allc)
VAR.append(("all windows", "all features", full, full / total, full / (total - noise)))
for gname, cols in GROUPS.items():
    alone = r2(cols); drop = full - r2([c for c in allc if c not in cols])
    VAR.append(("all windows", gname + " alone", alone, alone / total, alone / (total - noise)))
    VAR.append(("all windows", gname + " unique", drop, drop / total, drop / (total - noise)))
# replication strand on single-contig complete genomes
rc = crow
tot_c = (Xc[rc] ** 2).sum(1).mean()
base = r2(allc, rc); withrep = r2(allc + ["lead_share", "replichore"], rc); rep = r2(["lead_share", "replichore"], rc)
VAR += [("single-contig complete", "total within-genome", tot_c, 1.0, np.nan),
        ("single-contig complete", "all features", base, base / tot_c, np.nan),
        ("single-contig complete", "replication (leading share, replichore) alone", rep, rep / tot_c, np.nan),
        ("single-contig complete", "replication unique", withrep - base, (withrep - base) / tot_c, np.nan)]
pd.DataFrame(VAR, columns=["subset", "component", "variance", "share_of_total", "share_of_excess"]).to_csv(
    os.path.join(a.out, "var.tsv"), sep="\t", index=False, float_format="%.5g")
log("variance decomposition written")

# ---- annotation-based corrections
train = np.array([zlib.crc32(s.encode()) % 2 == 0 for s in Wn.accession])
CORR = []
for name, cols in (("layout + codon + amino acids", GROUPS["gene layout"] + GROUPS["codon bias (CAI, GC3)"] + AAc),
                   ("+ COG functions", GROUPS["gene layout"] + GROUPS["codon bias (CAI, GC3)"] + AAc + COGc),
                   ("+ COG functions + GC", allc)):
    Fm = F[cols].to_numpy(np.float64)
    A_or = centre(Fm, gen)
    B, *_ = np.linalg.lstsq(A_or[train], Xc[train], rcond=None)
    for mode, A in (("oracle", A_or), ("blind", Fm - Fm[train].mean(0))):
        Y = pca((X - A @ B).astype(np.float32))
        qt = Q[~train[Q]]
        nb = knn_labels(Y, qt)
        okg, _ = vote(gns[qt], gns[nb]); oke, _ = vote(gen[qt], gen[nb])
        for gname in ["all", "missed by none", "missed by 1-8", "missed by all 9"]:
            m = np.ones(len(qt), bool) if gname == "all" else grp[qt] == gname
            CORR.append((name, mode, gname, int(m.sum()), okg[m].mean(), oke[m].mean()))
        log(f"correction {name} [{mode}]: genus {okg.mean():.4f} genome {oke.mean():.4f}")
# the uncorrected baseline on the same held-out queries
Y = pca(X.astype(np.float32)); qt = Q[~train[Q]]; nb = knn_labels(Y, qt)
okg, _ = vote(gns[qt], gns[nb]); oke, _ = vote(gen[qt], gen[nb])
for gname in ["all", "missed by none", "missed by 1-8", "missed by all 9"]:
    m = np.ones(len(qt), bool) if gname == "all" else grp[qt] == gname
    CORR.append(("none", "-", gname, int(m.sum()), okg[m].mean(), oke[m].mean()))
pd.DataFrame(CORR, columns=["features", "mode", "queries", "n", "genus_acc", "genome_acc"]).to_csv(
    os.path.join(a.out, "corr.tsv"), sep="\t", index=False, float_format="%.4f")
log("done")
