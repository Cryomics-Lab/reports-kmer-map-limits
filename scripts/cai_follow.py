import numpy as np, pandas as pd, sys, os
B = sys.argv[1]; OUT = sys.argv[2]
W = pd.read_csv(os.path.join(B, "windows.tsv"), sep="\t")
gen = pd.factorize(W.accession)[0]
R = np.load(os.path.join(B, "real.npy")).astype(np.float64)
X = np.sqrt(R / R.sum(1, keepdims=True))
def centre(M, g):
    s = np.zeros((g.max() + 1, M.shape[1])); np.add.at(s, g, M); return M - (s / np.bincount(g)[:, None])[g]
Xc = centre(X, gen); del X, R
total = (Xc ** 2).sum(1).mean()
F = W.copy()
for c in ("cai", "gc3"):
    F[c] = F[c].fillna(F.groupby("accession")[c].transform("mean")).fillna(F[c].mean())
def r2(cols):
    A = centre(F[cols].to_numpy(np.float64), gen); Bc, *_ = np.linalg.lstsq(A, Xc, rcond=None)
    return ((A @ Bc) ** 2).sum(1).mean() / total
AA = [c for c in F.columns if c.startswith("aa_") and len(c) == 4]
rows = [("CAI alone", r2(["cai"])), ("GC3 alone", r2(["gc3"])), ("GC alone", r2(["gc"])),
        ("GC + GC3", r2(["gc", "gc3"])), ("GC + GC3 + CAI", r2(["gc", "gc3", "cai"])),
        ("GC + amino acids", r2(["gc"] + AA)), ("GC + amino acids + CAI", r2(["gc", "cai"] + AA))]
for n, v in rows: print(f"{n:28s} {v:.4f} of within-genome variance")
# distance from genome mean vs within-genome CAI and GC z-scores (distributions by bin)
d = np.sqrt((Xc ** 2).sum(1))
out = []
for c in ("cai", "gc"):
    v = F[c].to_numpy(float); z = centre(v[:, None], gen)[:, 0]
    sd = pd.Series(z).groupby(gen).transform("std").to_numpy(); z = z / sd
    b = np.clip(np.round(z * 2) / 2, -4, 4)
    for bb in np.unique(b[np.isfinite(b)]):
        m = b == bb
        out.append((c, bb, m.sum(), np.median(d[m]), np.quantile(d[m], .9)))
D = pd.DataFrame(out, columns=["feature", "z_bin", "n", "dist_median", "dist_q90"])
D.to_csv(OUT, sep="\t", index=False, float_format="%.4g"); print(D.to_string())
