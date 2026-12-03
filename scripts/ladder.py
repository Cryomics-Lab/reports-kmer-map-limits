#!/usr/bin/env python3
"""Where genus and genome signal is lost along the pipeline: exact 15-nearest-neighbour votes for a random sample of
query windows against every window, in each feature space the pipeline passes through, and in alternatives to it.

Feature spaces (Euclidean distance):
  f5    5-mer frequencies (512 canonical)          s5    sqrt of 5-mer frequencies (fastsne --transform sqrt)
  c5    clr of 5-mer counts (fastsne --transform clr)
  p128, p64, p32   s5 projected on its top principal components (as fastsne --pca, fitted on a row sample)
  s4    sqrt of 4-mer frequencies              s3    sqrt of 3-mer frequencies   (both summed from the 5-mers)
The neighbour rule matches bench_knn.py: 15 nearest, self excluded, majority genome / genus with ties to its own.

  pca    LIST OUT GENOMES --queries Q  query rows and the PCA basis (from every stride-th row, ~1M rows)
  shard  I LIST OUT GENOMES          top 16 per query and space within shard I (genome index of each neighbour)
  merge  OUT GENOMES [--miss WINDOW_MISS.npy] [--votes 'votes/*.npz']
                                     ladder.tsv (accuracy per space, and per map from the votes for the same query
                                     rows), ladder_hist.csv (queries per own-genus neighbour count 0..15), split by
                                     how many maps missed the query's genus when --miss is given

usage: ladder.py pca LIST OUT GENOMES [--queries 10000]
       ladder.py shard I LIST OUT GENOMES
       ladder.py merge OUT GENOMES [--miss M.npy] [--votes GLOB]
"""
import argparse, glob, os, struct, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("cmd"); ap.add_argument("args", nargs="*")
ap.add_argument("--queries", type=int, default=10000); ap.add_argument("--miss"); ap.add_argument("--votes")
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

K = 5
w = np.arange(4 ** K)
rc = sum((3 - ((w >> (2 * j)) & 3)) * 4 ** (K - 1 - j) for j in range(K))
canon = np.unique(np.minimum(w, rc))
col = np.zeros(4 ** K, np.int64); col[canon] = np.arange(len(canon)); col[rc[canon]] = np.arange(len(canon))
SPACES = ["f5", "s5", "c5", "p128", "p64", "p32", "s4", "s3"]
NB = 16

def shards(lst):
    paths = [l.strip() for l in open(lst) if l.strip()]
    hd = []
    for p in paths:
        with open(p, "rb") as f:
            mg = f.read(4); d, n = struct.unpack("<iq", f.read(12)); hd.append((p, mg, d, n))
    return hd

def read_rows(p, mg, d, n, lo=0, hi=None):
    vt = {b"FSB1": np.float32, b"FSB2": np.uint16}[mg]; vb = np.dtype(vt).itemsize; hi = n if hi is None else hi
    with open(p, "rb") as f:
        f.seek(16 + vb * d * lo); return np.fromfile(f, vt, count=d * (hi - lo)).reshape(-1, d).astype(np.float32)

def read_ids(p, mg, d, n):
    vb = 4 if mg == b"FSB1" else 2
    with open(p, "rb") as f: f.seek(16 + vb * d * n); return f.read().decode().split("\n")[:n]

def clr(x):
    mn = np.where(x > 0, x, np.inf).min(1, keepdims=True); eps = np.where(np.isfinite(mn), 0.5 * mn, 1.0)
    l = np.log(np.maximum(x, 0) + eps); return l - l.mean(1, keepdims=True)

def sqrtf(x): return np.sqrt(np.maximum(x, 0) / np.maximum(x.sum(1, keepdims=True), 1e-9))

def features(X, basis):
    """X: canonical 5-mer counts [n x 512] -> dict of feature matrices."""
    F = X[:, col]; n = len(X)
    s5 = sqrtf(X); mu, V = basis["mu"], basis["V"]
    P = (s5 - mu) @ V
    return {"f5": X / np.maximum(X.sum(1, keepdims=True), 1e-9), "s5": s5, "c5": clr(X).astype(np.float32),
            "p128": P[:, :128], "p64": P[:, :64], "p32": P[:, :32],
            "s4": sqrtf(F.reshape(n, 256, 4).sum(2)), "s3": sqrtf(F.reshape(n, 64, 16).sum(2))}

def genome_index(ids, gix):
    return gix.reindex(pd.Index(["_".join(s.split("_", 2)[:2]) for s in ids])).fillna(-1).to_numpy(np.int64)

def load_genomes(path):
    G = pd.read_csv(path, sep="\t", usecols=["accession", "genus"], dtype=str, keep_default_na=False)
    genera, gg = np.unique(G.genus.to_numpy(), return_inverse=True)
    return pd.Series(np.arange(len(G)), index=G.accession), gg

if a.cmd == "pca":
    lst, out, gpath = a.args; os.makedirs(out, exist_ok=True)
    gix, _ = load_genomes(gpath)
    hd = shards(lst); offs = np.cumsum([0] + [h[3] for h in hd]); N = offs[-1]
    rng = np.random.default_rng(7)
    q = np.sort(rng.choice(N, a.queries, replace=False))
    stride = max(1, N // 1_000_000)
    S, Q, QG = [], [], []
    for i, (p, mg, d, n) in enumerate(hd):
        X = read_rows(p, mg, d, n)
        first = (-offs[i]) % stride
        S.append(sqrtf(X[first::stride]))
        qi = q[(q >= offs[i]) & (q < offs[i + 1])] - offs[i]; Q.append(X[qi])
        QG.append(genome_index(np.array(read_ids(p, mg, d, n))[qi], gix))
        log(f"shard {i}: {len(S[-1])} sample rows, {len(qi)} queries")
    S = np.concatenate(S).astype(np.float64); mu = S.mean(0)
    ev, V = np.linalg.eigh(np.cov(S - mu, rowvar=False)); o = np.argsort(ev)[::-1]
    np.savez(os.path.join(out, "basis.npz"), mu=mu.astype(np.float32), V=V[:, o[:128]].astype(np.float32), ev=ev[o],
             q=q, qX=np.concatenate(Q), qg=np.concatenate(QG))
    log(f"{N} rows, {len(q)} queries; variance in top 32/64/128 PCs: " + " ".join(f"{ev[o[:k]].sum() / ev.sum():.3f}" for k in (32, 64, 128)))

elif a.cmd == "shard":
    i, lst, out, gpath = int(a.args[0]), *a.args[1:]
    hd = shards(lst); offs = np.cumsum([0] + [h[3] for h in hd])
    B = np.load(os.path.join(out, "basis.npz")); basis = {"mu": B["mu"], "V": B["V"]}
    q = B["q"]; QF = features(B["qX"], basis)
    gix, _ = load_genomes(gpath)
    p, mg, d, n = hd[i]
    gidx = genome_index(read_ids(p, mg, d, n), gix)
    Dbest = {s: np.full((len(q), NB), np.inf, np.float32) for s in SPACES}
    Gbest = {s: np.full((len(q), NB), -1, np.int64) for s in SPACES}
    qn = {s: (QF[s].astype(np.float32) ** 2).sum(1) for s in SPACES}
    CH = 50000
    for lo in range(0, n, CH):
        hi = min(n, lo + CH)
        XF = features(read_rows(p, mg, d, n, lo, hi), basis)
        rows = np.arange(lo, hi) + offs[i]
        selfm = np.isin(q, rows)
        for s in SPACES:
            x = XF[s].astype(np.float32); qq = QF[s].astype(np.float32)
            D2 = qn[s][:, None] + (x * x).sum(1)[None, :] - 2 * qq @ x.T
            if selfm.any():
                qi = np.flatnonzero(selfm); D2[qi, q[qi] - offs[i] - lo] = np.inf
            k = min(NB, hi - lo)
            j = np.argpartition(D2, k - 1, axis=1)[:, :k]
            cd = np.take_along_axis(D2, j, 1); cg = gidx[lo + j]
            Dc = np.concatenate([Dbest[s], cd], 1); Gc = np.concatenate([Gbest[s], cg], 1)
            o = np.argsort(Dc, 1)[:, :NB]
            Dbest[s] = np.take_along_axis(Dc, o, 1); Gbest[s] = np.take_along_axis(Gc, o, 1)
        if lo // CH % 10 == 0: log(f"shard {i}: {hi}/{n}")
    np.savez(os.path.join(out, f"nb_{i:03d}.npz"), **{"D_" + s: Dbest[s] for s in SPACES}, **{"G_" + s: Gbest[s] for s in SPACES})
    log(f"shard {i} done")

elif a.cmd == "merge":
    out, gpath = a.args
    B = np.load(os.path.join(out, "basis.npz")); q = B["q"]
    gix, gg = load_genomes(gpath)
    fs = sorted(glob.glob(os.path.join(out, "nb_*.npz")))
    Z = [np.load(f) for f in fs]
    log(f"{len(fs)} shard results")
    qg = B["qg"]; assert (qg >= 0).all()
    miss = np.load(a.miss, mmap_mode="r")[q, 1].astype(int) if a.miss else np.zeros(len(q), int)
    groups = [("all", np.ones(len(q), bool))] + ([("missed by none", miss == 0), ("missed by 1-8", (miss > 0) & (miss < 9)), ("missed by all 9", miss == 9)] if a.miss else [])
    rows, hist = [], []

    def vote(own, nbg):
        """own: [Q], nbg: [Q x 15] labels -> majority (tie to own) == own, own count."""
        ok = np.zeros(len(own), bool); cnt = (nbg == own[:, None]).sum(1)
        for r in range(len(own)):
            u, c = np.unique(nbg[r], return_counts=True); ok[r] = cnt[r] == c.max()
        return ok, cnt

    def score(name, nb_genome=None, own_g=None, own_ge=None, pred_g_ok=None, pred_ge_ok=None):
        if nb_genome is not None:
            pred_g_ok, own_g = vote(qg, nb_genome)
            pred_ge_ok, own_ge = vote(gg[qg], np.where(nb_genome >= 0, gg[np.maximum(nb_genome, 0)], -1))
        for gname, m in groups:
            rows.append((name, gname, int(m.sum()), pred_g_ok[m].mean(), pred_ge_ok[m].mean(), own_g[m].mean() / 15, own_ge[m].mean() / 15))
            b = np.bincount(own_ge[m], minlength=16)
            hist.extend((name, gname, "genus", k, int(b[k])) for k in range(16))
            b = np.bincount(own_g[m], minlength=16)
            hist.extend((name, gname, "genome", k, int(b[k])) for k in range(16))

    for s in SPACES:
        Dc = np.concatenate([z["D_" + s] for z in Z], 1); Gc = np.concatenate([z["G_" + s] for z in Z], 1)
        o = np.argsort(Dc, 1)[:, :15]
        score(s, nb_genome=np.take_along_axis(Gc, o, 1))
        log(f"{s} done")
    if a.votes:
        for f in sorted(glob.glob(a.votes)):
            v = np.load(f, allow_pickle=False)
            gen = v["gen"][q]; genera = v["genera"]
            pg = v["pred_g"][q] == gen
            G = pd.read_csv(gpath, sep="\t", usecols=["accession", "genus"], dtype=str, keep_default_na=False)
            own_genus = G.genus.to_numpy()[gen]
            pge = genera[v["pred_ge"][q]] == own_genus
            score("map " + os.path.basename(f)[:-4], own_g=v["own_g"][q].astype(int), own_ge=v["own_ge"][q].astype(int), pred_g_ok=pg, pred_ge_ok=pge)
    pd.DataFrame(rows, columns=["space", "queries", "n", "genome_acc", "genus_acc", "own_genome_nb", "own_genus_nb"]).to_csv(
        os.path.join(out, "ladder.tsv"), sep="\t", index=False, float_format="%.4f")
    pd.DataFrame(hist, columns=["space", "queries", "level", "own", "n"]).to_csv(os.path.join(out, "ladder_hist.csv"), index=False)
    print(pd.read_csv(os.path.join(out, "ladder.tsv"), sep="\t").to_string())
