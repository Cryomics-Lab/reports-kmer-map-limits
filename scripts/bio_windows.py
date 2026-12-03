#!/usr/bin/env python3
"""What within-genome 5-mer variation is made of: per 10 kb window of a genome sample, annotation features and the
5-mer counts of the window's real sequence and of counterfactual versions of it, from the genome FASTA and its GlobDB
CDS calls (contig k of GlobDB = contig k of the FASTA, checked as in cog_windows.py).

Versions (canonical 5-mers, 512, in fastsne's order):
  real    the sequence
  syn     every codon of every complete CDS replaced by a synonymous codon drawn from the genome's own codon usage:
          removes local codon bias (expression level, foreign codon usage), keeps the proteins
  syn_ig  syn, and intergenic bases redrawn from an order-4 Markov chain fitted to the genome's intergenic sequence
  aa      syn_ig, and each codon's amino acid also redrawn from the genome's amino-acid composition: removes the
          proteins themselves, keeping gene layout, strand and the genome's codon and intergenic statistics
Oriented, non-canonical 5-mers (1024) of the real sequence:
  gene    the window read on the strand holding most of its coding bases
  lead    the window read on its leading strand (single-contig complete genomes; ori and ter from cumulative GC skew)

Features per window: gc, coding share, share of coding bases on + / on the leading strand, gene count, mean CAI
(weights from the genome's ribosomal-protein genes), GC3, amino-acid composition (20), COG category counts (26),
replichore position (0 at ori, 1 at ter), and for each version the window GC.

usage: bio_windows.py SAMPLE.tsv GENOMES.tar GFF_DIR cog-20.def.tab fun-20.tab OUTDIR [--workers 5]
  OUTDIR/{real,syn,syn_ig,aa}.npy uint16 [windows x 512], OUTDIR/{gene,lead}.npy uint16 [windows x 1024]
  OUTDIR/windows.tsv (id, accession, genus, complete, features), OUTDIR/genomes_bio.tsv
"""
import argparse, gzip, io, os, tarfile, time
from multiprocessing import Pool
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for x in ("sample", "tar", "gff", "cogdef", "fun", "out"): ap.add_argument(x)
ap.add_argument("--workers", type=int, default=5)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
W = 10000

# 5-mer indexing: A C G T = 0 1 2 3, first base most significant; canonical columns as in ladder.py
K = 5
w = np.arange(4 ** K)
RC = sum((3 - ((w >> (2 * j)) & 3)) * 4 ** (K - 1 - j) for j in range(K))
canon = np.unique(np.minimum(w, RC))
COL = np.zeros(4 ** K, np.int64); COL[canon] = np.arange(len(canon)); COL[RC[canon]] = np.arange(len(canon))
LUT = np.full(256, 4, np.uint8)
for i, c in enumerate(b"ACGT"): LUT[c] = i; LUT[c + 32] = i

# genetic code 11 over codon index 16 b1 + 4 b2 + b3
BASES = "ACGT"
AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"   # TCAG order
TCAG = {"T": 0, "C": 1, "A": 2, "G": 3}
CODON_AA = np.empty(64, "<U1")
for c in range(64):
    b = [BASES[(c >> 4) & 3], BASES[(c >> 2) & 3], BASES[c & 3]]
    CODON_AA[c] = AAS[16 * TCAG[b[0]] + 4 * TCAG[b[1]] + TCAG[b[2]]]
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = np.array([AA20.index(x) if x in AA20 else -1 for x in CODON_AA])   # -1 = stop
SENSE = AA_IDX >= 0
GC3 = np.array([((c & 3) in (1, 2)) for c in range(64)])

CATS = [l.split("\t")[0] for l in open(a.fun, encoding="latin1") if l.strip()]
CI = {c: i for i, c in enumerate(CATS)}
COGCAT, RIBO = {}, set()
for l in open(a.cogdef, encoding="latin1"):
    f = l.rstrip("\n").split("\t")
    COGCAT[f[0]] = [CI[c] for c in f[1] if c in CI]
    if len(f) > 2 and f[2].lower().startswith("ribosomal protein"): RIBO.add(f[0])

def kidx(s):
    """uint8 codes (0..3, 4 = other) -> 5-mer index per start position, -1 where any base is not ACGT."""
    n = len(s) - K + 1
    if n <= 0: return np.zeros(0, np.int64)
    idx = np.zeros(n, np.int64); bad = np.zeros(n, bool)
    for j in range(K):
        x = s[j:j + n]; idx = idx * 4 + np.minimum(x, 3); bad |= x > 3
    idx[bad] = -1
    return idx

def counts1024(s):
    i = kidx(s); return np.bincount(i[i >= 0], minlength=1024)

def revcomp(s):
    r = s[::-1].copy(); m = r < 4; r[m] = 3 - r[m]; return r

def markov_sampler(seqs, rng, order=4):
    """order-k Markov chain from intergenic pieces; returns f(n, start_context) -> codes."""
    T = np.ones((4 ** order, 4))
    for s in seqs:
        i = kidx(s)            # 5-mer = context(4) + next base
        i = i[i >= 0]
        np.add.at(T, (i >> 2, i & 3), 1)
    P = np.cumsum(T / T.sum(1, keepdims=True), 1)
    def sample(n, ctx):
        out = np.empty(n, np.uint8); u = rng.random(n); c = ctx
        for j in range(n):
            b = int(np.searchsorted(P[c], u[j])); b = min(b, 3); out[j] = b; c = ((c << 2) | b) & (4 ** order - 1)
        return out
    return sample

def work(job):
    acc, fna_bytes, genus, complete = job
    rng = np.random.default_rng(int(acc.split("_")[1].split(".")[0]) % (2 ** 32))
    recs = gzip.decompress(fna_bytes).split(b">")[1:]
    names, seqs = [], []
    for r in recs:
        h, _, body = r.partition(b"\n")
        names.append(h.split()[0].decode()); seqs.append(LUT[np.frombuffer(body.replace(b"\n", b"").replace(b"\r", b""), np.uint8)])
    gff = os.path.join(a.gff, acc.split(".")[0] + "_cog.gff.gz")
    genes = []      # contig, start0, end0, strand, cog
    with gzip.open(gff, "rt") as f:
        for l in f:
            if l[0] == "#": continue
            c = l.split("\t", 9)
            if len(c) < 9 or c[2] != "CDS": continue
            k = int(c[0].rsplit("_", 1)[1]) - 1
            s0, e0 = int(c[3]) - 1, int(c[4])
            if k >= len(seqs) or e0 > len(seqs[k]): return acc, None, "contig mismatch"
            cog = None
            for kv in c[8].rstrip("\n").split(";"):
                if kv.startswith("Name="): cog = kv[5:]; break
            genes.append((k, s0, e0, 1 if c[6] == "+" else -1, cog))

    # codons of complete CDS (length divisible by 3, inside the contig)
    coding = [np.zeros(len(s), np.int8) for s in seqs]       # +1 / -1 strand of coding bases, 0 intergenic
    gene_codons = []
    cu = np.ones(64); ribo_cu = np.ones(64); aa_n = np.ones(20)
    for gi, (k, s0, e0, st, cog) in enumerate(genes):
        coding[k][s0:e0] = st
        if (e0 - s0) % 3: gene_codons.append(None); continue
        g = seqs[k][s0:e0]
        if st < 0: g = revcomp(g)
        if (g > 3).any(): gene_codons.append(None); continue
        cod = g[0::3].astype(np.int64) * 16 + g[1::3] * 4 + g[2::3]
        gene_codons.append(cod)
        inner = cod[1:-1]                                   # skip start and stop
        np.add.at(cu, inner, 1)
        if cog in RIBO: np.add.at(ribo_cu, inner, 1)
        aa = AA_IDX[inner]; np.add.at(aa_n, aa[aa >= 0], 1)
    # synonymous codon distributions, CAI weights from ribosomal proteins
    syn_p = np.zeros((64, 64))
    cai_w = np.ones(64)
    for x in AA20:
        cs = np.flatnonzero(CODON_AA == x)
        syn_p[np.ix_(cs, cs)] = cu[cs] / cu[cs].sum()
        cai_w[cs] = ribo_cu[cs] / ribo_cu[cs].max()
    syn_c = np.cumsum(syn_p, 1)
    aa_p = aa_n / aa_n.sum()
    aa_codon_p = np.zeros(64)                               # codon drawn as AA (genome AA freq) then codon (usage)
    for i, x in enumerate(AA20):
        cs = np.flatnonzero(CODON_AA == x); aa_codon_p[cs] = aa_p[i] * cu[cs] / cu[cs].sum()
    aa_codon_c = np.cumsum(aa_codon_p / aa_codon_p.sum())
    logw = np.log(cai_w)

    # counterfactual sequences
    syn = [s.copy() for s in seqs]; aas = [s.copy() for s in seqs]
    for (k, s0, e0, st, cog), cod in zip(genes, gene_codons):
        if cod is None or len(cod) < 3: continue
        inner = cod[1:-1]; sense = SENSE[inner]
        new = inner.copy()
        u = rng.random(len(inner))
        new[sense] = np.minimum((u[sense, None] > syn_c[inner[sense]]).sum(1), 63)
        bad = CODON_AA[new] != CODON_AA[inner]; new[bad] = inner[bad]      # rounding at the top of the cumulative
        new2 = inner.copy()
        new2[sense] = np.minimum(np.searchsorted(aa_codon_c, rng.random(sense.sum())), 63)
        for tgt, nc in ((syn, new), (aas, new2)):
            full = np.r_[cod[0], nc, cod[-1]]
            b = np.empty(3 * len(full), np.uint8); b[0::3] = full >> 4; b[1::3] = (full >> 2) & 3; b[2::3] = full & 3
            if st < 0: b = revcomp(b)
            tgt[k][s0:e0] = b
    ig_pieces = []
    for s, cm in zip(seqs, coding):
        edges = np.flatnonzero(np.diff(np.r_[0, (cm == 0).astype(np.int8), 0]) != 0).reshape(-1, 2)
        ig_pieces += [s[lo:hi] for lo, hi in edges if hi - lo >= 10]
    sampler = markov_sampler(ig_pieces, rng)
    syn_ig = [s.copy() for s in syn]
    for s_ig, s_aa, cm in zip(syn_ig, aas, coding):
        edges = np.flatnonzero(np.diff(np.r_[0, (cm == 0).astype(np.int8), 0]) != 0).reshape(-1, 2)
        for lo, hi in edges:
            ctx = 0
            new = sampler(hi - lo, ctx)
            s_ig[lo:hi] = new; s_aa[lo:hi] = new

    # ori / ter on a single-contig complete genome: minimum and maximum of cumulative GC skew
    ori = ter = None
    if complete and len(seqs) == 1:
        s = seqs[0]; L = len(s)
        g = (s == 2).astype(np.int32) - (s == 1).astype(np.int32)
        cs = np.cumsum(g); ori, ter = int(np.argmin(cs)), int(np.argmax(cs))

    # per-gene CAI and window features
    gene_cai = np.full(len(genes), np.nan)
    for gi, cod in enumerate(gene_codons):
        if cod is None or len(cod) < 3: continue
        inner = cod[1:-1]; m = SENSE[inner] & (CODON_AA[inner] != "M") & (CODON_AA[inner] != "W")
        if m.sum() >= 10: gene_cai[gi] = np.exp(logw[inner[m]].mean())
    by_ctg = {}
    for gi, (k, s0, e0, st, cog) in enumerate(genes): by_ctg.setdefault(k, []).append(gi)

    rows, M = [], {v: [] for v in ("real", "syn", "syn_ig", "aa", "gene", "lead")}
    for k, s in enumerate(seqs):
        L = len(s)
        for off in range(0, L - W + 1, W):
            sl = slice(off, off + W)
            cm = coding[k][sl]
            c_real = counts1024(s[sl])
            for v, src in (("syn", syn), ("syn_ig", syn_ig), ("aa", aas)):
                M[v].append(np.bincount(COL, weights=counts1024(src[k][sl]), minlength=512))
            M["real"].append(np.bincount(COL, weights=c_real, minlength=512))
            plus, minus = (cm > 0).sum(), (cm < 0).sum()
            M["gene"].append(c_real if plus >= minus else counts1024(revcomp(s[sl])))
            lead_frac = np.nan; rep = np.nan
            if ori is not None:
                mid = off + W // 2
                # clockwise from ori to ter: + strand leads
                cw = (mid - ori) % L < (ter - ori) % L
                M["lead"].append(c_real if cw else counts1024(revcomp(s[sl])))
                lead_frac = (plus if cw else minus) / max(plus + minus, 1)
                arc = (ter - ori) % L if cw else (ori - ter) % L
                rep = ((mid - ori) % L if cw else (ori - mid) % L) / max(arc, 1)
            else:
                M["lead"].append(np.zeros(1024))
            gis = [gi for gi in by_ctg.get(k, []) if off <= (genes[gi][1] + genes[gi][2]) // 2 < off + W]
            cod_all = [gene_codons[gi][1:-1] for gi in gis if gene_codons[gi] is not None and len(gene_codons[gi]) >= 3]
            cod_all = np.concatenate(cod_all) if cod_all else np.zeros(0, np.int64)
            aa = AA_IDX[cod_all]; aa = aa[aa >= 0]
            aac = np.bincount(aa, minlength=20) / max(len(aa), 1)
            cats = np.zeros(len(CATS))
            for gi in gis:
                for ci in COGCAT.get(genes[gi][4] or "", []): cats[ci] += 1
            cai = np.nanmean(gene_cai[gis]) if gis and np.isfinite(gene_cai[gis]).any() else np.nan
            sw = s[sl]; acgt = (sw < 4).sum()
            gcs = {v: float(((src[k][sl] == 1) | (src[k][sl] == 2)).sum() / max(acgt, 1)) for v, src in (("real", seqs), ("syn", syn), ("syn_ig", syn_ig), ("aa", aas))}
            sense = cod_all[SENSE[cod_all]]
            rows.append([f"{acc}_{names[k]}_{off}", acc, genus, int(complete), gcs["real"], (cm != 0).mean(),
                         plus / max(plus + minus, 1), lead_frac, len(gis), cai, GC3[sense].mean() if len(sense) else np.nan, rep,
                         gcs["syn"], gcs["syn_ig"], gcs["aa"]] + list(aac) + list(cats))
    if not rows: return acc, None, "no windows"
    out = {v: np.array(M[v], np.float64).astype(np.uint16) for v in M}
    return acc, (rows, out, ori, ter, len(seqs), len(genes)), "ok"

COLS = ["id", "accession", "genus", "complete", "gc", "coding", "plus_share", "lead_share", "genes", "cai", "gc3", "replichore",
        "gc_syn", "gc_syn_ig", "gc_aa"] + ["aa_" + x for x in AA20] + ["cog_" + c for c in CATS]

S = pd.read_csv(a.sample, sep="\t", dtype={"accession": str})
info = {r.accession: (r.genus, bool(r.complete)) for r in S.itertuples()}

def jobs():
    with tarfile.open(a.tar, "r|") as t:
        for m in t:
            if not m.isfile(): continue
            acc = os.path.basename(m.name).replace("_genomic.fna.gz", "")
            if acc in info: yield (acc, t.extractfile(m).read()) + info[acc]

allrows, mats, grep = [], {v: [] for v in ("real", "syn", "syn_ig", "aa", "gene", "lead")}, []
with Pool(a.workers) as pool:
    for n, (acc, res, st) in enumerate(pool.imap(work, jobs(), chunksize=2)):
        if res is None: grep.append((acc, st, None, None, None, None)); continue
        rows, out, ori, ter, nctg, ngenes = res
        allrows += rows
        for v in mats: mats[v].append(out[v])
        grep.append((acc, st, ori, ter, nctg, ngenes))
        if n % 100 == 0: log(f"{n} genomes, {len(allrows)} windows")
for v in mats: np.save(os.path.join(a.out, v + ".npy"), np.concatenate(mats[v]))
pd.DataFrame(allrows, columns=COLS).to_csv(os.path.join(a.out, "windows.tsv"), sep="\t", index=False, float_format="%.5g")
pd.DataFrame(grep, columns=["accession", "status", "ori", "ter", "contigs", "genes"]).to_csv(os.path.join(a.out, "genomes_bio.tsv"), sep="\t", index=False)
log(f"done: {len(allrows)} windows, statuses {pd.Series([g[1] for g in grep]).value_counts().to_dict()}")
