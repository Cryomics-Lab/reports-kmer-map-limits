#!/usr/bin/env python3
"""Derived numbers for cryomics.org/reports/kmer-map-limits/ from the GTDB r232 benchmark outputs.
usage: make_data.py BENCH_DIR OUT_DIR   (BENCH_DIR = .../earthdna/gtdbbench)"""
import os, sys
import pandas as pd
B, O = sys.argv[1], sys.argv[2]
os.makedirs(O, exist_ok=True)
w = lambda d, n: d.to_csv(os.path.join(O, n), index=False, float_format="%.4g")

# window length: simulated (mult, dm) at 1-32 kb, plus real and trimmed windows at 10 kb
a = pd.read_csv(os.path.join(B, "explorer/sim_acc.csv"))
a = a[a.space.isin(["s5", "p128", "p32", "s4", "map 2d"])]
w(a[["version", "kb", "space", "genus_acc", "genome_acc"]].sort_values(["version", "space", "kb"]), "length.csv")

E = os.path.join(B, "bio/eval")
# accuracy of real and rebuilt windows, by benchmark miss group
k = pd.read_csv(os.path.join(E, "knn.tsv"), sep="\t")
k["version"] = k.version.replace({"real (512, no PCA)": "real_nopca", "gene-oriented 1024": "gene1024", "leading-strand 1024": "lead1024"})
k["subset"] = k.subset.map({"all genomes": "all", "single-contig complete": "complete"})
w(k[["version", "subset", "queries", "n", "genus_acc", "genome_acc"]], "rebuild.csv")
h = pd.read_csv(os.path.join(E, "knn_hist.csv"))
h = h[h.version.isin(["real", "syn", "syn_ig", "aa"]) & (h.subset == "all genomes")]
w(h[["version", "queries", "level", "own", "n"]], "rebuild_hist.csv")

# variance decomposition: share of the excess over sampling noise, alone and unique
v = pd.read_csv(os.path.join(E, "var.tsv"), sep="\t")
tot = v[(v.subset == "all windows")].set_index("component")
rows = []
for g in ["GC", "amino acids", "codon bias (CAI, GC3)", "COG functions", "gene layout"]:
    rows.append((g, tot.loc[g + " alone", "share_of_excess"], tot.loc[g + " unique", "share_of_excess"]))
var = pd.DataFrame(rows, columns=["group", "alone", "unique"])
var["group"] = var.group.replace({"codon bias (CAI, GC3)": "codon bias (CAI and GC3)"})
w(var, "variance.csv")
noise = tot.loc["sampling noise (expected)", "share_of_total"]; allf = tot.loc["all features", "share_of_excess"]
c = v[v.subset == "single-contig complete"].set_index("component")
w(pd.DataFrame({"key": ["total_within", "noise_share", "features_share_of_excess", "replication_share", "replication_unique"],
                "value": [tot.loc["total within-genome", "variance"], noise, allf,
                          c.loc["replication (leading share, replichore) alone", "share_of_total"],
                          c.loc["replication unique", "share_of_total"]]}), "variance_totals.csv")

# distance from genome mean by within-genome CAI and GC z-score
d = pd.read_csv(os.path.join(E, "cai_gc_dist.tsv"), sep="\t")
w(d, "distance.csv")

# annotation-based correction
r = pd.read_csv(os.path.join(E, "corr.tsv"), sep="\t")
w(r[["features", "mode", "queries", "n", "genus_acc", "genome_acc"]], "correction.csv")
