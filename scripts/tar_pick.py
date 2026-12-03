#!/usr/bin/env python3
"""Copy the members of a tar stream (stdin) whose genome accession is in KEEP to a tar stream (stdout).
usage: pigz -dc TAR.gz | tar_pick.py KEEP > picked.tar"""
import os, sys, tarfile
keep = set(l.strip() for l in open(sys.argv[1]) if l.strip())
n = 0
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as t, tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as o:
    for m in t:
        if not m.isfile() or not m.name.endswith("_genomic.fna.gz"): continue
        if os.path.basename(m.name).replace("_genomic.fna.gz", "") in keep:
            o.addfile(m, t.extractfile(m)); n += 1
            if n % 200 == 0: print(n, file=sys.stderr, flush=True)
print("picked", n, file=sys.stderr)
