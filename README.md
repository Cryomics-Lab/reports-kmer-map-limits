# reports-kmer-map-limits

Analysis code and derived data for the Cryomics Lab report
[How much window length and genome biology limit k-mer maps of genome fragments](https://cryomics.org/reports/kmer-map-limits/).

- `scripts/simgen.py`, `scripts/simlen.py`: simulated windows (10 kb versions; 1–32 kb lengths) from GTDB r232 5-mer counts
- `scripts/ladder.py`, `scripts/bench_knn.py`: exact and map 15-neighbour scoring
- `scripts/tar_pick.py`, `scripts/bio_windows.py`, `scripts/bio_eval.py`, `scripts/cai_follow.py`: the 2,643-genome annotation analysis (GlobDB r226 gene and COG annotations)
- `make_data.py BENCH_DIR data/`: writes the CSVs the report's figures load (copied to `site/reports/kmer-map-limits/data/`)

The full benchmark inputs (5-mer counts of 49.7 million windows) are not included; see the report's Methods.

## Report backup

`report/` is a copy of the write-up as built for cryomics.org: the whole `site/reports/kmer-map-limits/`
folder of the site's repository (the page, `report.json` and the data and images it loads). It is refreshed
whenever the report changes. The page needs the site's shared `/assets/` styles and script to render, so read
it at https://cryomics.org/reports/kmer-map-limits/.
