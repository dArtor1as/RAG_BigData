# FAISS index scaling

BGE-small-en-v1.5 · 384 dimensions · 100 queries · 10 timed passes · 1 search thread

| Papers | Index | Build (s) | Index RAM (MiB) | Mean search (ms) | Recall@10 vs Flat |
|---:|:---|---:|---:|---:|---:|
| 10,000 | Flat | 0.0207 | 14.89 | 0.3658 | 100.0% |
| 10,000 | HNSW | 0.4772 | 17.58 | 0.1300 | 99.8% |
| 10,000 | IVF-PQ | 3.6679 | 1.42 | 0.0953 | 61.1% |
| 100,000 | Flat | 0.1625 | 146.72 | 3.5068 | 100.0% |
| 100,000 | HNSW | 22.9493 | 172.50 | 0.6650 | 99.0% |
| 100,000 | IVF-PQ | 9.7764 | 10.75 | 0.1730 | 55.6% |
| 1,058,983 | Flat | 2.0174 | 1,551.48 | 36.0889 | 100.0% |
| 1,058,983 | HNSW | 399.0461 | 1,826.53 | 0.9350 | 99.0% |
| 1,058,983 | IVF-PQ | 44.3523 | 65.19 | 0.3290 | 48.6% |

## Recall@10 vs Flat

| Papers | Flat | HNSW | IVF-PQ |
|---:|---:|---:|---:|
| 10,000 | 100.0% | 99.8% | 61.1% |
| 100,000 | 100.0% | 99.0% | 55.6% |
| 1,058,983 | 100.0% | 99.0% | 48.6% |

Each prefix starts at row ID 0. Recall measures mean top-10 overlap with exact Flat at the same size. Search times exclude query encoding and document lookup. RAM is the estimated RSS increase on loading the index. Build times come from the original builds.

IVF-PQ uses size-dependent training and partition counts. The curves reflect both corpus size and these settings.

- 10,000 papers: nlist=256, nprobe=32, PQ=48 x 8 bits, training set=10,000.
- 100,000 papers: nlist=2564, nprobe=32, PQ=48 x 8 bits, training set=100,000.
- 1,058,983 papers: nlist=4096, nprobe=32, PQ=48 x 8 bits, training set=200,000.
