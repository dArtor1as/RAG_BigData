# Stage 4 · Methods and models

**1,058,983 papers · 100 questions · BAAI/bge-small-en-v1.5**

Each paper contributes one normalized 384-dimensional embedding of its title and abstract. FAISS ranks documents by inner product. Flat supplies the exact reference ranking.

HNSW uses M=32, efConstruction=200 and efSearch=128. IVF-PQ uses 4096 lists, probes 32 and encodes each vector in 48 groups of 8 bits. It trained on 200,000 vectors.

| Index | Build (s) | RAM (MiB) | File (MiB) | Mean search (ms) | Recall@10 vs Flat |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | 2.0174 | 1551.484 | 1551.245 | 36.0889 | 100.0% |
| HNSW | 399.0461 | 1826.531 | 1826.090 | 0.9350 | 99.0% |
| IVF-PQ | 44.3523 | 65.188 | 62.962 | 0.3290 | 48.6% |

Each latency measurement times a single pre-encoded question on CPU. The benchmark uses 1 FAISS search thread(s), 10 timed passes and one warm-up pass. RAM estimates the resident memory consumed by loading an index into a fresh process. Recall is the mean fraction of Flat's top 10 row IDs that each index recovers.
