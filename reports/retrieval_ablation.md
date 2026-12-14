# Retrieval ablation (hashing-2048)

Gold set: 25 answerable questions (25 with a single evidence passage). Paraphrase set: 22 questions. Top 10 chunks per query.

| Retriever | Gold doc hit@1 | Gold doc MRR | Gold passage hit@1 | Gold passage MRR | Paraphrase passage hit@1 | Paraphrase passage MRR |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 only | 1.000 | 1.000 | 0.960 | 0.980 | 0.591 | 0.705 |
| Dense only | 0.960 | 0.980 | 0.960 | 0.980 | 0.545 | 0.615 |
| Hybrid RRF (k=1) | 1.000 | 1.000 | 1.000 | 1.000 | 0.591 | 0.672 |
| Hybrid RRF (k=10) | 1.000 | 1.000 | 1.000 | 1.000 | 0.591 | 0.687 |
| Hybrid RRF (k=60) | 1.000 | 1.000 | 1.000 | 1.000 | 0.591 | 0.687 |
| Hybrid RRF (k=120) | 1.000 | 1.000 | 1.000 | 1.000 | 0.591 | 0.692 |
