"""Retrieval ablation: BM25 only vs dense only vs hybrid (RRF), on both question sets.

The README claims hybrid retrieval is worth the extra machinery. This module measures it, with
no LLM involved, so it runs offline and in CI:

- gold set (exact SOP vocabulary): document-level hit@1, hit@3 and MRR, plus passage-level
  hit@1 / MRR (is the chunk that contains every key fact ranked first?);
- paraphrase set (everyday wording such as "field rep" or "lorry"): passage-level hit@1 / MRR.

It also sweeps the RRF constant k for the hybrid mode, since k decides how much the top ranks
of each retriever dominate the fused list.
"""

from __future__ import annotations

import json
from pathlib import Path

from regrag.eval import metrics as m
from regrag.finetune import evidence_chunks
from regrag.index import SEARCH_MODES, HybridIndex

DEFAULT_RRF_KS = (1, 10, 60, 120)


def score_config(
    index: HybridIndex, gold: list[dict], hard: list[dict], mode: str, rrf_k: int = 60, k: int = 10
) -> dict:
    """Retrieval metrics for one (mode, rrf_k) configuration. Unanswerable questions are skipped."""
    doc_rows: list[dict] = []
    passage: dict[str, list[float]] = {"gold_hit1": [], "gold_mrr": [], "para_hit1": [], "para_mrr": []}

    for prefix, items in (("gold", gold), ("para", hard)):
        for g in items:
            if not g.get("answerable", True):
                continue
            ranked = [h.chunk.chunk_id for h in index.search(g["question"], k=k, rrf_k=rrf_k, mode=mode)]
            if prefix == "gold" and g.get("gold_docs"):
                docs = m.doc_ranking(ranked)
                doc_rows.append(
                    {
                        "hit@1": m.hit_at_k(docs, g["gold_docs"], 1),
                        "hit@3": m.hit_at_k(docs, g["gold_docs"], 3),
                        "mrr": m.reciprocal_rank(docs, g["gold_docs"]),
                    }
                )
            ev = evidence_chunks(index, g.get("key_facts", []))
            if not ev:
                continue
            passage[f"{prefix}_hit1"].append(float(bool(ranked) and ranked[0] in ev))
            passage[f"{prefix}_mrr"].append(next((1.0 / i for i, c in enumerate(ranked, 1) if c in ev), 0.0))

    def avg(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "mode": mode,
        "rrf_k": rrf_k if mode == "hybrid" else None,
        "doc_hit@1": avg([r["hit@1"] for r in doc_rows]),
        "doc_hit@3": avg([r["hit@3"] for r in doc_rows]),
        "doc_mrr": avg([r["mrr"] for r in doc_rows]),
        "gold_passage_hit@1": avg(passage["gold_hit1"]),
        "gold_passage_mrr": avg(passage["gold_mrr"]),
        "para_passage_hit@1": avg(passage["para_hit1"]),
        "para_passage_mrr": avg(passage["para_mrr"]),
        "n_gold": len(doc_rows),
        "n_gold_passage": len(passage["gold_hit1"]),
        "n_para": len(passage["para_hit1"]),
    }


def run_ablation(
    index: HybridIndex, gold: list[dict], hard: list[dict], rrf_ks: tuple[int, ...] = DEFAULT_RRF_KS
) -> list[dict]:
    rows = [score_config(index, gold, hard, mode) for mode in SEARCH_MODES if mode != "hybrid"]
    rows += [score_config(index, gold, hard, "hybrid", rrf_k=k) for k in rrf_ks]
    return rows


COLUMNS = [
    ("doc_hit@1", "Gold doc hit@1"),
    ("doc_mrr", "Gold doc MRR"),
    ("gold_passage_hit@1", "Gold passage hit@1"),
    ("gold_passage_mrr", "Gold passage MRR"),
    ("para_passage_hit@1", "Paraphrase passage hit@1"),
    ("para_passage_mrr", "Paraphrase passage MRR"),
]


def _label(row: dict) -> str:
    return {"bm25": "BM25 only", "dense": "Dense only"}.get(row["mode"], f"Hybrid RRF (k={row['rrf_k']})")


def to_markdown(rows: list[dict], embedder: str) -> str:
    first = rows[0]
    lines = [
        f"# Retrieval ablation ({embedder})",
        "",
        f"Gold set: {first['n_gold']} answerable questions ({first['n_gold_passage']} with a single "
        f"evidence passage). Paraphrase set: {first['n_para']} questions. Top 10 chunks per query.",
        "",
        "| Retriever | " + " | ".join(h for _, h in COLUMNS) + " |",
        "| --- |" + " --- |" * len(COLUMNS),
    ]
    for r in rows:
        cells = ["n/a" if r[key] is None else f"{r[key]:.3f}" for key, _ in COLUMNS]
        lines.append(f"| {_label(r)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_ablation_report(rows: list[dict], out_dir: str | Path, embedder: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval_ablation.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    path = out / "retrieval_ablation.md"
    path.write_text(to_markdown(rows, embedder), encoding="utf-8")
    return path
