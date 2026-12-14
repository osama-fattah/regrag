from pathlib import Path

import pytest

from regrag.eval.ablation import run_ablation, score_config, to_markdown, write_ablation_report
from regrag.eval.run import load_gold

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gold():
    return load_gold(ROOT / "data/eval/gold.jsonl")


@pytest.fixture(scope="module")
def hard():
    return load_gold(ROOT / "data/eval/retrieval_hard.jsonl")


def test_single_retriever_modes_use_only_their_ranks(index):
    bm25 = index.search("EudraVigilance serious ICSR deadline", k=5, mode="bm25")
    dense = index.search("EudraVigilance serious ICSR deadline", k=5, mode="dense")
    assert bm25 and all(h.dense_rank is None and h.bm25_rank is not None for h in bm25)
    assert dense and all(h.bm25_rank is None and h.dense_rank is not None for h in dense)


def test_bm25_mode_returns_nothing_without_term_overlap(index):
    assert index.search("zzzz qqqq", k=5, mode="bm25") == []


def test_hybrid_is_the_default_mode(index):
    q = "how long are GxP records retained"
    assert [h.chunk.chunk_id for h in index.search(q, k=5)] == [
        h.chunk.chunk_id for h in index.search(q, k=5, mode="hybrid")
    ]


def test_unknown_mode_is_rejected(index):
    with pytest.raises(ValueError, match="unknown search mode"):
        index.search("anything", mode="splade")


def test_unanswerable_questions_are_skipped(index, gold):
    row = score_config(index, gold, [], "hybrid")
    assert row["n_gold"] == sum(g.get("answerable", True) for g in gold)
    assert row["n_para"] == 0 and row["para_passage_hit@1"] is None


def test_ablation_covers_every_configuration(index, gold, hard):
    rows = run_ablation(index, gold, hard, rrf_ks=(10, 60))
    assert [(r["mode"], r["rrf_k"]) for r in rows] == [
        ("bm25", None),
        ("dense", None),
        ("hybrid", 10),
        ("hybrid", 60),
    ]
    for r in rows:
        for key in ("doc_hit@1", "doc_mrr", "gold_passage_hit@1", "para_passage_mrr"):
            assert 0.0 <= r[key] <= 1.0


def test_hybrid_beats_each_retriever_alone_on_gold_passages(index, gold, hard):
    # Pins the finding reported in the README: fusion fixes the passages each retriever misses alone.
    by_mode = {r["mode"]: r for r in run_ablation(index, gold, hard, rrf_ks=(60,))}
    hybrid = by_mode["hybrid"]["gold_passage_hit@1"]
    assert hybrid >= by_mode["bm25"]["gold_passage_hit@1"]
    assert hybrid >= by_mode["dense"]["gold_passage_hit@1"]
    assert hybrid == 1.0


def test_report_is_written(index, gold, hard, tmp_path):
    rows = run_ablation(index, gold, hard, rrf_ks=(60,))
    path = write_ablation_report(rows, tmp_path, index.embedder.name)
    text = path.read_text(encoding="utf-8")
    assert "| BM25 only |" in text and "| Hybrid RRF (k=60) |" in text
    assert (tmp_path / "retrieval_ablation.json").exists()
    assert to_markdown(rows, "x").startswith("# Retrieval ablation (x)")
