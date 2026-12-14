"""Command line: regrag ingest | ask | agent | eval | eval-agent | eval-retrieval | serve."""

from __future__ import annotations

import argparse
import json
import sys

from regrag.config import Settings


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="regrag", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="chunk and index a folder of .md/.txt/.pdf files")
    pi.add_argument("--src", default="data/sample_corpus")

    pa = sub.add_parser("ask", help="ask one question")
    pa.add_argument("question")
    pa.add_argument("--json", action="store_true")

    pg = sub.add_parser("agent", help="ask the tool-calling agent (SOPs + CAPA register)")
    pg.add_argument("question")
    pg.add_argument("--json", action="store_true")

    sub.add_parser("mcp", help="run the MCP server over stdio (for Claude Desktop etc.)")

    pf = sub.add_parser("finetune", help="LoRA fine-tune a cross-encoder reranker and compare retrieval")
    pf.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    pf.add_argument("--out", default="models/reranker-lora")
    pf.add_argument(
        "--queries",
        choices=["llm", "heuristic"],
        default="llm",
        help="who writes the synthetic training questions (llm needs REGRAG_LLM set)",
    )
    pf.add_argument("--epochs", type=int, default=3)
    pf.add_argument("--rank", type=int, default=8, help="LoRA rank r")

    pe = sub.add_parser("eval", help="run the gold set and write a report")
    pe.add_argument("--gold", default="data/eval/gold.jsonl")
    pe.add_argument("--out", default="reports")
    pe.add_argument("--gate", action="store_true", help="exit 1 if metrics fall below thresholds")

    pv = sub.add_parser("eval-agent", help="score the agent's tool selection, sources and abstention")
    pv.add_argument("--gold", default="data/eval/agent_gold.jsonl")
    pv.add_argument("--out", default="reports")
    pv.add_argument("--as-of", default=None, help="date the agent treats as today (default: gold-set date)")
    pv.add_argument("--gate", action="store_true", help="exit 1 if metrics fall below thresholds")

    pr = sub.add_parser(
        "eval-retrieval", help="ablation: BM25 only vs dense only vs hybrid RRF (no LLM needed)"
    )
    pr.add_argument("--gold", default="data/eval/gold.jsonl")
    pr.add_argument("--hard", default="data/eval/retrieval_hard.jsonl")
    pr.add_argument("--out", default="reports")

    ps = sub.add_parser("serve", help="run the API")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)
    s = Settings.from_env()

    if args.cmd == "ingest":
        from regrag.embeddings import get_embedder
        from regrag.index import HybridIndex
        from regrag.ingest import load_corpus

        chunks = load_corpus(args.src)
        HybridIndex.build(chunks, get_embedder(s)).save(s.index_dir)
        print(
            f"Indexed {len(chunks)} chunks from {len({c.doc_id for c in chunks})} documents -> {s.index_dir}"
        )
        return 0

    if args.cmd == "ask":
        from regrag.pipeline import RegRAG

        a = RegRAG.from_settings(s).ask(args.question)
        if args.json:
            print(json.dumps(a.to_dict(), indent=2))
        else:
            print(a.answer)
            for c in a.citations:
                print(f"  [{c.n}] {c.title} > {c.section} ({c.chunk_id})")
        return 0

    if args.cmd == "agent":
        import os

        from regrag.agent import ToolAgent
        from regrag.llm import get_tool_chat
        from regrag.pipeline import RegRAG
        from regrag.register import CapaRegister
        from regrag.tools import Toolbox

        path = os.getenv("REGRAG_CAPA_REGISTER", "data/registers/capa_register.csv")
        register = CapaRegister.load(path) if os.path.exists(path) else None
        r = ToolAgent(Toolbox(RegRAG.from_settings(s), register), get_tool_chat(s)).run(args.question)
        if args.json:
            print(json.dumps(r.to_dict(), indent=2))
        else:
            print(r.answer)
            print("  tools: " + " -> ".join(f"{st.tool}({json.dumps(st.args)})" for st in r.steps))
            if r.sources:
                print("  sources: " + ", ".join(r.sources))
        return 0

    if args.cmd == "mcp":
        from regrag.mcp_server import main as mcp_main

        mcp_main()
        return 0

    if args.cmd == "finetune":
        return _finetune(args, s)

    if args.cmd == "eval":
        from regrag.eval.run import check_gates, evaluate, load_gold, write_report
        from regrag.pipeline import RegRAG

        rag = RegRAG.from_settings(s)
        rows, summary = evaluate(rag, load_gold(args.gold))
        path = write_report(rows, summary, args.out, f"{rag.reasoner.name} + {rag.index.embedder.name}")
        print(json.dumps(summary, indent=2))
        print(f"Report: {path}")
        if args.gate and (failures := check_gates(summary)):
            print("Quality gate FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
            return 1
        return 0

    if args.cmd == "eval-agent":
        return _eval_agent(args, s)

    if args.cmd == "eval-retrieval":
        from regrag.embeddings import get_embedder
        from regrag.eval.ablation import run_ablation, to_markdown, write_ablation_report
        from regrag.eval.run import load_gold
        from regrag.index import HybridIndex

        index = HybridIndex.load(s.index_dir, get_embedder(s))
        rows = run_ablation(index, load_gold(args.gold), load_gold(args.hard))
        path = write_ablation_report(rows, args.out, index.embedder.name)
        print(to_markdown(rows, index.embedder.name))
        print(f"Report: {path}")
        return 0

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("regrag.api:app", host=args.host, port=args.port)
        return 0
    return 2


def _eval_agent(args, s: Settings) -> int:
    import os
    from datetime import date

    from regrag.agent import ToolAgent
    from regrag.eval.agent_eval import DEFAULT_AS_OF, evaluate_agent, write_agent_report
    from regrag.eval.agent_eval import DEFAULT_GATES as AGENT_GATES
    from regrag.eval.run import check_gates, load_gold
    from regrag.llm import get_tool_chat
    from regrag.pipeline import RegRAG
    from regrag.register import CapaRegister
    from regrag.tools import Toolbox

    register = CapaRegister.load(os.getenv("REGRAG_CAPA_REGISTER", "data/registers/capa_register.csv"))
    today = date.fromisoformat(args.as_of) if args.as_of else DEFAULT_AS_OF
    chat = get_tool_chat(s)
    agent = ToolAgent(Toolbox(RegRAG.from_settings(s), register), chat, today=today)
    rows, summary = evaluate_agent(agent, load_gold(args.gold))
    label = f"{chat.name if chat else 'offline-planner'}, as of {today.isoformat()}"
    path = write_agent_report(rows, summary, args.out, label)
    print(json.dumps(summary, indent=2))
    print(f"Report: {path}")
    if args.gate and (failures := check_gates(summary, AGENT_GATES)):
        print("Agent quality gate FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


def _finetune(args, s: Settings) -> int:
    from pathlib import Path

    from regrag.embeddings import get_embedder
    from regrag.eval.run import load_gold
    from regrag.finetune import (
        build_pairs,
        heuristic_queries,
        llm_queries,
        retrieval_eval,
        train_lora_reranker,
    )
    from regrag.index import HybridIndex
    from regrag.llm import get_llm
    from regrag.rerank import CrossEncoderReranker

    index = HybridIndex.load(s.index_dir, get_embedder(s))
    gold = load_gold("data/eval/gold.jsonl")
    hard = load_gold("data/eval/retrieval_hard.jsonl")
    llm = get_llm(s) if args.queries == "llm" else None
    if args.queries == "llm" and llm is None:
        print(
            "--queries llm needs REGRAG_LLM set (e.g. gemini); using heuristic queries instead.",
            file=sys.stderr,
        )
    query_fn = llm_queries(llm) if llm else heuristic_queries

    print("Generating training queries ...")
    pairs, dropped = build_pairs(index, query_fn, [g["question"] for g in gold + hard])
    print(f"  {len(pairs)} training pairs; {dropped} queries dropped as too close to the eval sets")

    rows = []

    def measure(label: str) -> None:
        rows.append((label, retrieval_eval(index, gold), retrieval_eval(index, hard)))

    measure("hybrid (no reranker)")
    index.reranker = CrossEncoderReranker(args.base)
    measure(f"+ {Path(args.base).name} (pretrained)")
    print("Training LoRA adapter ...")
    summary = train_lora_reranker(pairs, index, args.base, args.out, epochs=args.epochs, r=args.rank)
    print(
        f"  {summary.trainable_params:,} of {summary.total_params:,} parameters trained; "
        f"losses per epoch {summary.epoch_losses}; {summary.seconds}s"
    )
    index.reranker = CrossEncoderReranker(args.base, args.out)
    measure("+ LoRA fine-tuned")

    lines = [
        "# Reranker evaluation (passage-level retrieval)",
        "",
        f"Training: {summary.n_pairs} synthetic queries ({args.queries}), {summary.n_examples} examples, "
        f"LoRA r={summary.lora_r}, {summary.epochs} epochs, "
        f"{summary.trainable_params:,}/{summary.total_params:,} parameters trained.",
        "",
        "| Retriever | Gold set hit@1 | Gold set MRR | Paraphrase set hit@1 | Paraphrase set MRR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, g, h in rows:
        cells = [g["passage_hit@1"], g["passage_mrr"], h["passage_hit@1"], h["passage_mrr"]]
        lines.append(f"| {label} | " + " | ".join(str(c) for c in cells) + " |")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/rerank_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:]))
    print("Report: reports/rerank_report.md")
    print(f"Use it: set REGRAG_RERANKER={args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except Exception as e:  # show the provider's own error text (e.g. Gemini's JSON-array errors)
        if type(e).__module__.startswith("google.genai") and hasattr(e, "message"):
            # google-genai errors carry .code / .message
            code = getattr(e, "code", None)
            print(f"Gemini API error {code}: {e.message}", file=sys.stderr)
            print(_hint(code, "GEMINI_API_KEY"), file=sys.stderr)
            return 1
        resp = getattr(e, "response", None)
        if resp is None or not hasattr(resp, "text"):
            raise
        code = getattr(resp, "status_code", None)
        print(f"Model API error {code}: {resp.text[:1500]}", file=sys.stderr)
        print(_hint(code, "OPENAI_API_KEY / OPENAI_BASE_URL (with trailing slash)"), file=sys.stderr)
        return 1


def _hint(code, key_vars: str) -> str:
    if code in (429, 500, 502, 503, 504):
        return (
            "The provider is busy or rate-limiting; retries were already attempted. Wait a few "
            "minutes, lower REGRAG_MAX_RPM, or set REGRAG_LLM_MODEL to a lighter model."
        )
    if code == 404:
        return "Model not found: set REGRAG_LLM_MODEL to a model your key can access."
    return f"Check {key_vars} and REGRAG_LLM_MODEL."


if __name__ == "__main__":
    raise SystemExit(main())
