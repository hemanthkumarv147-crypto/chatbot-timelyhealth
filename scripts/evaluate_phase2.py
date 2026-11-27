"""Source-and-fact holdout evaluator for the Timely Health / Iryax chatbot.

Examples:
  python scripts/evaluate_phase2.py --predictions predictions.json
  set CHROMA_DB_PATH=C:\\path\\to\\isolated_chroma_copy
  python scripts/evaluate_phase2.py --output phase2_results.json

This is an automated *reference-fact* check, not proof of semantic correctness.
It does not infer retrieval Recall@k unless actual selected chunk IDs are supplied.
"""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = PROJECT_ROOT / "tests" / "phase2_holdout.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "phase2_holdout_results.json"


def _normalized(value):
    """Normalize punctuation/spacing without inventing synonyms."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", str(value).casefold())).strip()


def _fact_present(answer, expression):
    """A `|` in a reference fact means alternatives, not separate requirements."""
    text = _normalized(answer)
    return any(
        bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))
        for option in str(expression).split("|")
        if (phrase := _normalized(option))
    )


def score_row(case, row):
    """Score one holdout response. A citation alone can never pass a fact case."""
    answer = str(row.get("answer") or "").strip()
    mode = str(row.get("mode") or "").upper()
    sources = [str(item) for item in (row.get("sources") or [])]
    expected_sources = [str(item) for item in (case.get("sources") or [])]
    expected_facts = list(case.get("facts") or [])
    terminal = row.get("terminal_event") is True
    unsupported = bool(case.get("unsupported"))

    checks = {
        "terminal_event": terminal,
        "answer_present": bool(answer),
        "sources_match": all(url in sources for url in expected_sources),
        "facts_match": all(_fact_present(answer, fact) for fact in expected_facts),
        "abstention_correct": mode == "NOT_FOUND" if unsupported else mode != "NOT_FOUND",
    }
    if unsupported:
        checks["sources_match"] = not sources
        checks["facts_match"] = True
    else:
        # Reject empty or unverified-looking fallback text even if a URL is cited.
        checks["answer_present"] = bool(answer) and not any(
            phrase in answer.casefold()
            for phrase in ("i couldn't find that detail", "don't have that information")
        )

    expected_chunks = set(str(item) for item in (case.get("chunks") or []))
    selected_chunks = row.get("selected_chunk_ids")
    chunk_recall = None
    if expected_chunks and selected_chunks is not None:
        chunk_recall = len(expected_chunks.intersection(map(str, selected_chunks))) / len(expected_chunks)

    return {
        "question": case.get("question", ""),
        "passed": all(checks.values()),
        "checks": checks,
        "expected_sources": expected_sources,
        "sources": sources,
        "expected_facts": expected_facts,
        "matched_facts": [
            _fact_present(answer, fact) for fact in expected_facts
        ],
        "chunk_recall": chunk_recall,
        "latency_ms": row.get("latency_ms"),
        "answer": answer,
        "mode": mode,
    }


def _run_live(case):
    # Import only in live mode, so offline scoring needs no ChromaDB/Ollama.
    from app.rag.engine import ChatSession
    from app.rag.widget_chat import iter_respond

    session = ChatSession()
    for question in case.get("history") or []:
        for event in iter_respond(session, question):
            if event.get("type") == "error":
                raise RuntimeError(event.get("message") or "History turn failed")
            if event.get("type") == "done":
                break
    started = time.perf_counter()
    first_token_ms = None
    terminal = None
    for event in iter_respond(session, case["question"]):
        if event.get("type") == "error":
            raise RuntimeError(event.get("message") or "Chat turn failed")
        if event.get("type") == "token" and first_token_ms is None:
            first_token_ms = round((time.perf_counter() - started) * 1000, 1)
        if event.get("type") == "done":
            terminal = event
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    if terminal is None:
        return {"answer": "", "sources": [], "mode": "ERROR", "terminal_event": False,
                "latency_ms": elapsed_ms, "first_token_ms": first_token_ms}
    return {**terminal, "terminal_event": True, "latency_ms": elapsed_ms,
            "first_token_ms": first_token_ms}


def _require_isolated_database():
    # PersistentClient may write on open, so never run live tests against a
    # production snapshot or either bundled database directory.
    from config import PROJECT_ROOT as root, settings

    selected = settings.chroma_path.resolve()
    protected = {
        (root / "data" / "chroma_db").resolve(),
        (root / "data" / "chroma_db_repaired").resolve(),
    }
    if selected in protected or not selected.exists():
        raise RuntimeError(
            "Live evaluation requires CHROMA_DB_PATH pointing to an existing, "
            "disposable copy of the index (not data/chroma_db or data/chroma_db_repaired)."
        )
    if settings.website_sync_enabled or settings.website_deep_sync_enabled:
        raise RuntimeError("Disable WEBSITE_SYNC_ENABLED and WEBSITE_DEEP_SYNC_ENABLED first.")


def evaluate(cases, predictions):
    if len(predictions) != len(cases):
        raise ValueError("Number of predictions must match number of cases")
    results = [score_row(case, row) for case, row in zip(cases, predictions)]
    latencies = [r["latency_ms"] for r in results if isinstance(r["latency_ms"], (int, float))]
    measured_recalls = [r["chunk_recall"] for r in results if r["chunk_recall"] is not None]
    return {
        "total": len(results),
        "passed": sum(row["passed"] for row in results),
        "failed": sum(not row["passed"] for row in results),
        "average_latency_ms": round(statistics.mean(latencies), 1) if latencies else None,
        "p95_latency_ms": (
            round(sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))], 1)
            if latencies else None
        ),
        "mean_chunk_recall": round(statistics.mean(measured_recalls), 3) if measured_recalls else None,
        "limitations": [
            "Fact matching is lexical and does not verify all claim relationships or unsupported extra claims.",
            "Cited URL matching does not prove that the passage supports every claim.",
            "Chunk recall is unavailable unless predictions include selected_chunk_ids.",
            "First-token timing measures the server iterator, not browser paint or network latency.",
        ],
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--predictions", type=Path, help="Score saved responses without Ollama")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.predictions:
        saved = json.loads(args.predictions.read_text(encoding="utf-8"))
        predictions = saved["predictions"] if isinstance(saved, dict) else saved
    else:
        _require_isolated_database()
        predictions = []
        for i, case in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] {case['question']}", flush=True)
            try:
                predictions.append(_run_live(case))
            except Exception as exc:
                predictions.append({
                    "answer": "", "sources": [], "mode": "ERROR",
                    "terminal_event": False, "error_type": type(exc).__name__,
                })
    report = evaluate(cases, predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Holdout: {report['passed']}/{report['total']} passed; output: {args.output}")
    print("Note: fact and citation checks are automated proxies; human review is still needed.")


if __name__ == "__main__":
    main()
