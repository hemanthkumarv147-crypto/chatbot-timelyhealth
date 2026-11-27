"""Comprehensive evaluation dataset builder and accuracy assessment."""
from __future__ import annotations

import json
from pathlib import Path

from app.rag import engine


def build_dataset(output_dir: Path | None = None) -> list[dict]:
    pages = getattr(engine, "PAGES", {})
    collection = engine.get_collection()
    data = collection.get(include=["documents", "metadatas"])
    ids = data.get("ids", []) or []
    documents = data.get("documents", []) or []
    metadatas = data.get("metadatas", []) or []

    records_by_url: dict[str, list[tuple[str, str, dict]]] = {}
    for doc_id, doc, meta in zip(ids, documents, metadatas):
        url = (meta or {}).get("source_url")
        heading = (meta or {}).get("section_heading", "").strip()
        if not url or url not in set(pages.values()):
            continue
        if "Mission & Vision" in heading or not heading:
            continue
        if url not in records_by_url:
            records_by_url[url] = []
        records_by_url[url].append((doc_id, doc, meta))

    dataset = []
    for url, records in records_by_url.items():
        doc_id, doc, meta = records[0]
        heading = meta.get("section_heading", "").strip()
        templates = [
            f"What is {heading}?",
            f"Explain {heading}.",
            f"What are the features of {heading}?",
            f"Tell me about {heading}."
        ]
        for q in templates:
            dataset.append({
                "kind": "supported",
                "question": q,
                "expected_source": url,
                "expected_document_ids": [doc_id],
                "heading": heading,
            })

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "dataset.json").write_text(
            json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return dataset
