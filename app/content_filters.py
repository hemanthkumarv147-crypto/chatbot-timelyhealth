"""Content normalization helpers for website pages and indexed chunks."""
from __future__ import annotations

import re


def clean_page_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def is_junk_section(heading: str = "", text: str = "") -> bool:
    """Reject only empty content; wording does not determine factual relevance."""
    return not clean_page_text(text)


def is_catalog_card(heading: str = "", text: str = "") -> bool:
    """Identify a text card structurally without matching product vocabulary."""
    title = clean_page_text(heading)
    body = clean_page_text(text)
    return bool(title and body and len(title.split()) <= 12 and len(body.split()) >= 6)


def sanitize_record(doc, meta):
    cleaned = clean_page_text(str(doc or ""))
    if not cleaned:
        return None
    return cleaned, meta
