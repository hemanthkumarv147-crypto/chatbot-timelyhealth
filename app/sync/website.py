"""Incrementally synchronize website pages into ChromaDB."""

import argparse
import hashlib
import json
import math
import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag, urlunparse
from urllib import robotparser

import chromadb
import ollama
import requests
from bs4 import BeautifulSoup

from config import PROJECT_ROOT, settings
from app.browser import render_page_html
from app.content_filters import clean_page_text
from app.rag import engine as rag

HASH_FILE = PROJECT_ROOT / "data" / "page_hashes.json"

CHUNK_SIZE = settings.website_chunk_size
CHUNK_OVERLAP = settings.website_chunk_overlap
EMBED_BATCH_SIZE = settings.website_embed_batch_size
REQUEST_TIMEOUT = settings.website_request_timeout
USER_AGENT = settings.website_user_agent
REQUEST_DELAY = max(0.0, float(settings.website_request_delay or 0.5))
MIN_READABLE_TEXT_CHARS = 80


def _throttle():
    if REQUEST_DELAY > 0:
        time.sleep(REQUEST_DELAY)

# Deep crawling uses the configured seed pages in data/website_pages.json.
DEEP_SYNC_ENABLED = settings.website_deep_sync_enabled
DEEP_SYNC_MAX_PAGES = max(1, settings.website_deep_sync_max_pages)
DEEP_SYNC_MAX_DEPTH = max(0, settings.website_deep_sync_max_depth)

# Exclude common utility, account, and non-content routes from deep crawling.
SKIPPED_PATH_PARTS = (
    "/wp-admin", "/login", "/logout", "/cart", "/checkout",
    "/account", "/my-account", "/cdn-cgi", "/search",
)
SKIPPED_EXTENSIONS = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp",
    ".zip", ".rar", ".doc", ".docx", ".xls", ".xlsx", ".mp4",
    ".mp3", ".css", ".js", ".xml",
)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})
SYNC_LOCK = threading.Lock()
LAST_SYNC = {
    "running": False,
    "last_started": None,
    "last_finished": None,
    "last_report": {},
    "last_failures": [],
    "last_error": None,
    "changed": False,
}

_ROBOTS_CACHE = {}


def robots_allowed(url):
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in _ROBOTS_CACHE:
        parser = robotparser.RobotFileParser()
        robots_url = urljoin(origin, "/robots.txt")
        parser.set_url(robots_url)
        try:
            response = get_allowed_response(
                SESSION, robots_url, settings.website_allowed_hosts, REQUEST_TIMEOUT,
            )
            if response.status_code in {401, 403}:
                parser.disallow_all = True
            elif response.status_code in {404, 410}:
                parser.allow_all = True
            else:
                response.raise_for_status()
                parser.parse(response.text.splitlines())
        except Exception as exc:
            raise RuntimeError(
                f"Could not verify robots.txt for {origin}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        _ROBOTS_CACHE[origin] = parser
    parser = _ROBOTS_CACHE.get(origin)
    return bool(parser and parser.can_fetch(USER_AGENT, url))


# ---------------------------------------------------------------------------
# FETCHING / PARSING
# ---------------------------------------------------------------------------

def render_with_playwright(url):
    """Render a JavaScript-heavy page when static HTML has too little content."""
    return render_page_html(url, USER_AGENT)


def _clean_text(value):
    return re.sub(r"\s+", " ", value or "").strip()


def parse_html(html):
    """Extract page content in DOM order while retaining section boundaries.

    Many catalog pages use div/span cards rather than paragraph elements. The
    extraction must keep those cards *and* their nearest semantic headings;
    replacing structured text with a flat get_text() result loses that link.
    """
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup([
        "script", "style", "noscript", "svg", "iframe", "template",
        "input", "textarea", "select", "option",
    ]):
        tag.decompose()
    for tag in list(soup.find_all(True)):
        inline_style = str(tag.attrs.get("style") or "")
        if tag.parent is not None and re.search(
            r"(?:display\s*:\s*none|visibility\s*:\s*hidden)",
            inline_style,
            re.I,
        ):
            tag.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    for selector in (
        "header", "nav", "footer", "aside",
        "[aria-hidden='true']", "[hidden]",
        "[class*='cookie']", "[class*='breadcrumb']",
        "[class*='popup']", "[class*='modal']", "[class*='footer']",
        "[class*='navbar']", "[class*='navigation']",
    ):
        for tag in soup.select(selector):
            tag.decompose()

    content_root = (
        soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )

    lines = []
    headings = {"h1", "h2", "h3", "h4", "h5", "h6"}
    blocks = headings | {"p", "li", "dt", "dd", "blockquote"}
    supplemental = {"div", "span", "a", "button", "label"}
    for element in content_root.find_all(True, recursive=True):
        if element.name not in blocks | supplemental:
            continue
        if element.name in supplemental:
            # Capture leaf content in div/span layouts without duplicating a
            # parent section or an existing paragraph/list/heading.
            if element.find_parent(list(blocks)):
                continue
            if element.find(list(blocks | supplemental)):
                continue
        elif element.name in {"p", "dt", "dd", "blockquote"}:
            if element.find_parent(["li"]):
                continue
        value = _clean_text(element.get_text(" ", strip=True))
        if not value:
            continue
        if element.name in headings:
            level = int(element.name[1])
            line = f"{'#' * level} {value}"
        elif element.name == "li":
            line = f"- {value}"
        else:
            line = value
        if not lines or line.casefold() != lines[-1].casefold():
            lines.append(line)
    text = "\n".join(lines).strip()
    if not text:
        text = "\n".join(
            _clean_text(line)
            for line in content_root.get_text("\n", strip=True).splitlines()
            if _clean_text(line)
        ).strip()
    return title, text, soup


def get_allowed_response(session, url, allowed_hosts, timeout):
    allowed = {host.lower().removeprefix("www.") for host in allowed_hosts}
    for _ in range(6):
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        if (parsed.scheme not in {"http", "https"} or host not in allowed
                or parsed.username is not None or parsed.password is not None):
            raise requests.exceptions.InvalidURL("Crawler URL is outside the allowed hosts.")
        response = session.get(url, timeout=timeout, allow_redirects=False)
        if response.status_code not in {301, 302, 303, 307, 308}:
            return response
        location = response.headers.get("location")
        response.close()
        if not location:
            raise requests.exceptions.InvalidURL("Redirect is missing a destination.")
        url = urljoin(url, location)
    raise requests.exceptions.TooManyRedirects("Crawler redirect limit exceeded.")


class PageGone(RuntimeError):
    """The allowed origin affirmatively marked a page as permanently gone."""


def fetch_page(url):
    """
    Return (title, text, soup). An explicit HTTP 410 signals removal.

    Network errors and empty pages raise exceptions so old indexed content
    remains intact.
    """
    if not robots_allowed(url):
        raise RuntimeError("Page disallowed by robots.txt.")
    _throttle()
    response = get_allowed_response(SESSION, url, settings.website_allowed_hosts, REQUEST_TIMEOUT)

    if response.status_code == 410:
        raise PageGone("Page returned HTTP 410.")
    if response.status_code == 404:
        raise RuntimeError(
            f"Page returned HTTP {response.status_code}; previous index preserved."
        )

    response.raise_for_status()
    final_host = (urlparse(response.url).hostname or "").lower()
    allowed_hosts = {
        host.lower().removeprefix("www.")
        for host in settings.website_allowed_hosts
    }
    if final_host.removeprefix("www.") not in allowed_hosts:
        raise RuntimeError(
            f"Page redirected to disallowed host {final_host!r}; "
            "previous index preserved."
        )
    content_type = response.headers.get("content-type", "").lower()
    if content_type and not any(
        mime_type in content_type
        for mime_type in ("text/html", "application/xhtml+xml")
    ):
        raise RuntimeError(
            f"Page returned non-HTML content type {content_type!r}; "
            "previous index preserved."
        )

    title, text, soup = parse_html(response.text)

    # Try browser rendering when the static response is likely an app shell.
    main = soup.find("main") or soup.find(id=re.compile(r"main|content", re.I))
    main_text = main.get_text(" ", strip=True) if main else ""
    render_error = None
    if len(text) < 250 or (main is not None and len(main_text) < 120):
        try:
            rendered_html = render_with_playwright(response.url)
        except Exception as exc:
            render_error = exc
            rendered_html = None
        if rendered_html:
            rendered_title, rendered_text, rendered_soup = parse_html(rendered_html)
            if len(rendered_text) > len(text):
                title = rendered_title or title
                text = rendered_text
                soup = rendered_soup

    if len(text.strip()) < MIN_READABLE_TEXT_CHARS:
        render_detail = (
            f" JavaScript rendering failed: {type(render_error).__name__}: "
            f"{render_error}"
            if render_error
            else ""
        )
        raise RuntimeError(
            "Page returned too little readable text; previous index preserved."
            + render_detail
        ) from render_error

    soup.crawler_response_url = response.url
    return title or url, text, soup


def normalize_web_url(base_url, href):
    if not href:
        return None

    url, _fragment = urldefrag(urljoin(base_url, href.strip()))
    parsed = urlparse(url)

    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None

    # Ignore query strings to avoid indexing tracking/filter variants.
    return urlunparse((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        parsed.path or "/",
        parsed.params,
        "",
        "",
    ))


def extract_page_links(soup, source_url, allowed_hosts=None):
    allowed_hosts = set(allowed_hosts or settings.website_allowed_hosts)
    links = []
    seen = set()
    for anchor in soup.find_all("a", href=True):
        target_url = normalize_web_url(source_url, anchor.get("href"))
        if (
            not target_url
            or target_url.rstrip("/") == source_url.rstrip("/")
            or not _is_crawlable(target_url, allowed_hosts)
        ):
            continue

        label = ""
        for parent in anchor.parents:
            if parent.name in {"body", "main"}:
                break
            headings = parent.find_all(
                ["h1", "h2", "h3", "h4", "h5", "h6"],
                limit=2,
            )
            if len(headings) == 1:
                label = _clean_text(headings[0].get_text(" ", strip=True))
                break
        if not label:
            continue

        identity = (label.casefold(), target_url)
        if identity in seen:
            continue
        seen.add(identity)
        links.append({"label": label, "url": target_url})
    return links


def _is_crawlable(url, allowed_hosts):
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = parsed.path.lower()

    if host not in allowed_hosts:
        return False
    if path.endswith(SKIPPED_EXTENSIONS):
        return False
    if any(part in path for part in SKIPPED_PATH_PARTS):
        return False
    return True


def discover_deep_pages(seed_urls):
    """
    Discover same-domain pages from seed URLs.

    Deep sync is disabled by default to prevent unrelated website pages from
    polluting the chatbot's knowledge base. Enable it explicitly via env var.
    """
    seeds = list(dict.fromkeys(
        normalize_web_url(url, url) for url in seed_urls
        if normalize_web_url(url, url)
    ))
    if not DEEP_SYNC_ENABLED:
        return {f"seed_{i}": url for i, url in enumerate(seeds)}

    allowed_hosts = {
        urlparse(url).hostname.lower().removeprefix("www.")
        for url in seeds if urlparse(url).hostname
    }

    queue = deque((url, 0) for url in seeds)
    queued = set(seeds)
    visited = set()
    discovered = {}

    while queue and len(discovered) < DEEP_SYNC_MAX_PAGES:
        url, depth = queue.popleft()
        if url in visited:
            continue
        visited.add(url)

        if not _is_crawlable(url, allowed_hosts):
            continue
        if not robots_allowed(url):
            continue

        _throttle()
        try:
            response = get_allowed_response(SESSION, url, allowed_hosts, REQUEST_TIMEOUT)
            if response.status_code in (404, 410):
                continue
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
        except Exception as exc:
            print(f"    [Deep crawl skipped {url}: {type(exc).__name__}: {exc}]")
            continue

        static_links = soup.find_all("a", href=True)
        if not static_links:
            try:
                rendered_html = render_with_playwright(response.url)
                if rendered_html:
                    rendered_soup = BeautifulSoup(rendered_html, "html.parser")
                    rendered_links = rendered_soup.find_all("a", href=True)
                    if rendered_links:
                        soup = rendered_soup
            except Exception as exc:
                print(
                    f"    [Rendered deep crawl skipped {url}: "
                    f"{type(exc).__name__}: {exc}]"
                )

        parsed = urlparse(url)
        path_key = parsed.path.strip("/") or "home"
        key = re.sub(r"[^a-zA-Z0-9]+", "_", path_key).strip("_")[:80] or "page"
        if key in discovered and discovered[key] != url:
            key = f"{key}_{len(discovered)}"
        discovered[key] = url

        if depth >= DEEP_SYNC_MAX_DEPTH:
            continue

        for link in soup.find_all("a", href=True):
            next_url = normalize_web_url(response.url, link.get("href"))
            if next_url and next_url not in visited and next_url not in queued:
                if _is_crawlable(next_url, allowed_hosts):
                    queued.add(next_url)
                    queue.append((next_url, depth + 1))

    return discovered


# ---------------------------------------------------------------------------
# SECTION-AWARE CHUNKING
# ---------------------------------------------------------------------------

HEADING_PATTERN = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
SKIP_HEADINGS = {
    "learn more", "view", "live", "get bundle", "contact sales",
    "get started", "join now", "sign up", "buy now",
}
def _is_section_heading(line):
    text = _clean_text(line)
    if not text:
        return False
    match = HEADING_PATTERN.match(line)
    if match:
        return True
    name = text.lower().rstrip(":")
    if name in SKIP_HEADINGS:
        return False
    words = text.split()
    if text.endswith((".", "?", "!")) or len(text) > 60 or len(words) > 6:
        return False
    if text.isupper():
        return False
    if 1 <= len(words) <= 5 and text.istitle():
        return True
    return False


def _split_long_text(text, chunk_size, overlap):
    """Split an oversized section while preferring paragraph/sentence boundaries."""
    text = text.strip()
    if not text:
        return []

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            candidates = [
                text.rfind("\n\n", start, end),
                text.rfind("\n", start, end),
                text.rfind(". ", start, end),
                text.rfind("? ", start, end),
                text.rfind("! ", start, end),
            ]
            boundary = max(candidates)
            if boundary > start + int(chunk_size * 0.55):
                end = boundary + (2 if text[boundary:boundary + 2] in {
                    ". ", "? ", "! "
                } else 1)

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return pieces


def chunk_sections(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Produce dictionaries containing text and section_heading.

    A heading is prepended to its section's content, rather than being split
    away into a different chunk.
    """
    text = re.sub(r"\n{3,}", "\n\n", (text or "")).strip()
    if not text:
        return []

    sections = []
    current_heading = ""
    current_lines = []
    heading_stack = []
    current_hierarchy = "General"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if _is_section_heading(line):
            if current_lines:
                sections.append((
                    current_heading, "\n".join(current_lines).strip(),
                    current_hierarchy,
                ))
            heading_match = HEADING_PATTERN.match(line)
            current_heading = _clean_text(
                heading_match.group(2) if heading_match else line
            )
            level = len(heading_match.group(1)) if heading_match else 3
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, current_heading))
            current_hierarchy = " > ".join(
                name for _level, name in heading_stack[-5:]
            )[:500]
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((
            current_heading, "\n".join(current_lines).strip(),
            current_hierarchy,
        ))

    if not sections:
        sections = [("", text, "General")]

    chunks = []
    for heading, body, hierarchy in sections:
        body = clean_page_text(body)
        if not body:
            continue
        combined = f"{heading}\n{body}".strip() if heading else body
        for piece in _split_long_text(combined, chunk_size, overlap):
            chunks.append({
                "text": piece,
                "section_heading": heading[:200] or "General",
                "section_hierarchy": hierarchy if heading else "General",
                "entity_name": heading[:200] if heading else "",
                "content_type": "card" if heading and len(body.split()) <= 400 else "section",
            })

    return chunks


# Backward-compatible helper for any other code importing chunk_text().
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    return [item["text"] for item in chunk_sections(text, chunk_size, overlap)]


# ---------------------------------------------------------------------------
# EMBEDDINGS / CHROMA
# ---------------------------------------------------------------------------

def embed_documents(texts):
    """Embed batches using the same model and Nomic prefix as test_rag.py."""
    prefix = "search_document: " if getattr(rag, "USE_NOMIC_PREFIX", False) else ""
    vectors = []

    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = [
            prefix + item for item in texts[start:start + EMBED_BATCH_SIZE]
        ]
        result = ollama.embed(model=rag.EMBED_MODEL, input=batch)
        vectors.extend(result.embeddings)

    if len(vectors) != len(texts):
        raise RuntimeError(
            f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}"
        )
    return vectors


def get_collection():
    rag.DB_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(rag.DB_PATH))
    return client.get_or_create_collection(
        name=rag.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def load_hashes():
    try:
        data = json.loads(HASH_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_hashes(hashes):
    HASH_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_path = HASH_FILE.with_suffix(".tmp")
    temp_path.write_text(
        json.dumps(hashes, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_path.replace(HASH_FILE)


def _existing_page(collection, url):
    return collection.get(
        where={"source_url": url},
        include=["metadatas"],
    )


def existing_page_ids(collection, url):
    return _existing_page(collection, url).get("ids") or []


def deduplicate_chunks(chunks):
    unique_chunks = []
    seen_text = set()
    for item in chunks:
        text = clean_page_text(str(item.get("text") or ""))
        normalized = text.casefold()
        if not normalized or normalized in seen_text:
            continue
        seen_text.add(normalized)
        unique_item = dict(item)
        unique_item["text"] = text
        unique_chunks.append(unique_item)
    return unique_chunks


def index_digest(title, chunks, linked_pages):
    payload = [2, rag.EMBED_MODEL, rag.USE_NOMIC_PREFIX, CHUNK_SIZE,
               CHUNK_OVERLAP, title, chunks, linked_pages]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def page_index_matches_hash(collection, url, digest, expected_count):
    result = collection.get(
        where={"source_url": url},
        include=["metadatas"],
    )
    metadatas = result.get("metadatas") or []
    return expected_count > 0 and len(metadatas) == expected_count and all(
        isinstance(metadata, dict)
        and metadata.get("content_hash") == digest
        for metadata in metadatas
    )


def _page_category(url, title):
    """Create a simple, searchable category label from the page URL/title."""
    path = urlparse(url).path.strip("/").lower()
    if path:
        return path.split("/")[-1].replace("-", " ").replace("_", " ")[:100]
    return _clean_text(title)[:100] or "website"


def _page_organization(url, indexed_metadata=()):
    host = rag.page_host(url)
    configured = settings.organization_sources.get(host)
    if configured:
        return rag.canonical_organization_name(configured)
    indexed = {
        rag.canonical_organization_name(meta.get("organization"))
        for meta in indexed_metadata
        if meta and meta.get("organization") and rag.page_host(meta.get("source_url")) == host
    }
    return next(iter(indexed)) if len(indexed) == 1 else host


def replace_page_records(
    collection, url, title, chunks, digest, linked_pages=None
):
    """
    Embed and upsert the new page version before deleting old records.

    If embedding or upsert fails, the old page remains searchable.
    """
    unique_chunks = deduplicate_chunks(chunks)
    if not unique_chunks:
        raise RuntimeError("No text chunks were produced; old index retained.")

    chunks = unique_chunks
    texts = [item["text"] for item in chunks]
    vectors = embed_documents(texts)
    if (
        len(vectors) != len(texts)
        or len(vectors[0]) == 0
        or any(len(vector) != len(vectors[0]) or not all(map(math.isfinite, vector))
               for vector in vectors)
    ):
        raise ValueError("Invalid replacement embeddings.")
    base = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    ids = [f"{base}-{digest[:10]}-{i}" for i in range(len(texts))]
    category = _page_category(url, title)
    existing = _existing_page(collection, url)
    organization = _page_organization(url, existing.get("metadatas") or [])
    synced_at = datetime.now().isoformat(timespec="seconds")
    links_by_label = {}
    for link in linked_pages or []:
        label = re.sub(
            r"[\W_]+", " ", str(link.get("label") or "").casefold()
        ).strip()
        target_url = str(link.get("url") or "").strip()
        if label and target_url:
            links_by_label.setdefault(label, [])
            if target_url not in links_by_label[label]:
                links_by_label[label].append(target_url)

    metadatas = []
    for i, item in enumerate(chunks):
        parsed = urlparse(url)
        heading = str(item.get("section_heading", "General"))[:200]
        heading_key = re.sub(
            r"[\W_]+", " ", heading.casefold()
        ).strip()
        entity_name = str(item.get("entity_name") or heading or "")[:200]
        content_type = str(item.get("content_type") or "section")[:80]
        metadata = {
            "source_url": url,
            "source_domain": (parsed.hostname or "").lower(),
            "page_identity": hashlib.sha1(url.encode("utf-8")).hexdigest()[:16],
            "document_id": base,
            "page_title": str(title)[:250],
            "page_category": category,
            "organization": organization[:250],
            "page_path": urlparse(url).path or "/",
            "section_heading": heading,
            "section_hierarchy": str(item.get("section_hierarchy") or "General")[:500],
            "entity_name": entity_name,
            "entity_type": "section",
            "content_type": content_type,
            "chunk_number": i,
            "chunk_id": ids[i],
            "chunk_type": "text",
            "content_hash": digest,
            "linked_pages": json.dumps(
                [
                    {"label": heading, "url": target_url}
                    for target_url in links_by_label.get(heading_key, [])
                ],
                ensure_ascii=True,
            ),
            "synced_at": synced_at,
        }
        if category in {"product", "products", "catalog", "catalogue"} and content_type in {"card", "product"}:
            metadata["product_name"] = entity_name
        metadatas.append(metadata)

    old_ids = existing.get("ids") or []
    new_id_set = set(ids)
    ids_to_delete = [item for item in old_ids if item not in new_id_set]
    previous = None
    if ids_to_delete:
        previous = collection.get(
            ids=ids_to_delete, include=["documents", "embeddings", "metadatas"],
        )

    # Upsert first: old records are not deleted if this operation fails.
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas,
    )

    if ids_to_delete:
        try:
            collection.delete(ids=ids_to_delete)
        except Exception:
            collection.upsert(
                ids=previous["ids"],
                documents=previous["documents"],
                embeddings=previous["embeddings"],
                metadatas=previous["metadatas"],
            )
            staged_ids = [item for item in ids if item not in old_ids]
            if staged_ids:
                collection.delete(ids=staged_ids)
            raise


def remove_page(collection, url):
    ids = existing_page_ids(collection, url)
    if ids:
        collection.delete(ids=ids)
    return len(ids)


# ---------------------------------------------------------------------------
# SYNC
# ---------------------------------------------------------------------------

def sync_page(collection, key, url, hashes, force=False):
    page = fetch_page(url)

    if page is None:
        raise RuntimeError(
            "Page fetch returned no content; previous index preserved."
        )

    title, text, soup = page
    linked_pages = extract_page_links(soup, getattr(soup, "crawler_response_url", None) or url)
    text = clean_page_text(text)
    if len(text) < MIN_READABLE_TEXT_CHARS:
        raise RuntimeError(
            "Page returned too little readable text; previous index preserved."
        )
    chunks = deduplicate_chunks(chunk_sections(text))
    digest = index_digest(title, chunks, linked_pages)

    if (
        not force
        and hashes.get(url) == digest
        and page_index_matches_hash(collection, url, digest, len(chunks))
    ):
        return "unchanged"

    replace_page_records(
        collection, url, title, chunks, digest, linked_pages=linked_pages
    )
    hashes[url] = digest
    return f"updated ({len(chunks)} chunks)"


def write_index_stamp():
    rag.STAMP_FILE.parent.mkdir(parents=True, exist_ok=True)
    rag.STAMP_FILE.write_text(
        datetime.now().isoformat(timespec="microseconds"), encoding="utf-8",
    )


def sync_all(force=False):
    """Sync configured pages. Failed pages retain their previous index."""
    with SYNC_LOCK:
        LAST_SYNC["running"] = True
        LAST_SYNC["last_started"] = datetime.now().isoformat(timespec="seconds")
        LAST_SYNC["last_error"] = None
        try:
            collection = get_collection()
            hashes = load_hashes()
            report = {}
            changed = False
            failures = []

            # Always sync explicitly configured pages first.
            pages = dict(settings.pages)

            if DEEP_SYNC_ENABLED:
                try:
                    discovered = discover_deep_pages(list(settings.pages.values()))
                    for key, url in discovered.items():
                        if url not in pages.values():
                            unique_key = key
                            while unique_key in pages:
                                unique_key += "_discovered"
                            pages[unique_key] = url
                except Exception as exc:
                    # A temporary crawl failure must not prevent configured
                    # URLs from refreshing or erase their existing index.
                    report["deep_discovery"] = (
                        f"FAILED - {type(exc).__name__}: {exc}"
                    )
                    failures.append("deep_discovery")

            for key, url in pages.items():
                try:
                    try:
                        status = sync_page(collection, key, url, hashes, force)
                    except PageGone:
                        removed = remove_page(collection, url)
                        previous_hash = hashes.pop(url, None)
                        status = f"removed ({removed} chunks)"
                        changed = changed or removed > 0 or previous_hash is not None
                    report[key] = status
                    if status.startswith("updated"):
                        changed = True
                except Exception as exc:
                    report[key] = f"FAILED - {type(exc).__name__}: {exc}"
                    failures.append(key)

            if changed:
                try:
                    write_index_stamp()
                except OSError as exc:
                    report["cache_stamp"] = f"FAILED - {type(exc).__name__}: {exc}"
                    failures.append("cache_stamp")

            # Retain previous digests if publishing the cache stamp failed so the next run retries.
            if "cache_stamp" not in failures:
                try:
                    save_hashes(hashes)
                except OSError as exc:
                    report["page_hashes"] = f"FAILED - {type(exc).__name__}: {exc}"
                    failures.append("page_hashes")

            LAST_SYNC.update({
                "last_report": report,
                "last_failures": failures,
                "changed": changed,
            })
            return report, failures
        except Exception as exc:
            LAST_SYNC["last_error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            LAST_SYNC["running"] = False
            LAST_SYNC["last_finished"] = datetime.now().isoformat(timespec="seconds")


def print_report(report, failures):
    print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] Website sync report")
    print("-" * 76)
    for key, status in report.items():
        print(f"{key:24s} {status}")
    print("-" * 76)

    if failures:
        print(
            f"Sync completed with errors on {len(failures)} page(s): "
            + ", ".join(failures)
        )
    else:
        print("Sync completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Synchronize Timely Health / Iryax website pages into ChromaDB."
        )
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-embed every configured page.",
    )
    parser.add_argument(
        "--watch",
        type=int,
        metavar="MINUTES",
        help="Repeat sync every N minutes (terminal must remain open).",
    )
    args = parser.parse_args()

    if args.watch is not None and args.watch < 1:
        parser.error("--watch must be at least 1 minute.")

    while True:
        failed = True
        try:
            report, failures = sync_all(force=args.force)
            failed = bool(failures)
            print_report(report, failures)
        except Exception as exc:
            print(f"\nSync could not start: {type(exc).__name__}: {exc}")

        if not args.watch:
            return int(failed)

        # Only the first cycle honors --force.
        args.force = False
        print(
            f"\nNext sync in {args.watch} minute(s). "
            "Press Ctrl+C to stop."
        )
        try:
            time.sleep(args.watch * 60)
        except KeyboardInterrupt:
            print("\nWebsite sync stopped.")
            break


if __name__ == "__main__":
    raise SystemExit(main())
