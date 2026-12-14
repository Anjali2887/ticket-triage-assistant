"""Day 3: find similar past tickets with embeddings. A minimum score keeps weak matches out."""
import json
import math

import llm_client

PREFIX = "search_document: "   # nomic-embed-text wants a prefix. Same one for stored tickets and new ones.
MIN_SIMILARITY = 0.85          # PLACEHOLDER: replace with the number you measure (measure_threshold.py)
TICKETS_PATH = "tickets.json"

_index = None                  # built once per process: [{"id", "title", "vec"}, ...]


def load_tickets(path: str = TICKETS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _embed(texts: list[str]) -> list[list[float]]:
    return llm_client.embed(texts)


def ticket_text(title: str, body: str) -> str:
    return f"{PREFIX}{title}. {body}"


def cosine(a: list[float], b: list[float]) -> float:
    """1.0 = same direction (same meaning). Always between -1 and 1."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def get_index() -> list[dict]:
    """Embed every stored ticket (one call) the first time, then reuse it."""
    global _index
    if _index is None:
        tickets = load_tickets()
        vectors = _embed([ticket_text(t["title"], t["body"]) for t in tickets])
        _index = [{"id": t["id"], "title": t["title"], "vec": v} for t, v in zip(tickets, vectors)]
    return _index


def top_matches(vec: list[float], index: list[dict], skip_id: str | None = None,
                k: int = 3, min_score: float | None = None) -> list[dict]:
    """Best k stored tickets with score >= min_score, best first. Nothing weak is ever returned."""
    floor = MIN_SIMILARITY if min_score is None else min_score
    found = []
    for t in index:
        if t["id"] == skip_id:                      # a ticket must not match itself
            continue
        score = cosine(vec, t["vec"])
        if score >= floor:
            found.append({"ticket_id": t["id"], "title": t["title"], "score": round(score, 3)})
    found.sort(key=lambda m: m["score"], reverse=True)
    return found[:k]


def find_similar(title: str, body: str, skip_id: str | None = None,
                 k: int = 3, min_score: float | None = None) -> list[dict]:
    query_vec = _embed([ticket_text(title, body)])[0]
    return top_matches(query_vec, get_index(), skip_id, k, min_score)


def groups_of(tickets: list[dict]) -> dict[str, set]:
    """id -> the set of tickets that are the same problem (an original and its duplicates)."""
    root = {t["id"]: t["duplicate_of"] or t["id"] for t in tickets}
    members: dict[str, set] = {}
    for tid, r in root.items():
        members.setdefault(r, set()).add(tid)
    return {tid: members[r] for tid, r in root.items()}
