"""Accuracy per field on the golden set, every wrong answer, and the duplicate check.
Run:  python eval_triage.py         (slow on CPU: one model call per golden ticket)
      python eval_triage.py dups    (only the duplicate check: embeddings only, fast)
"""
import json
import sys

from similar import MIN_SIMILARITY, get_index, groups_of, load_tickets, top_matches
from triage import triage

FIELDS = ("category", "priority", "component")


def load_golden(path: str = "tickets.json") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [t for t in json.load(f) if t.get("golden")]


def run_all(golden: list[dict], run=triage) -> list[dict]:
    rows = []
    for t in golden:
        got = run(t["title"], t["body"])
        rows.append({"id": t["id"], "title": t["title"], "needs_human": got["needs_human"],
                     "expected": {f: t[f] for f in FIELDS}, "got": {f: got[f] for f in FIELDS}})
    return rows


def score(rows: list[dict]) -> dict:
    """A needs_human answer has no labels (None), so it counts as wrong for every field."""
    n = len(rows)
    accuracy = {f: sum(r["got"][f] == r["expected"][f] for r in rows) / n for f in FIELDS}
    near = sum(r["got"]["priority"] is not None
               and abs(int(r["got"]["priority"][1]) - int(r["expected"]["priority"][1])) <= 1
               for r in rows) / n
    wrong = [(r["id"], f, r["expected"][f], r["got"][f], r["title"])
             for r in rows for f in FIELDS if r["got"][f] != r["expected"][f]]
    return {"n": n, "accuracy": accuracy, "priority_within_one": near,
            "needs_human": sum(r["needs_human"] for r in rows), "wrong": wrong}


def duplicate_eval(k: int = 3) -> dict:
    """Did the real duplicate appear in the top k? Uses embeddings only, no labelling model."""
    tickets = load_tickets()
    index = get_index()
    vec = {t["id"]: t["vec"] for t in index}
    groups = groups_of(tickets)
    with_dup = [t for t in tickets if t["duplicate_of"]]
    ranked = returned = 0
    missed = []
    for t in with_dup:
        by_rank = [m["ticket_id"] for m in top_matches(vec[t["id"]], index, t["id"], k, min_score=-1.0)]
        by_threshold = [m["ticket_id"] for m in top_matches(vec[t["id"]], index, t["id"], k)]
        ranked += t["duplicate_of"] in by_rank
        returned += t["duplicate_of"] in by_threshold
        if t["duplicate_of"] not in by_threshold:
            missed.append((t["id"], t["duplicate_of"], by_threshold))
    false_alarms = [(t["id"], m["ticket_id"], m["score"]) for t in tickets
                    for m in top_matches(vec[t["id"]], index, t["id"], k)
                    if m["ticket_id"] not in groups[t["id"]]]
    return {"n_dup": len(with_dup), "ranked": ranked, "returned": returned, "missed": missed,
            "false_alarms": false_alarms, "n_tickets": len(tickets)}


def print_duplicate_eval() -> None:
    d = duplicate_eval()
    print(f"\nDuplicate check (top 3, minimum score {MIN_SIMILARITY}), {d['n_dup']} tickets with a known duplicate:")
    print(f"  real duplicate in the top 3, ranking only (no threshold): {d['ranked']}/{d['n_dup']}")
    print(f"  real duplicate returned after the threshold:              {d['returned']}/{d['n_dup']}")
    for tid, real, got in d["missed"]:
        print(f"    missed: {tid} should find {real}, got {got}")
    print(f"  unrelated tickets returned: {len(d['false_alarms'])} (over {d['n_tickets']} tickets)")
    for tid, other, score in d["false_alarms"][:6]:
        print(f"    {tid} also returned {other} (score {score})")


if __name__ == "__main__":
    if "dups" not in sys.argv:
        result = score(run_all(load_golden()))
        print(f"Golden set: {result['n']} tickets")
        for f in FIELDS:
            print(f"  {f:9} accuracy {result['accuracy'][f]:.0%}")
        print(f"  priority within one level: {result['priority_within_one']:.0%}")
        print(f"  sent to a human (needs_human): {result['needs_human']}")
        print(f"\nWrong answers ({len(result['wrong'])}) - write one line on WHY for each in your README:")
        for ticket_id, field, expected, got, title in result["wrong"]:
            print(f"  {ticket_id} {field:9} expected {expected!s:14} got {got!s:14} | {title[:45]}")
    print_duplicate_eval()
