"""Day 3: how similar are the real duplicates, and how similar is everything else?
Run:  python measure_threshold.py      (one embedding call for all tickets)
Use the numbers it prints to choose MIN_SIMILARITY in similar.py.
"""
from itertools import combinations

from similar import cosine, get_index, groups_of, load_tickets

# Pairs I picked by hand because they are clearly about different things.
UNRELATED = [("T-001", "T-015"), ("T-004", "T-011"), ("T-013", "T-024"),
             ("T-014", "T-023"), ("T-009", "T-025"), ("T-019", "T-006")]


def main() -> None:
    tickets = load_tickets()
    vec = {t["id"]: t["vec"] for t in get_index()}
    title = {t["id"]: t["title"] for t in tickets}
    groups = groups_of(tickets)

    def pairs(ids):
        return sorted(((round(cosine(vec[a], vec[b]), 3), a, b) for a, b in ids))

    dup_pairs = [(t["id"], t["duplicate_of"]) for t in tickets if t["duplicate_of"]]
    dups = pairs(dup_pairs)
    clear = pairs(UNRELATED)[::-1]
    others = pairs([(a, b) for a, b in combinations(vec, 2) if b not in groups[a]])[::-1]

    print(f"NEAR-DUPLICATE PAIRS ({len(dups)}), lowest first:")
    for s, a, b in dups:
        print(f"  {s:.3f}  {a} ~ {b}  | {title[a][:34]} / {title[b][:34]}")
    print(f"\nCLEARLY UNRELATED PAIRS I chose ({len(clear)}), highest first:")
    for s, a, b in clear:
        print(f"  {s:.3f}  {a} ~ {b}  | {title[a][:34]} / {title[b][:34]}")
    print("\nHIGHEST-SCORING PAIRS THAT ARE NOT DUPLICATES (the hard cases):")
    for s, a, b in others[:8]:
        print(f"  {s:.3f}  {a} ~ {b}  | {title[a][:34]} / {title[b][:34]}")

    low_dup, high_clear, high_any = dups[0][0], clear[0][0], others[0][0]
    print(f"\nlowest duplicate {low_dup:.3f} | highest hand-picked unrelated {high_clear:.3f} "
          f"| highest non-duplicate of ALL {len(others)} pairs {high_any:.3f}")
    if low_dup > high_any:
        print(f"Clean gap. A threshold between {high_any:.3f} and {low_dup:.3f} separates them, "
              f"for example {(low_dup + high_any) / 2:.2f}.")
    else:
        print("No clean gap: some non-duplicates score as high as real duplicates. "
              "Pick by the sweep below and say which mistake you prefer.")

    print("\nSWEEP: what each threshold would do")
    print("  threshold | duplicate pairs kept | non-duplicate pairs wrongly kept")
    for step in range(50, 100, 5):
        th = step / 100
        kept = sum(s >= th for s, _, _ in dups)
        wrong = sum(s >= th for s, _, _ in others)
        print(f"  {th:.2f}      | {kept}/{len(dups)}                  | {wrong}/{len(others)}")


if __name__ == "__main__":
    main()
