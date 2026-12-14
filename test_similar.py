"""Day 3: tests for the similar-ticket search, with hand-made vectors.  Run:  python test_similar.py"""
import similar

INDEX = [{"id": "A", "title": "same", "vec": [1.0, 2.0]},
         {"id": "B", "title": "close", "vec": [1.0, 1.0]},
         {"id": "C", "title": "far", "vec": [-1.0, 0.0]},
         {"id": "D", "title": "same direction", "vec": [2.0, 4.0]}]


def test_cosine_known_values():
    assert abs(similar.cosine([1, 2], [2, 4]) - 1.0) < 1e-9          # same direction
    assert abs(similar.cosine([1, 0], [0, 1])) < 1e-9                # unrelated
    assert abs(similar.cosine([1, 2], [1, 1]) - 0.9487) < 1e-3       # uses the length of b, not of a


def test_cosine_edge_cases():
    assert similar.cosine([0, 0], [1, 2]) == 0.0
    try:
        similar.cosine([1, 2], [1])
        assert False, "should have raised"
    except ValueError:
        pass


def test_best_first_and_k():
    out = similar.top_matches([1.0, 2.0], INDEX, k=2, min_score=0.5)
    assert [m["ticket_id"] for m in out] == ["A", "D", "B"][:2] and out[0]["score"] >= out[1]["score"]


def test_threshold_keeps_weak_matches_out():
    assert [m["ticket_id"] for m in similar.top_matches([1.0, 2.0], INDEX, k=5, min_score=0.99)] == ["A", "D"]
    assert similar.top_matches([1.0, 2.0], INDEX, min_score=1.01) == []


def test_score_equal_to_the_minimum_is_kept():
    assert similar.top_matches([1.0, 0.0], [{"id": "X", "title": "t", "vec": [1.0, 0.0]}], min_score=1.0)


def test_ticket_does_not_match_itself():
    ids = [m["ticket_id"] for m in similar.top_matches([1.0, 2.0], INDEX, skip_id="A", min_score=0.5)]
    assert "A" not in ids and "D" in ids


def test_find_similar_embeds_with_the_same_prefix():
    seen = []
    similar._embed = lambda texts: (seen.extend(texts), [[1.0, 2.0]])[1]
    similar._index = INDEX
    similar.find_similar("title", "body", min_score=0.5)
    assert all(t.startswith(similar.PREFIX) for t in seen) and seen[0].endswith("title. body")


def test_groups_of():
    g = similar.groups_of([{"id": "T-1", "duplicate_of": None}, {"id": "T-2", "duplicate_of": "T-1"},
                           {"id": "T-3", "duplicate_of": None}])
    assert g["T-1"] == {"T-1", "T-2"} and g["T-2"] == {"T-1", "T-2"} and g["T-3"] == {"T-3"}


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
