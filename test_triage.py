"""Day 2: tests with a fake model, so they run in a second.  Run:  python test_triage.py"""
import json

from fastapi.testclient import TestClient
from pydantic import ValidationError

import triage as service
import triage_app
from llm_client import LLMError
from triage_models import TriageResult

GOOD = {"category": "bug", "priority": "P1", "priority_reason": "All staff cannot log in.", "component": "auth"}


def fake_chat(*replies):
    """Returns a chat() that gives the replies one by one, and counts the calls."""
    calls = []
    def chat(messages, tools=None):
        calls.append(messages)
        return {"role": "assistant", "content": replies[len(calls) - 1]}
    chat.calls = calls
    return chat


def test_valid_answer_passes():
    assert TriageResult(**GOOD).priority == "P1"


def test_invalid_answer_lists_every_problem_at_once():
    bad = {"category": "problem", "priority": "P9", "priority_reason": "", "component": "billing"}
    try:
        TriageResult(**bad)
        assert False, "should have raised"
    except ValidationError as exc:
        assert len(exc.errors()) == 4


def test_extra_field_rejected():
    try:
        TriageResult(**GOOD, severity="high")
        assert False, "should have raised"
    except ValidationError:
        pass


def test_triage_ok_in_one_call():
    chat = fake_chat(json.dumps(GOOD))
    out = service.triage("Login 500", "nobody can log in", chat=chat)
    assert out["needs_human"] is False and out["category"] == "bug" and out["similar"] == []
    assert len(chat.calls) == 1


def test_json_inside_code_fence_is_accepted():
    chat = fake_chat("Here you go:\n```json\n" + json.dumps(GOOD) + "\n```")
    assert service.triage("t", "b", chat=chat)["needs_human"] is False


def test_retry_once_then_ok():
    chat = fake_chat("sorry, I think it is a bug", json.dumps(GOOD))
    out = service.triage("t", "b", chat=chat)
    assert out["needs_human"] is False and len(chat.calls) == 2


def test_two_failures_go_to_a_human():
    chat = fake_chat("not json", json.dumps({**GOOD, "priority": "P7"}))
    out = service.triage("t", "b", chat=chat)
    assert out["needs_human"] is True and out["category"] is None and len(chat.calls) == 2


client = TestClient(triage_app.app)
triage_app.find_similar = lambda title, body: []     # no embedding model in these tests


def test_endpoint_ok():
    triage_app.run_triage = lambda title, body: {**GOOD, "similar": [], "needs_human": False}
    r = client.post("/triage", json={"title": "Login 500", "body": "nobody can log in"})
    assert r.status_code == 200 and r.json()["priority"] == "P1"


def test_endpoint_rejects_extra_field_and_empty_title():
    assert client.post("/triage", json={"title": "x", "body": "y", "customer": "C1"}).status_code == 422
    assert client.post("/triage", json={"title": "", "body": "y"}).status_code == 422


def test_endpoint_model_down_gives_503():
    def broken(title, body):
        raise LLMError("down")
    triage_app.run_triage = broken
    assert client.post("/triage", json={"title": "x", "body": "y"}).status_code == 503


def test_endpoint_returns_similar_tickets():
    triage_app.run_triage = lambda title, body: {**GOOD, "similar": [], "needs_human": False}
    triage_app.find_similar = lambda title, body: [{"ticket_id": "T-003", "title": "NEFT stuck", "score": 0.91}]
    r = client.post("/triage", json={"title": "x", "body": "y"})
    assert r.status_code == 200 and r.json()["similar"][0]["ticket_id"] == "T-003"
    triage_app.find_similar = lambda title, body: []


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
