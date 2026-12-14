"""Day 2: triage(title, body) -> category, priority, reason, component.
Validate with Pydantic, retry once, then hand the ticket to a human. Similar tickets come later."""
from pydantic import ValidationError

import llm_client
from triage_models import TriageResult

SYSTEM = """You triage support tickets for an internal banking platform. Reply with ONLY one JSON object:
{"category": ..., "priority": ..., "priority_reason": ..., "component": ...}

category (pick one): bug, access_request, data_fix, question
component (pick one): auth, payments, reports, notifications, mobile_app, data_pipeline, admin_portal
priority_reason: one short sentence (under 150 characters).

Priority rules:
P1: customers' money or data at risk (including one customer seeing another's data), or a full outage
    or many people blocked with no workaround.
P2: an important feature is broken for many people, or finance or month-end work is affected;
    the workaround is manual or painful.
P3: one person or a small group is affected, or a workaround exists. Routine access and data requests are P3.
P4: cosmetic problems, and every question.

Extra rules:
- Component is where the problem is SEEN by the user, not your guess about the hidden cause.
- A question is always P4. An access_request or data_fix is P3 unless it blocks a deadline."""


def extract_json(text: str) -> str:
    """Models often wrap JSON in words or code fences. Keep from the first { to the last }."""
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


def needs_human() -> dict:
    return {"category": None, "priority": None, "priority_reason": None, "component": None,
            "similar": [], "needs_human": True}


def triage(title: str, body: str, chat=llm_client.chat) -> dict:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Title: {title}\nBody: {body}"}]
    for attempt in (1, 2):                                  # first try + ONE retry
        reply = chat(messages)
        content = reply.get("content", "")
        try:
            result = TriageResult.model_validate_json(extract_json(content))
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'answer'}: {e['msg']}"
                                 for e in exc.errors())
            messages += [{"role": "assistant", "content": content},
                         {"role": "user", "content": f"Your answer was invalid ({problems}). "
                                                      "Reply again with ONLY the JSON object."}]
            continue
        return {**result.model_dump(), "similar": [], "needs_human": False}
    return needs_human()                                    # failed twice: a person looks at it
