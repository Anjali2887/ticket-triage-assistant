import json

import llm_client
import triage

tickets = json.load(open("tickets.json", encoding="utf-8"))
for tid in ("T-001", "T-016"):
    t = next(x for x in tickets if x["id"] == tid)

    def chat(messages, tools=None):
        reply = llm_client.chat(messages, tools)
        print(f"{tid} MODEL SAID:", repr(reply.get("content")))
        return reply

    print(triage.triage(t["title"], t["body"], chat=chat), "\n")