# Ticket triage service (learning project)

Fictional data only. No office data.

## What it does
`POST /triage` reads a new support ticket (`title`, `body`) and returns:
- `category`: bug, access_request, data_fix or question
- `priority`: P1 to P4, with a one-line `priority_reason`
- `component`: auth, payments, reports, notifications, mobile_app, data_pipeline or admin_portal
- `similar`: up to 3 past tickets that look like the same problem, so duplicates are spotted
- `needs_human`: true when the model could not give a valid answer

## Design choices and why
- **Model answers are checked by Pydantic.** Each label is a fixed choice (`Literal`). If the answer is invalid, I retry once and tell the model what was wrong. If it fails twice, the ticket is flagged `needs_human` and no label is guessed. (In one experiment this caught two tickets where the model wrote an invalid category.)
- **Similar tickets come from embeddings, not from the model.** Every stored ticket is embedded once. A new ticket is embedded with the same model and the same prefix, and compared with cosine similarity.
- **A minimum score of 0.85.** A match below it is never returned. Showing nothing is better than showing a wrong "duplicate". I chose the value from measured scores (below), not by guessing.
- **A ticket never matches itself** (`skip_id`), so the eval is fair.
- **Labels are decided by written rules** (the priority table in `triage.py`). Component means where the user *sees* the problem.
- **The model has no tools.** It can only return four labels. Ticket text is untrusted, so the worst a malicious ticket can do is get a wrong label, and validation limits labels to the allowed values.

## How to run
```
uvicorn triage_app:app --reload     # then open /docs
python test_triage.py               # 11 tests, fake model
python test_similar.py              # 8 tests, fake vectors
python measure_threshold.py         # duplicate and unrelated scores
python eval_triage.py               # label accuracy + duplicate check (slow on CPU)
python eval_triage.py dups          # duplicate check only (fast)
```

## Eval numbers
Golden set: 15 tickets, labels fixed by me before any run. Local model (llama3.2 on CPU, temperature 0, fixed seed).

| Run | category | priority | component | priority within one level | sent to a human |
|---|---|---|---|---|---|
| Baseline (original prompt) | 93% | 93% | 73% | 100% | 0 |
| Login rule v1 ("login problems are auth") | 67% | 80% | 73% | 87% | 2 |
| Login rule v2 (names the component field) | 67% | 87% | 67% | 100% | 0 |
| Original prompt again (repeat) | 93% | 93% | 73% | 100% | 0 |

The repeat run matched the baseline exactly, so the runs are repeatable and the drops were caused by the added rule.

### The login rule experiment
T-001 and T-016 got component `admin_portal` instead of `auth`, because the ticket names the admin portal. I tried to fix it with a rule in the prompt.
- **v1** said login problems "are auth". The model wrote `auth` in the *category* field, which is invalid. Both tickets failed validation twice and went to `needs_human`. The retry did not help, because the model repeated the same answer.
- **v2** named the component field. The format was fixed, but the model still ignored the rule (component stayed `admin_portal`). Both tickets also became `access_request` (the words "sign in" may have pulled it that way, which I did not test). Answers changed on tickets that have nothing to do with login (T-002, T-005, T-012, T-013, T-022).
- **Decision:** I removed the rule and kept the original prompt. A small local model reacted unpredictably to prompt additions. T-001 and T-016 stay as known misses. Not tried: worked examples in the prompt, and a larger hosted model.

### Wrong answers in the baseline (6 wrong fields on 5 tickets)
- **T-001, T-016 component** (expected `auth`, got `admin_portal`): the ticket names the admin portal, and the model picked it. Known miss (see experiment above).
- **T-005 component** (expected `payments`, got `data_pipeline`): the record is wrong in storage, which sounds like data. I labelled by where the user sees the failure. Both views are defensible. Debatable label.
- **T-018 component** (expected `notifications`, got `mobile_app`): the ticket says "Android", and the alert shows in the phone app. Debatable label.
- **T-011 category** (expected `bug`, got `question`): a typo report was called a question. Model weakness. I did not test why.
- **T-018 priority** (expected P3, got P2): one level too high. Model weakness.

## Finding duplicates
Scores are cosine similarity between ticket embeddings (`nomic-embed-text`, local).

| Group | Scores |
|---|---|
| 5 real near-duplicate pairs | 0.878 (T-016~T-001), 0.884 (T-018~T-006), 0.892 (T-012~T-010), 0.912 (T-017~T-002), 0.918 (T-007~T-003) |
| 6 clearly unrelated pairs I chose | 0.615, 0.593, 0.589, 0.553, 0.538, 0.493 |
| Highest of all 295 non-duplicate pairs | 0.827 (T-008~T-024) |

**Threshold: 0.85**, the middle of the gap between 0.827 and 0.878. In the sweep, 0.85 keeps 5/5 duplicates and lets through 0/295 wrong pairs. 0.80 lets one wrong pair through, and 0.90 loses 3 of 5 real duplicates.

**Duplicate check** (top 3, minimum score 0.85): the real duplicate is in the top 3 for 5/5 tickets by ranking alone and 5/5 after the threshold. 0 of 25 tickets got an unrelated ticket back.

Hard cases (high score, not duplicates): "Add me to the approvers group" vs "Where can I see who approved a refund?" (0.827); a report-totals bug vs a question about the report time zone (0.786 and 0.762); two similar access requests (0.764, 0.758). Embeddings capture what a ticket is *about*, not whether it is the *same request*.

## Honest limits
- **Small data.** 25 tickets, 5 of them near-duplicates, all written by me. One golden ticket moves a score by about 7 points, so small differences mean nothing.
- **My labels are opinions.** Several are debatable (for example the component of a data fix). The model can be "wrong" where I was inconsistent.
- **The threshold is tuned on the same 5 pairs I test on**, so the duplicate result is optimistic. The gap is narrow (about 0.03 each side of 0.85). It must be checked on new duplicates, and measured again if the embedding model changes.
- **The model is small and local.** It ignored a prompt rule and got other answers wrong when the prompt changed. A hosted model may behave differently, and the live service may not use the same model as my tests.
- **Known misses stay missed:** T-001 and T-016 component, T-011 category.
- **The stored tickets are fixed.** New tickets are not added to the index, and the index is built when the service first needs it, which costs one embedding call.
- **Not tested:** prompt injection inside ticket text, very long tickets, non-English tickets, the hosted embedding model.
