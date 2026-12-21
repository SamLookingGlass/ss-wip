# SnapShare Support Investigation Assistant

A read-only CLI agent that investigates one album-access ticket (`u-104` / `album-42`).
The model proposes each step and writes the report. Python checks every step, runs the tools and keeps the evidence. Tool responses are local stubs. LLM calls are real.

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create `.env` with `OPENAI_API_KEY=your-openai-key`, then:

```powershell
.\.venv\Scripts\python.exe main.py
```

The agent prints the evidence and decision at each step, asks which device showed the error, and ends with the `SupportReport`. Type one reply and press Enter:

| Command | Reply | What should happen |
|---|---|---|
| `main.py` | `Chrome on my laptop.` | Checks the desktop session. Identity differs: likely account mismatch. |
| `main.py` | `It happened in the iPhone app.` | Checks the iPhone session. It is expired: likely session expiry. |
| `main.py` | `I'm not sure.` | Does not guess a device. Inconclusive, and names what is missing. |
| `main.py --fixture valid_desktop` | `Desktop.` | Same reply, but the session is fine. Inconclusive. |
| `main.py --scenario revoked_member` | none | Membership was removed. Concludes without a question. |

Tests use a scripted model and need no API key:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Model and step limit are in `config.json`. `gpt-6-luna` needs `reasoning_effort` set to `none` for tool calls.

## Architecture

| File | Responsibility |
|---|---|
| `agent.py` | The loop, the checks on each action, and the report. |
| `tools.py` | Four read-only stub tools, and the parser that maps a reply to a device. |
| `schemas.py` | Pydantic models: `Action`, `Evidence`, `SupportReport`, `InvestigationState`. |
| `data/case.json` | Stub data and the help articles that define the product rules. |

Each step, the model calls one tool, `propose_action`, with a reason, evidence IDs, and one of three kinds:

- **`CALL_TOOL`**: Python takes the user and album from the ticket, refuses unknown or repeated calls, and stores the result as `E1`, `E2`, … with a one-line limit.
- **`ASK_CUSTOMER`**: allowed once. Python saves a provisional report, reads the real reply, and records it as evidence. The reply decides which session can be checked.
- **`FINALISE`**: refused while a required check is missing. If account, invitation and membership are all in order, the failed device must be asked about and its session checked.

The loop stops after 12 steps. A rejected action still uses a step. The final report is validated, repaired once if invalid, and otherwise built from the recorded evidence. Python forces `inconclusive` if the device is unknown, its session was not checked or is unavailable, or the steps ran out.

## Assumptions

- `u-104` is the invited account. Membership describes that account, not the session that failed.
- The denial is logged without a device. The desktop sign-in that morning is a clue, not a cause.
- The brief's three tools cannot see which session failed, so I added `get_session_details`. It returns two flags, never another account ID or a token.
- The customer's reply is a statement that guides the next check, not proof.

## Tradeoffs

- **Plain Python, not LangGraph.** One loop and one question are easy to read and change live. I would switch for durable resume, human approval or parallel branches.
- **Python never picks the cause.** It only blocks a conclusion that skipped a check. Mapping flags to causes in code would leave the model nothing to do.
- **Keyword device parser.** Predictable and testable, but it misses "not my laptop, the iPhone app".
- **Word-overlap article search.** Enough for five articles. A larger set would justify BM25 or embeddings.
- **No persistence or chat UI.** The brief requires neither.

## SupportReport

- `findings` cite evidence IDs and say whether each is verified, inferred, contradicted or unresolved.
- `conflicting_evidence` keeps the membership-versus-denial conflict visible.
- `most_likely_cause` may be null, and must be null when the status is `inconclusive`.
- `confidence` is low, medium or high. This evidence cannot support a percentage.
- `follow_up_question` and `customer_reply` are copied from the case, not from model memory.
- `what_changed` records what the reply and the later check altered.
- `draft_customer_response` is never sent, and may not contain evidence IDs or another account ID.

## Results and known limits

Live runs on 20 Dec 2026 with `gpt-6-luna`: each case above ran five times, and 25 of 25 matched the expected status, device and cause.

- Device parsing is keyword-based. A prompt-injection reply can still name a device by accident, but the lookup stays on the ticket's account.
- Session flags are a snapshot taken after the denial, so a cause stays "likely".
- When Python forces `inconclusive`, it clears the cause but does not rewrite the customer draft. Support reviews every draft.
