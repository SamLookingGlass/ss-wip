"""Bounded investigation loop.

The model proposes one action. Python checks it, runs it, and records evidence.
The model reads the evidence and writes the diagnosis. Python only refuses a
conclusion that skipped a required check.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from schemas import Action, Evidence, InvestigationState, SupportReport
from tools import ALLOWED_TOOLS, EVIDENCE_LIMITS, CaseTools, device_from_reply

CONFIG = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8"))

SYSTEM_PROMPT = """You are a support investigation assistant for SnapShare, a photo-sharing app.
Investigate the ticket with propose_action. Python will run allowed tools and return evidence IDs.

Rules:
- Ground every claim in evidence IDs already recorded. Do not invent IDs.
- Look for conflicting evidence. Say what is supported and what is still uncertain.
- Call tools before concluding. Membership alone does not explain a denied request.
- If the failed device is still unknown, ask one focused question with ASK_CUSTOMER.
  Ask for the exact device, with examples: iPhone, Android phone, iPad, Windows laptop or Mac.
  "My phone" or a browser name alone does not identify one.
- After a reply that names a device, call get_session_details for that device before FINALISE.
- If the reply does not name a device, do not guess one. FINALISE as inconclusive.
- If membership was removed, you may FINALISE without asking.
- Never change access and never send a response. You only draft one.
- public_reason must cite the evidence and the limit of that evidence.
"""

PROPOSE_TOOL = {
    "type": "function",
    "function": {
        "name": "propose_action",
        "description": "Propose the next investigation action. Python validates it before acting.",
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["CALL_TOOL", "ASK_CUSTOMER", "FINALISE"],
                },
                "public_reason": {"type": "string"},
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
                "tool_name": {"type": "string", "enum": list(ALLOWED_TOOLS)},
                "arguments": {"type": "object"},
                "question": {"type": "string"},
            },
            "required": ["kind", "public_reason", "evidence_ids"],
        },
    },
}


class InvestigationAgent:
    def __init__(
        self,
        tools: CaseTools,
        client,
        model: str = CONFIG["model"],
        ask: Callable[[str], str] = input,
        log: Callable[[str], None] = print,
        max_steps: int = CONFIG["max_steps"],
    ):
        self.tools = tools
        self.client = client
        self.model = model
        self.ask = ask
        self.log = log
        self.max_steps = max_steps
        self.state = InvestigationState(ticket=tools.ticket)
        self.messages: list[dict[str, Any]] = []

    # --- The loop ---------------------------------------------------------

    def run(self) -> SupportReport:
        ticket = self.state.ticket
        self.log(
            f"[ticket] {ticket['ticket_id']} user={ticket['user_id']} "
            f"album={ticket['album_id']}: {ticket['message']}"
        )
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Ticket: {json.dumps(ticket)}\n"
                    "Start by collecting account, activity, and help-article evidence."
                ),
            },
        ]
        concluded = False
        while not concluded and self.state.steps_used < self.max_steps:
            self.state.steps_used += 1
            action = self._propose()
            if action:
                concluded = self._apply(action)
        return self._final_report(concluded)

    def _propose(self) -> Action | None:
        """Ask the model for one action. An invalid one goes back as an error."""
        message = self._complete(
            self.messages,
            tools=[PROPOSE_TOOL],
            tool_choice={"type": "function", "function": {"name": "propose_action"}},
            parallel_tool_calls=False,
        )
        # Every echoed tool call needs an answer, so keep only the one we answer.
        calls = (message.tool_calls or [])[:1]
        echo: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
        if calls:
            function = calls[0].function
            echo["tool_calls"] = [
                {
                    "id": calls[0].id,
                    "type": "function",
                    "function": {"name": function.name, "arguments": function.arguments},
                }
            ]
        self.messages.append(echo)
        try:
            if not calls:
                raise ValueError("Reply with a propose_action call.")
            action = Action.model_validate_json(calls[0].function.arguments)
        except ValueError as exc:  # includes Pydantic's ValidationError
            self.log(f"\n[step {self.state.steps_used}] invalid action")
            self._reject(str(exc))
            return None
        cited = [eid for eid in action.evidence_ids if eid in self.state.evidence_ids()]
        self.log(f"\n[step {self.state.steps_used}] {action.kind}")
        self.log(f"  evidence: {', '.join(cited) or 'none yet'}")
        self.log(f"  decision: {action.public_reason}")
        return action

    def _apply(self, action: Action) -> bool:
        """Run one action. Returns True when the investigation is finished."""
        if action.kind == "CALL_TOOL":
            self._call_tool(action)
            return False
        if action.kind == "ASK_CUSTOMER":
            self._ask_customer(action)
            return False
        blocked = self._finalise_block()
        if blocked:
            self._reject(blocked)
            return False
        self._answer({"status": "finalise_accepted"})
        return True

    # --- Actions ----------------------------------------------------------

    def _call_tool(self, action: Action) -> None:
        name = action.tool_name
        try:
            args = self._tool_args(action)
        except ValueError as exc:
            self._reject(str(exc))
            return
        try:
            result = getattr(self.tools, name)(**args)
        except Exception as exc:
            # A failed lookup is an unknown fact, not evidence and not a crash.
            self._reject(f"{name} failed: {exc}. That fact is still unknown.")
            return
        evidence = self._add_evidence(name, args, result)
        self.log(f"[tool] {evidence.id} {name}({args})")
        for row in result if isinstance(result, list) else [result]:
            self.log(f"  -> {json.dumps(row)}")
        self.log(f"  limit: {evidence.limit}")
        self._answer(evidence.model_dump())

    def _tool_args(self, action: Action) -> dict[str, Any]:
        """Build the arguments Python allows, or raise ValueError with the reason.

        User and album always come from the ticket, whatever the model sent.
        """
        name, ticket = action.tool_name, self.state.ticket
        if name not in ALLOWED_TOOLS:
            raise ValueError(f"Unknown tool {name!r}. Use one of: {list(ALLOWED_TOOLS)}")
        if name == "get_account_access":
            args = {"user_id": ticket["user_id"], "album_id": ticket["album_id"]}
        elif name == "get_recent_activity":
            args = {"user_id": ticket["user_id"]}
        elif name == "search_help_articles":
            query = str(action.arguments.get("query") or "").strip()
            if not query:
                raise ValueError("search_help_articles needs a query.")
            args = {"query": query}
        else:
            device = self.state.allowed_device
            if not device:
                raise ValueError("get_session_details needs a customer reply that names the device.")
            requested = str(action.arguments.get("device") or device).strip().lower()
            if requested != device:
                raise ValueError(f"The reply points to {device!r}. Check that, not {requested!r}.")
            args = {"user_id": ticket["user_id"], "device": device}
        if any(e.source == name and e.arguments == args for e in self.state.evidence):
            raise ValueError(f"{name} was already called with those arguments.")
        return args

    def _ask_customer(self, action: Action) -> None:
        question = (action.question or "").strip()
        if self.state.customer_reply is not None:
            self._reject("Only one follow-up exchange is allowed.")
            return
        if not question:
            self._reject("ASK_CUSTOMER needs a question.")
            return
        self.state.follow_up_question = question
        # Answer the tool call first: the API refuses a new request while one is open.
        self._answer({"status": "question_accepted"})
        self.state.provisional = self._generate_report(provisional=True)
        self.log("\n[provisional report]")
        self.log(self.state.provisional.model_dump_json(indent=2))

        self.log(f"\n[ask_customer] {question}")
        reply = self.ask("Customer reply: ")
        device = device_from_reply(reply)
        self.state.customer_reply = reply
        self.state.allowed_device = device
        evidence = self._add_evidence(
            "customer_reply", {"question": question}, {"reply": reply, "device": device}
        )
        self.log(f"[customer replied] {evidence.id} {reply!r} device={device or 'unknown'}")
        # Say what the reply means, or the model may ask again: is "laptop" exact enough?
        next_step = (
            f"Check get_session_details for device {device}."
            if device
            else "The reply does not name a device. Do not guess one."
        )
        self._answer({**evidence.model_dump(), "instruction": next_step})

    # --- Gates: what must be checked before a cause is allowed ------------

    def _device_gap(self) -> bool:
        """True when account, invitation and membership are all in order.

        Then no account-level rule explains the denial, so the failed device matters.
        """
        account = self.state.latest("get_account_access")
        return (
            account["account_status"] == "active"
            and account["invitation"]["status"] == "accepted"
            and account["membership"]["status"] == "active"
        )

    def _finalise_block(self) -> str | None:
        """The check the agent must still do before FINALISE, if any."""
        if not self.state.latest("get_account_access"):
            return "Account access has not been checked."
        if not self._device_gap():
            return None
        if self.state.customer_reply is None:
            return "The failed device is still unknown. The customer has not been asked."
        device = self.state.allowed_device
        if device and not self.state.latest("get_session_details"):
            return f"The reply named {device}, but that session has not been checked."
        return None

    def _open_gap(self, concluded: bool) -> str | None:
        """Why the final report may not name a cause, if any."""
        blocked = self._finalise_block()
        if blocked:
            return blocked
        if self._device_gap():
            device = self.state.allowed_device
            if not device:
                return "The reply did not identify the failed device."
            if not self.state.latest("get_session_details")["available"]:
                return f"No session diagnostic is available for {device}."
        return None if concluded else "Planning stopped before a supported conclusion."

    # --- Report -----------------------------------------------------------

    def _final_report(self, concluded: bool) -> SupportReport:
        report = self._generate_report(provisional=False)
        gap = self._open_gap(concluded)
        if gap:
            report.investigation_status = "inconclusive"
            report.most_likely_cause = None
            report.confidence = "low"
            report.remaining_uncertainty.insert(0, gap)
        self.log("\n=== SupportReport ===")
        self.log(report.model_dump_json(indent=2))
        return report

    def _generate_report(self, provisional: bool) -> SupportReport:
        """Write a report, repair it once if invalid, then fall back to the evidence."""
        if provisional:
            instruction = (
                "Write a provisional SupportReport JSON for the evidence so far. "
                "Set investigation_status to awaiting_reply. Leave most_likely_cause null "
                "unless the evidence already identifies one cause. "
            )
        else:
            instruction = (
                "Write the final SupportReport JSON. Use the customer reply if one was recorded. "
                "Set what_changed to what the reply and later checks altered. "
                "Use likely_cause_identified when the evidence supports exactly one cause, even if "
                "it is not proven. If it supports none, or more than one (for example both an "
                "identity mismatch and an expired session), use inconclusive and keep each "
                "observation as a finding. "
            )
        evidence = [item.model_dump() for item in self.state.evidence]
        instruction += (
            "Every finding must cite evidence IDs that exist. "
            "The draft must not contain evidence IDs or another account identifier.\n"
            f"Evidence:\n{json.dumps(evidence, indent=2)}\n"
            f"Follow-up question: {self.state.follow_up_question}\n"
            f"Customer reply: {self.state.customer_reply}\n"
            f"Schema:\n{json.dumps(SupportReport.model_json_schema())}"
        )
        messages = [*self.messages, {"role": "user", "content": instruction}]
        for _ in range(2):
            content = self._complete(messages).content or ""
            try:
                return self._validate_report(content, provisional)
            except ValueError as exc:  # includes Pydantic's ValidationError
                self.log(f"[report invalid] {exc}")
                messages += [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"That did not validate: {exc}. Reply with corrected JSON only.",
                    },
                ]
        return self._fallback_report(provisional)

    def _validate_report(self, content: str, provisional: bool) -> SupportReport:
        """Check what the schema alone cannot: citations, privacy, and case state."""
        text = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        report = SupportReport.model_validate_json(text)
        cited = {eid for finding in report.findings for eid in finding.evidence_ids}
        unknown = cited - self.state.evidence_ids()
        if unknown:
            raise ValueError(f"Unknown evidence IDs: {sorted(unknown)}")
        draft, ticket = report.draft_customer_response, self.state.ticket
        if re.search(r"\bE\d+\b", draft):
            raise ValueError("Draft must not contain evidence IDs.")
        if set(re.findall(r"\bu-\d+\b", draft)) - {ticket["user_id"]}:
            raise ValueError("Draft must not contain another account identifier.")
        if provisional:
            report.investigation_status = "awaiting_reply"
        elif report.investigation_status == "awaiting_reply":
            raise ValueError("A final report cannot be awaiting_reply.")
        # Copy facts from the case, not from model memory.
        report.user_id = ticket["user_id"]
        report.album_id = ticket["album_id"]
        report.follow_up_question = self.state.follow_up_question
        report.customer_reply = self.state.customer_reply
        return report

    def _fallback_report(self, provisional: bool) -> SupportReport:
        """The model failed twice: report only what was recorded, with no cause."""
        if not self.state.evidence:
            raise RuntimeError("No evidence was recorded, so there is nothing to report.")
        return SupportReport(
            user_id=self.state.ticket["user_id"],
            album_id=self.state.ticket["album_id"],
            issue_summary=self.state.ticket["message"],
            investigation_status="awaiting_reply" if provisional else "inconclusive",
            findings=[
                {
                    "statement": f"{item.source} returned a recorded observation.",
                    "assessment": "verified",
                    "evidence_ids": [item.id],
                }
                for item in self.state.evidence
            ],
            conflicting_evidence=[],
            confidence="low",
            remaining_uncertainty=["A validated model report was not produced."],
            follow_up_question=self.state.follow_up_question,
            customer_reply=self.state.customer_reply,
            recommended_next_step="Review the recorded evidence and continue the investigation.",
            draft_customer_response=(
                "We are still checking this access problem and will follow up with a next step."
            ),
        )

    # --- Helpers ----------------------------------------------------------

    def _complete(self, messages: list[dict], **kwargs: Any):
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=CONFIG["temperature"],
            reasoning_effort=CONFIG["reasoning_effort"],
            messages=messages,
            **kwargs,
        )
        return response.choices[0].message

    def _add_evidence(self, source: str, arguments: dict, result: Any) -> Evidence:
        evidence = Evidence(
            id=f"E{len(self.state.evidence) + 1}",
            source=source,
            arguments=arguments,
            result=result,
            limit=EVIDENCE_LIMITS[source],
        )
        self.state.evidence.append(evidence)
        return evidence

    def _reject(self, reason: str) -> None:
        self.log(f"  rejected: {reason}")
        self._answer({"error": reason})

    def _answer(self, payload: dict) -> None:
        """Send a result back to the model, as the tool response if a call is open."""
        content, last = json.dumps(payload), self.messages[-1]
        if last.get("tool_calls"):
            call_id = last["tool_calls"][0]["id"]
            self.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
        else:
            self.messages.append({"role": "user", "content": content})
