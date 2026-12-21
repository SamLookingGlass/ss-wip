"""Loop and tool checks. The model is scripted, so no API key is needed."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import InvestigationAgent
from tools import CaseTools, device_from_reply

DATA = ROOT / "data" / "case.json"


# --- Scripted model turns -------------------------------------------------


def propose(kind, reason="Because of the evidence.", evidence_ids=(), **fields):
    payload = {"kind": kind, "public_reason": reason, "evidence_ids": list(evidence_ids), **fields}
    function = SimpleNamespace(name="propose_action", arguments=json.dumps(payload))
    return SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id="call-1", function=function)])


def call_tool(name, **arguments):
    return propose("CALL_TOOL", tool_name=name, arguments=arguments)


def check_account(**arguments):
    return call_tool("get_account_access", **arguments)


def check_session(device):
    return call_tool("get_session_details", device=device)


def ask(question="Which device showed access denied?"):
    return propose("ASK_CUSTOMER", question=question)


def finalise():
    return propose("FINALISE")


def finding(statement, *evidence_ids, assessment="verified"):
    return {"statement": statement, "assessment": assessment, "evidence_ids": list(evidence_ids)}


def report(**overrides):
    body = {
        "user_id": "u-104",
        "album_id": "album-42",
        "issue_summary": "Album access denied.",
        "investigation_status": "likely_cause_identified",
        "findings": [finding("Membership status was checked.", "E1")],
        "conflicting_evidence": ["Membership is active, yet access was denied."],
        "most_likely_cause": "The desktop session uses a different account.",
        "confidence": "medium",
        "remaining_uncertainty": ["The denied event itself has no device label."],
        "recommended_next_step": "Switch to the account that accepted the invitation.",
        "draft_customer_response": "Please switch to the account that accepted the invitation.",
        "what_changed": "The reply identified the desktop session.",
        **overrides,
    }
    return SimpleNamespace(content=json.dumps(body), tool_calls=None)


def provisional_report():
    return report(investigation_status="awaiting_reply", most_likely_cause=None, confidence="low")


def inconclusive_report(**overrides):
    return report(
        investigation_status="inconclusive", most_likely_cause=None, confidence="low", **overrides
    )


def removed_report(**overrides):
    return report(most_likely_cause="Membership was removed.", what_changed=None, **overrides)


def collect_then_ask():
    """E1 account, E2 activity, E3 articles, then the question (the reply becomes E4)."""
    return [
        check_account(),
        call_tool("get_recent_activity"),
        call_tool("search_help_articles", query="access denied session membership"),
        ask(),
        provisional_report(),
    ]


class FakeClient:
    """Plays back scripted turns and enforces the API's tool-call rule."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, messages, **_kwargs):
        for i, message in enumerate(messages):
            for call in message.get("tool_calls", []):
                answer = messages[i + 1] if i + 1 < len(messages) else {}
                if answer.get("role") != "tool" or answer.get("tool_call_id") != call["id"]:
                    raise AssertionError("Every tool call needs a matching tool message.")
        if not self.turns:
            raise AssertionError(f"Fake client ran out of turns: {messages[-1]}")
        return SimpleNamespace(choices=[SimpleNamespace(message=self.turns.pop(0))])


class RecordingTools(CaseTools):
    """CaseTools that remembers which session and account lookups ran."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def get_account_access(self, user_id, album_id):
        self.calls.append(("get_account_access", user_id, album_id))
        return super().get_account_access(user_id, album_id)

    def get_session_details(self, user_id, device):
        self.calls.append(("get_session_details", user_id, device))
        return super().get_session_details(user_id, device)


# --- Tests ----------------------------------------------------------------


class TestTools(unittest.TestCase):
    def test_activity_denial_has_no_device_and_desktop_signin_is_unlinked(self):
        events = CaseTools(DATA).get_recent_activity("u-104")
        denial = next(event for event in events if event.get("result") == "access_denied")
        self.assertNotIn("device", denial)
        signin = next(event for event in events if event["event"] == "sign_in")
        self.assertEqual(signin["device"], "desktop")

    def test_other_users_are_out_of_scope(self):
        tools = CaseTools(DATA)
        self.assertIsNone(tools.get_account_access("u-999", "album-42"))
        self.assertEqual(tools.get_recent_activity("u-999"), [])
        self.assertFalse(tools.get_session_details("u-999", "desktop")["available"])

    def test_search_ranks_rules_and_drops_unrelated_article(self):
        hits = CaseTools(DATA).search_help_articles("access denied session")
        ids = [hit["id"] for hit in hits]
        self.assertEqual(ids[:2], ["KB002", "KB003"])
        self.assertNotIn("KB004", ids)

    def test_session_returns_flags_only_and_fixture_can_flip_desktop(self):
        desktop = CaseTools(DATA).get_session_details("u-104", "desktop")
        self.assertFalse(desktop["identity_matches"])
        self.assertEqual(
            set(desktop), {"device", "available", "identity_matches", "expired", "checked_at"}
        )
        valid = CaseTools(DATA, fixture="valid_desktop").get_session_details("u-104", "desktop")
        self.assertTrue(valid["identity_matches"])
        self.assertFalse(valid["expired"])

    def test_session_marked_unavailable_returns_no_flags(self):
        tools = CaseTools(DATA)
        tools._sessions["desktop"] = {"device": "desktop", "available": False}
        result = tools.get_session_details("u-104", "desktop")
        self.assertFalse(result["available"])
        self.assertNotIn("expired", result)

    def test_reply_keywords(self):
        cases = {
            "Chrome on my laptop.": "desktop",
            "Safari on my Mac": "desktop",
            "It happened in the iPhone app.": "iphone",
            "Chrome on my iPhone": "iphone",
            # A browser runs on every device, so it never decides the session.
            "Chrome": None,
            "I am not sure if it was chrome": None,
            "Chrome on my Android phone": None,
            "my phone": None,
            "my laptop or my iPhone": None,
            "I was at a kiosk": None,
            "I'm not sure.": None,
            "I don\u2019t know, maybe my laptop": None,
            "": None,
        }
        for reply, device in cases.items():
            with self.subTest(reply=reply):
                self.assertEqual(device_from_reply(reply), device)


class TestInvestigationLoop(unittest.TestCase):
    def run_case(self, turns, reply="unused", scenario="device_session", tools=None, **kwargs):
        """Run one scripted case. Every scripted turn must be used."""
        self.printed = []
        agent = InvestigationAgent(
            tools or RecordingTools(DATA, scenario),
            FakeClient(turns),
            ask=lambda _prompt: reply,
            log=self.printed.append,
            **kwargs,
        )
        result = agent.run()
        self.assertEqual(agent.client.turns, [])
        return agent, result

    # The reply decides the next check.

    def test_desktop_reply_checks_desktop_and_keeps_earlier_findings(self):
        turns = collect_then_ask() + [check_session("desktop"), finalise(), report()]
        agent, result = self.run_case(turns, "Chrome on my laptop.")
        self.assertIn(("get_session_details", "u-104", "desktop"), agent.tools.calls)
        self.assertEqual(result.customer_reply, "Chrome on my laptop.")
        self.assertEqual(result.investigation_status, "likely_cause_identified")
        self.assertIsNotNone(agent.state.provisional)
        self.assertEqual(
            [item.source for item in agent.state.evidence],
            [
                "get_account_access",
                "get_recent_activity",
                "search_help_articles",
                "customer_reply",
                "get_session_details",
            ],
        )

    def test_iphone_reply_checks_iphone(self):
        turns = collect_then_ask() + [
            check_session("iphone"),
            finalise(),
            report(most_likely_cause="The iPhone session expired."),
        ]
        agent, result = self.run_case(turns, "It happened in the iPhone app.")
        self.assertIn(("get_session_details", "u-104", "iphone"), agent.tools.calls)
        self.assertIn("expired", result.most_likely_cause)

    def test_session_check_must_match_the_reply(self):
        turns = [check_account(), check_session("desktop"), ask(), provisional_report()]
        turns += [check_session("desktop"), check_session("iphone"), finalise(), report()]
        agent, _ = self.run_case(turns, "iPhone")
        sessions = [call for call in agent.tools.calls if call[0] == "get_session_details"]
        self.assertEqual(sessions, [("get_session_details", "u-104", "iphone")])

    def test_unclear_reply_stays_inconclusive_without_a_session_check(self):
        turns = collect_then_ask() + [finalise(), inconclusive_report()]
        agent, result = self.run_case(turns, "I'm not sure.")
        self.assertNotIn("get_session_details", [call[0] for call in agent.tools.calls])
        self.assertEqual(result.investigation_status, "inconclusive")
        self.assertEqual(result.customer_reply, "I'm not sure.")

    def test_unclear_reply_cannot_carry_a_cause(self):
        turns = collect_then_ask() + [finalise(), report()]  # still blames the desktop
        for reply in ("I'm not sure.", ""):
            _, result = self.run_case(turns, reply)
            self.assertEqual(result.investigation_status, "inconclusive")
            self.assertIsNone(result.most_likely_cause)

    def test_valid_desktop_fixture_does_not_use_mismatch_flags(self):
        turns = collect_then_ask() + [check_session("desktop"), finalise(), inconclusive_report()]
        tools = RecordingTools(DATA, fixture="valid_desktop")
        agent, result = self.run_case(turns, "Desktop.", tools=tools)
        session = agent.state.latest("get_session_details")
        self.assertTrue(session["identity_matches"])
        self.assertFalse(session["expired"])
        self.assertEqual(result.investigation_status, "inconclusive")

    # The gates.

    def test_revocation_can_conclude_without_a_question(self):
        turns = [check_account(), finalise(), removed_report()]
        agent, result = self.run_case(turns, scenario="revoked_member")
        self.assertIsNone(agent.state.customer_reply)
        self.assertEqual(result.most_likely_cause, "Membership was removed.")
        self.assertEqual((result.user_id, result.album_id), ("u-129", "album-9"))

    def test_early_finalise_and_second_question_are_rejected(self):
        turns = [
            finalise(),  # nothing checked yet
            check_account(),
            finalise(),  # device unknown
            ask("Which device?"),
            provisional_report(),
            ask("Can you confirm?"),  # second question
            finalise(),  # desktop not checked yet
            check_session("desktop"),
            finalise(),
            report(),
        ]
        agent, _ = self.run_case(turns, "laptop")
        self.assertEqual(agent.state.follow_up_question, "Which device?")
        self.assertEqual(sum("rejected" in line for line in self.printed), 4)

    def test_ask_rule_reads_the_evidence_not_the_scenario_name(self):
        raw = json.loads(DATA.read_text(encoding="utf-8"))
        raw["scenarios"]["renamed"] = raw["scenarios"].pop("device_session")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            tools = RecordingTools(path, "renamed")
        turns = [check_account(), finalise(), ask(), provisional_report()]
        turns += [check_session("desktop"), finalise(), report()]
        self.run_case(turns, "laptop", tools=tools)
        self.assertEqual(sum("rejected" in line for line in self.printed), 1)

    def test_budget_stop_without_question_stays_inconclusive(self):
        _, result = self.run_case([check_account(), report()], max_steps=1)
        self.assertEqual(result.investigation_status, "inconclusive")
        self.assertIsNone(result.most_likely_cause)

    def test_unavailable_session_ends_inconclusive_without_burning_the_budget(self):
        tools = RecordingTools(DATA)
        tools._sessions = {}
        turns = collect_then_ask() + [check_session("desktop"), finalise(), report()]
        agent, result = self.run_case(turns, "laptop", tools=tools)
        self.assertEqual(agent.state.steps_used, 6)
        self.assertEqual(result.investigation_status, "inconclusive")
        self.assertIn("No session diagnostic", result.remaining_uncertainty[0])

    # Tool calls.

    def test_unknown_and_write_tools_are_rejected(self):
        turns = [call_tool("grant_access"), check_account(), finalise(), removed_report()]
        agent, _ = self.run_case(turns, scenario="revoked_member")
        self.assertEqual(agent.tools.calls, [("get_account_access", "u-129", "album-9")])

    def test_extra_arguments_do_not_bypass_scope_or_the_duplicate_check(self):
        turns = [
            check_account(user_id="u-999", note="first"),
            check_account(user_id="u-999", note="second"),
            finalise(),
            removed_report(),
        ]
        agent, _ = self.run_case(turns, scenario="revoked_member")
        self.assertEqual(agent.tools.calls, [("get_account_access", "u-129", "album-9")])

    def test_failed_tool_is_reported_and_can_be_retried(self):
        tools = CaseTools(DATA, "revoked_member")
        working = tools.get_recent_activity
        failures = [TimeoutError("activity service timed out")]

        def flaky(user_id):
            if failures:
                raise failures.pop()
            return working(user_id)

        tools.get_recent_activity = flaky
        activity = call_tool("get_recent_activity")
        turns = [check_account(), activity, activity, finalise(), removed_report()]
        agent, _ = self.run_case(turns, tools=tools)
        self.assertEqual(
            [item.source for item in agent.state.evidence],
            ["get_account_access", "get_recent_activity"],
        )

    def test_parallel_tool_calls_keep_only_the_answered_one(self):
        first = check_account()
        first.tool_calls.append(call_tool("get_recent_activity").tool_calls[0])
        turns = [first, finalise(), removed_report()]
        agent, _ = self.run_case(turns, scenario="revoked_member")
        self.assertEqual(len(agent.state.evidence), 1)
        self.assertEqual(len(agent.messages[2]["tool_calls"]), 1)

    def test_invalid_action_goes_back_to_the_model(self):
        no_call = SimpleNamespace(content="Membership was removed.", tool_calls=None)
        turns = [no_call, propose("GUESS"), check_account(), finalise(), removed_report()]
        agent, _ = self.run_case(turns, scenario="revoked_member")
        self.assertEqual(agent.state.steps_used, 4)

    def test_printed_evidence_includes_the_whole_denied_event(self):
        turns = collect_then_ask() + [check_session("desktop"), finalise(), report()]
        self.run_case(turns, "laptop")
        self.assertIn("No device label is stored on this event.", "\n".join(self.printed))

    # The report.

    def test_hallucinated_evidence_id_is_repaired_once(self):
        bad = removed_report(findings=[finding("Invented.", "E99")])
        turns = [check_account(), finalise(), bad, removed_report()]
        _, result = self.run_case(turns, scenario="revoked_member")
        self.assertEqual(result.findings[0].evidence_ids, ["E1"])

    def test_draft_cannot_leak_evidence_ids_or_another_account(self):
        for draft in ("See E1.", "This belongs to u-999."):
            bad = removed_report(draft_customer_response=draft)
            turns = [check_account(), finalise(), bad, removed_report()]
            _, result = self.run_case(turns, scenario="revoked_member")
            self.assertNotEqual(result.draft_customer_response, draft)

    def test_final_report_cannot_stay_awaiting_or_name_a_cause_when_inconclusive(self):
        for status in ("awaiting_reply", "inconclusive"):
            bad = report(investigation_status=status)
            turns = collect_then_ask() + [check_session("desktop"), finalise(), bad, report()]
            _, result = self.run_case(turns, "laptop")
            self.assertEqual(result.investigation_status, "likely_cause_identified")

    def test_two_invalid_reports_fall_back_to_recorded_evidence(self):
        bad = SimpleNamespace(content="not json", tool_calls=None)
        turns = [check_account(), finalise(), bad, bad]
        _, result = self.run_case(turns, scenario="revoked_member")
        self.assertEqual(result.investigation_status, "inconclusive")
        self.assertEqual(result.findings[0].evidence_ids, ["E1"])

    def test_no_evidence_and_no_valid_report_is_an_error(self):
        bad = SimpleNamespace(content="not json", tool_calls=None)
        with self.assertRaisesRegex(RuntimeError, "No evidence"):
            self.run_case([finalise(), bad, bad], max_steps=1)


if __name__ == "__main__":
    unittest.main()
