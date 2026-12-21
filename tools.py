"""Read-only stub tools. This module is the only reader of case.json.

Session lookups return diagnostic flags only: no other account id and no token.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ALLOWED_TOOLS = (
    "get_account_access",
    "get_recent_activity",
    "search_help_articles",
    "get_session_details",
)
# What each source cannot prove. Stored with every piece of evidence.
EVIDENCE_LIMITS = {
    "get_account_access": "Describes the invited account, not the session that failed.",
    "get_recent_activity": "A same-day sign-in is not linked to the denied request.",
    "search_help_articles": "Rules describe possibilities. They do not diagnose this request.",
    "get_session_details": "A current snapshot may differ from the session at failure time.",
    "customer_reply": "A user statement guides the next check. It is not a session diagnostic.",
}

# Devices that have a stored session. Browser names are left out on purpose:
# Chrome and Safari run on phones too, so they do not say which session failed.
DEVICE_WORDS = {
    "desktop": {"desktop", "laptop", "computer", "pc", "windows", "mac", "macbook", "imac"},
    "iphone": {"iphone", "ios"},
}
# Named devices with no stored session. One of these must not fall through to a guess.
OTHER_DEVICE_WORDS = {"android", "ipad", "tablet"}
UNCERTAIN_REPLY = ("not sure", "unsure", "don't know", "dont know", "no idea", "unknown")
STOP_WORDS = {"a", "an", "the", "is", "on", "and", "to", "can", "i", "my", "of", "for"}


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP_WORDS


def device_from_reply(reply: str) -> str | None:
    """Map a reply to exactly one known device. Anything unclear stays unknown."""
    text = reply.lower().replace("\u2019", "'")
    if any(phrase in text for phrase in UNCERTAIN_REPLY):
        return None
    words = tokens(text)  # whole words, so "kiosk" does not match "ios"
    if words & OTHER_DEVICE_WORDS:
        return None
    named = [device for device, aliases in DEVICE_WORDS.items() if words & aliases]
    return named[0] if len(named) == 1 else None


class CaseTools:
    def __init__(
        self,
        data_path: str | Path,
        scenario: str = "device_session",
        fixture: str | None = None,
    ):
        raw = json.loads(Path(data_path).read_text(encoding="utf-8"))
        case = raw["scenarios"][scenario]
        self.help_articles = raw["help_articles"]
        self.ticket = case["ticket"]
        self._account = case["get_account_access"]
        self._activity = case["get_recent_activity"]
        self._sessions = dict(case["get_session_details"])
        if fixture:
            self._sessions.update(case["fixture_overrides"][fixture])

    def get_account_access(self, user_id: str, album_id: str) -> dict | None:
        if (user_id, album_id) != (self.ticket["user_id"], self.ticket["album_id"]):
            return None
        return self._account

    def get_recent_activity(self, user_id: str) -> list[dict]:
        return self._activity if user_id == self.ticket["user_id"] else []

    def search_help_articles(self, query: str, top_k: int = 3) -> list[dict]:
        """Rank articles by how many distinct words they share with the query."""
        terms = tokens(query)
        scored = [(len(terms & tokens(a["content"])), a) for a in self.help_articles]
        hits = [(score, article) for score, article in scored if score]
        hits.sort(key=lambda hit: (-hit[0], hit[1]["id"]))
        return [article for _, article in hits[:top_k]]

    def get_session_details(self, user_id: str, device: str) -> dict:
        record = self._sessions.get(device) if user_id == self.ticket["user_id"] else None
        if not record or not record["available"]:
            return {
                "device": device,
                "available": False,
                "reason": "No session diagnostic is stored for that device.",
            }
        flags = ("device", "available", "identity_matches", "expired", "checked_at")
        return {flag: record[flag] for flag in flags}
