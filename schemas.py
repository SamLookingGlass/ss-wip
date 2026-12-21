"""Contracts for actions, evidence, case state, and the support report.

Pydantic is the boundary: a malformed model answer fails here and goes back for
repair instead of reaching the printed report.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Action(BaseModel):
    """One step proposed by the model."""

    kind: Literal["CALL_TOOL", "ASK_CUSTOMER", "FINALISE"]
    public_reason: Text
    evidence_ids: list[str] = Field(default_factory=list)
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    question: str | None = None


class Evidence(BaseModel):
    """One recorded observation, and what it cannot prove."""

    id: str
    source: str
    arguments: dict[str, Any]
    result: Any
    limit: str


class Finding(BaseModel):
    statement: str
    assessment: Literal["verified", "inferred", "contradicted", "unresolved"]
    evidence_ids: list[str] = Field(min_length=1)


class SupportReport(BaseModel):
    user_id: str
    album_id: str
    issue_summary: str
    investigation_status: Literal[
        "awaiting_reply", "likely_cause_identified", "inconclusive"
    ]
    findings: list[Finding] = Field(min_length=1)
    conflicting_evidence: list[str]
    most_likely_cause: str | None = None
    confidence: Literal["low", "medium", "high"]
    remaining_uncertainty: list[str]
    follow_up_question: str | None = None
    customer_reply: str | None = None
    recommended_next_step: Text
    draft_customer_response: Text
    what_changed: str | None = None

    @model_validator(mode="after")
    def cause_matches_status(self) -> "SupportReport":
        cause = (self.most_likely_cause or "").strip()
        if self.investigation_status == "likely_cause_identified" and not cause:
            raise ValueError("A likely cause needs most_likely_cause.")
        if self.investigation_status == "inconclusive":
            if cause:
                raise ValueError("An inconclusive report must leave most_likely_cause null.")
            if not self.remaining_uncertainty:
                raise ValueError("An inconclusive report must name the remaining gap.")
        return self


class InvestigationState(BaseModel):
    """Everything known about one case. Evidence is only ever appended."""

    ticket: dict[str, Any]
    evidence: list[Evidence] = Field(default_factory=list)
    follow_up_question: str | None = None
    customer_reply: str | None = None  # None means the customer was not asked yet
    allowed_device: str | None = None  # the device named in the reply
    provisional: SupportReport | None = None
    steps_used: int = 0

    def evidence_ids(self) -> set[str]:
        return {item.id for item in self.evidence}

    def latest(self, source: str) -> Any:
        """The newest result recorded from one source, or None."""
        for item in reversed(self.evidence):
            if item.source == source:
                return item.result
        return None
