from __future__ import annotations

import json
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from kreda.contracts import Operator, Session


class SessionQualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_count: int = Field(ge=1)
    expected_steps: int = Field(ge=1)
    minimum_unique_ratio: float = Field(ge=0.0, le=1.0)
    session_count: int = Field(ge=0)
    min_steps: int = Field(ge=0)
    max_steps: int = Field(ge=0)
    termination_counts: dict[str, int]
    outcome_counts: dict[str, int]
    outcome_ratios: dict[str, float]
    stop_action_count: int = Field(ge=0)
    unique_action_sequences: int = Field(ge=0)
    unique_ratio: float = Field(ge=0.0, le=1.0)


def evaluate_session_quality(
    sessions: list[Session],
    *,
    expected_count: int,
    expected_steps: int,
    minimum_unique_ratio: float = 0.5,
) -> SessionQualityReport:
    lengths = [len(session.steps) for session in sessions]
    termination_counts = Counter(session.termination_reason for session in sessions)
    outcomes = [step.outcome for session in sessions for step in session.steps]
    outcome_counts = Counter(outcomes)
    total_outcomes = len(outcomes)
    action_sequences = {
        json.dumps(
            [step.action.model_dump(mode="json") for step in session.steps],
            sort_keys=True,
            separators=(",", ":"),
        )
        for session in sessions
    }
    unique_count = len(action_sequences)
    session_count = len(sessions)
    return SessionQualityReport(
        expected_count=expected_count,
        expected_steps=expected_steps,
        minimum_unique_ratio=minimum_unique_ratio,
        session_count=session_count,
        min_steps=min(lengths, default=0),
        max_steps=max(lengths, default=0),
        termination_counts=dict(sorted(termination_counts.items())),
        outcome_counts=dict(sorted(outcome_counts.items())),
        outcome_ratios={
            outcome: count / total_outcomes for outcome, count in sorted(outcome_counts.items())
        }
        if total_outcomes
        else {},
        stop_action_count=sum(
            step.action.operator is Operator.STOP for session in sessions for step in session.steps
        ),
        unique_action_sequences=unique_count,
        unique_ratio=unique_count / session_count if session_count else 0.0,
    )


def validate_session_quality(
    report: SessionQualityReport, *, enforce_unique_ratio: bool = True
) -> None:
    if report.session_count != report.expected_count:
        raise ValueError(f"expected {report.expected_count} sessions, found {report.session_count}")
    if report.min_steps != report.expected_steps or report.max_steps != report.expected_steps:
        raise ValueError(
            f"fixed horizon requires exactly {report.expected_steps} steps per session"
        )
    if report.termination_counts != {"budget": report.expected_count}:
        raise ValueError("fixed horizon sessions must terminate only by budget")
    if report.stop_action_count:
        raise ValueError("fixed horizon sessions must not contain STOP actions")
    if enforce_unique_ratio and report.unique_ratio < report.minimum_unique_ratio:
        raise ValueError(
            f"unique action-sequence ratio {report.unique_ratio:.3f} is below "
            f"{report.minimum_unique_ratio:.3f}"
        )
