from enum import Enum
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

ExplorationColumn = Literal["u", "g", "r", "i", "z", "petroRad_r", "redshift"]
StepOutcome = Literal["valid", "invalid", "execution_failed", "empty", "noop", "stop"]
TerminationReason = Literal["budget", "stop", "environment_error"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Operator(str, Enum):
    STOP = "stop"
    FACET = "facet"
    NEIGHBOR = "neighbor"
    SUPERSET = "superset"
    DISTRIBUTION = "distribution"


class Winner(str, Enum):
    A = "A"
    B = "B"
    TIE = "Tie"


class EDAAction(StrictModel):
    candidate_index: int = Field(ge=0)
    operator: Operator
    column: ExplorationColumn | None = None

    @model_validator(mode="after")
    def validate_column(self) -> "EDAAction":
        column_operators = {Operator.FACET, Operator.NEIGHBOR}
        if self.operator in column_operators and self.column is None:
            raise ValueError(f"{self.operator.value} requires column")
        if self.operator not in column_operators and self.column is not None:
            raise ValueError(f"{self.operator.value} does not accept column")
        return self


class Predicate(StrictModel):
    column: ExplorationColumn
    bin_index: int = Field(ge=0)


class ResultSummary(StrictModel):
    candidate_count: int = Field(ge=0)
    row_counts: list[int]

    @model_validator(mode="after")
    def validate_candidate_count(self) -> "ResultSummary":
        if self.candidate_count != len(self.row_counts):
            raise ValueError("candidate_count must equal len(row_counts)")
        if any(count < 0 for count in self.row_counts):
            raise ValueError("row_counts must be non-negative")
        return self


class StepRecord(StrictModel):
    step_index: int = Field(ge=0)
    action: EDAAction
    result: ResultSummary
    validity_reward: float = Field(
        validation_alias=AliasChoices("validity_reward", "task_reward")
    )
    terminated: bool
    truncated: bool
    outcome: StepOutcome

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_reward(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        payload = dict(data)
        if "validity_reward" in payload and "task_reward" in payload:
            if payload["validity_reward"] != payload["task_reward"]:
                raise ValueError("conflicting validity_reward and task_reward")
            payload.pop("task_reward")
        return payload


class Session(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    session_id: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    environment_version: str = Field(min_length=1)
    policy_type: str = Field(min_length=1)
    policy_checkpoint: str | None
    seed: int
    steps: list[StepRecord]
    termination_reason: TerminationReason


class SessionPair(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    pair_id: str = Field(min_length=1)
    session_a_id: str = Field(min_length=1)
    session_b_id: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]

    @model_validator(mode="after")
    def validate_distinct_sessions(self) -> "SessionPair":
        if self.session_a_id == self.session_b_id:
            raise ValueError("a pair requires two distinct sessions")
        return self


class Judgment(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    pair_id: str = Field(min_length=1)
    winner: Winner
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1)
    judge_model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    orientation: Literal["ab", "ba"]
    raw_output: str = Field(min_length=1)
