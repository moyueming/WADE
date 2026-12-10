from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from kreda.contracts import EDAAction


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class AttributeStats(Record):
    valid_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    mean: float | None
    std: float | None
    bin_counts: list[int]


class Region(Record):
    region_id: str
    predicates: list[tuple[str, int]]
    intervals: dict[str, tuple[float | None, float | None]]
    row_count: int = Field(ge=0)
    root_fraction: float = Field(ge=0, le=1)
    statistics: dict[str, AttributeStats]
    reference_id: str | None = None
    overlap_source: float = Field(default=0, ge=0, le=1)
    tv_source: dict[str, float] = Field(default_factory=dict)
    previously_seen: bool = False


class EvidenceStep(Record):
    step_index: int = Field(ge=0)
    action: EDAAction
    outcome: str
    source: Region | None
    results: list[Region]


class Trace(Record):
    schema_version: Literal["grade-trace-v1"] = "grade-trace-v1"
    trace_id: str
    dataset_id: str
    context: str
    root: Region
    histogram_edges: dict[str, list[float | None]]
    steps: list[EvidenceStep]
    seed: int
    horizon: int = Field(gt=0)
    max_candidates: int = Field(default=10, gt=0)
    allow_stop: bool = False
    lineage_id: str
    split: Literal["train", "validation", "test", "evaluation"]
    prefix_length: int = Field(default=0, ge=0)
    policy_source: str = "random"
