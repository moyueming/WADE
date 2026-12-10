from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from kreda.envs.galaxy_store import GalaxyStore
from kreda.rl.io import digest, file_hash


class PhysicalExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: str = Field(pattern="^(independent|exact|aewo)$")
    capacity: int = Field(default=8388608,ge=0)
    wait_ms: float = Field(default=2,ge=0)
    latency_weight: float = Field(default=1,ge=0)


class KredaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_path: Path
    n_bins: int = Field(default=10, ge=2)
    horizon: int = Field(default=20, ge=2)
    max_candidates: int = Field(default=10, ge=1)
    context: str = Field(min_length=10)
    row_limit: int | None = Field(default=None, ge=1)
    execution: PhysicalExecution | None = None


GradeConfig = KredaConfig


def load_store(config_path):
    config_path = Path(config_path).resolve()
    config = KredaConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    dataset_path = (config_path.parent / config.dataset_path).resolve()
    store = GalaxyStore.from_csv(dataset_path, n_bins=config.n_bins, row_limit=config.row_limit)
    if config.execution is not None:
        from kreda.envs.aewo import Execution
        store._wade_execution = Execution(store, **config.execution.model_dump())
    edges = {
        c: [float(v) if np.isfinite(v) else ("-inf" if v < 0 else "inf") for v in e]
        for c, e in store.bin_edges.items()
    }
    identity = {
        "csv_sha256": file_hash(dataset_path),
        "row_limit": config.row_limit,
        "bin_edges": edges,
        "columns": list(store.exploration_columns),
        "environment": "0.2.0",
    }
    return config, store, digest(identity), identity
