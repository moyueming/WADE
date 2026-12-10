from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class RewardConfig(BaseModel):
    
    model_config = ConfigDict(extra="forbid")
    mode: Literal["none", "validity"]
    lambda_validity: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def validate_reward_contract(self):
        if self.mode == "none" and self.lambda_validity != 0:
            raise ValueError("none requires lambda_validity=0")
        if self.mode == "validity" and self.lambda_validity <= 0:
            raise ValueError("validity requires positive lambda_validity")
        return self


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_workers: int = Field(ge=1)
    vector_backend: Literal["dummy", "subproc"]
    device: Literal["cpu", "cuda", "auto"]
    n_steps_per_worker: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    torch_num_threads: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_parallel_rollout(self) -> "TrainingConfig":
        rollout_size = self.num_workers * self.n_steps_per_worker
        if self.batch_size > rollout_size:
            raise ValueError("batch_size cannot exceed total parallel rollout size")
        if rollout_size % self.batch_size != 0:
            raise ValueError("batch_size must divide total parallel rollout size")
        if self.vector_backend == "subproc" and self.num_workers < 2:
            raise ValueError("subproc requires at least 2 workers")
        return self


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    algorithm: Literal["random", "maskable_ppo"]
    env_config: Path
    reward: RewardConfig
    seeds: list[int] = Field(min_length=1)
    training: TrainingConfig
    total_timesteps: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_method_contract(self):
        expected = "none" if self.algorithm == "random" else "validity"
        if self.reward.mode != expected:
            raise ValueError(f"{self.algorithm} requires reward mode {expected}")
        if self.algorithm == "random" and self.total_timesteps != 0:
            raise ValueError("random has no training interactions")
        return self


def load_experiment_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
