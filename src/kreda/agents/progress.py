from __future__ import annotations

import math
from pathlib import Path
from time import monotonic

from pydantic import BaseModel, ConfigDict, Field
from stable_baselines3.common.callbacks import BaseCallback


class RolloutProgressCallback(BaseCallback):
    def __init__(self, *, total_timesteps: int, rollout_size: int) -> None:
        super().__init__(verbose=0)
        if total_timesteps <= 0 or rollout_size <= 0:
            raise ValueError("total_timesteps and rollout_size must be positive")
        self.total_timesteps = total_timesteps
        self.rollout_size = rollout_size
        self.total_rollouts = math.ceil(total_timesteps / rollout_size)
        self.completed_rollouts = 0
        self.started_at = 0.0

    def _on_training_start(self) -> None:
        self.started_at = monotonic()

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        self.completed_rollouts += 1
        elapsed = monotonic() - self.started_at
        completed_timesteps = min(self.num_timesteps, self.total_timesteps)
        rate = completed_timesteps / elapsed if elapsed > 0 else 0.0
        remaining = max(self.total_timesteps - completed_timesteps, 0)
        eta = remaining / rate if rate > 0 else 0.0
        print(
            f"rollout {self.completed_rollouts}/{self.total_rollouts} | "
            f"timesteps {completed_timesteps}/{self.total_timesteps} | "
            f"elapsed {_duration(elapsed)} | eta {_duration(eta)}",
            flush=True,
        )


def _duration(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class CheckpointMilestone(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    fraction: float = Field(gt=0.0, lt=1.0)


class MilestoneCheckpointCallback(BaseCallback):
    def __init__(
        self,
        *,
        total_timesteps: int,
        checkpoint_dir: Path,
        milestones: tuple[CheckpointMilestone, ...] = (
            CheckpointMilestone(name="early", fraction=0.25),
            CheckpointMilestone(name="mid", fraction=0.50),
            CheckpointMilestone(name="late", fraction=0.75),
        ),
    ) -> None:
        super().__init__(verbose=0)
        if total_timesteps <= 0:
            raise ValueError("total_timesteps must be positive")
        fractions = [milestone.fraction for milestone in milestones]
        if fractions != sorted(fractions) or len(set(fractions)) != len(fractions):
            raise ValueError("checkpoint milestones must be unique and ordered")
        self.total_timesteps = total_timesteps
        self.checkpoint_dir = Path(checkpoint_dir)
        self.milestones = milestones
        self.actual_timesteps: dict[str, int] = {}

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for milestone in self.milestones:
            threshold = math.ceil(self.total_timesteps * milestone.fraction)
            if self.num_timesteps >= threshold and milestone.name not in self.actual_timesteps:
                self.model.save(self.checkpoint_dir / milestone.name)
                self.actual_timesteps[milestone.name] = int(self.num_timesteps)
