

import math
from dataclasses import dataclass
from typing import Literal

from kreda.contracts import StepRecord

RewardMode = Literal["none", "validity"]


@dataclass(frozen=True)
class RewardBreakdown:
    validity_reward: float
    total_reward: float


class EpisodeReward:
    def __init__(self, *, mode: RewardMode, lambda_validity: float):
        if mode not in {"none", "validity"}:
            raise ValueError("execution reward must be none or validity")
        if not math.isfinite(lambda_validity) or lambda_validity < 0:
            raise ValueError("lambda_validity must be finite and nonnegative")
        if (mode == "none" and lambda_validity != 0) or (mode == "validity" and lambda_validity <= 0):
            raise ValueError("lambda_validity does not match reward mode")
        self.mode = mode
        self.lambda_validity = float(lambda_validity)

    def reset(self) -> None:
        pass

    def evaluate(self, step: StepRecord, *, episode_done: bool) -> RewardBreakdown:
        return RewardBreakdown(
            validity_reward=float(step.validity_reward),
            total_reward=self.lambda_validity * float(step.validity_reward),
        )
