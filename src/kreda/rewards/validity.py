from dataclasses import dataclass
from enum import Enum


class TransitionOutcome(str, Enum):
    INVALID = "invalid"
    EXECUTION_FAILED = "execution_failed"
    EMPTY = "empty"
    NOOP = "noop"
    VALID = "valid"
    STOP = "stop"


@dataclass(frozen=True)
class ValidityReward:
    invalid: float = -1.0
    failed: float = -1.0
    empty: float = -0.5
    noop: float = -0.1
    valid: float = 1.0

    def __call__(self, outcome: TransitionOutcome) -> float:
        return {
            TransitionOutcome.INVALID: self.invalid,
            TransitionOutcome.EXECUTION_FAILED: self.failed,
            TransitionOutcome.EMPTY: self.empty,
            TransitionOutcome.NOOP: self.noop,
            TransitionOutcome.VALID: self.valid,
            TransitionOutcome.STOP: 0.0,
        }[outcome]


__all__ = ["TransitionOutcome", "ValidityReward"]
