from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from kreda.contracts import EDAAction, Operator, ResultSummary, StepRecord
from kreda.envs.action_catalog import ActionCatalog, CandidateDescriptor
from kreda.envs.galaxy_store import (
    CandidateSet,
    EDAExecutionError,
    GalaxyStore,
)
from kreda.envs.observation import ObservationEncoder
from kreda.rewards import (
    EpisodeReward,
    RewardBreakdown,
    TransitionOutcome,
    ValidityReward,
)


class GalaxyEDAEnv(gym.Env[np.ndarray, int]):
    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}
    environment_version = "0.2.0"

    def __init__(
        self,
        store: GalaxyStore,
        max_steps: int = 50,
        max_candidates: int = 10,
        validity_reward: ValidityReward | None = None,
        allow_stop: bool = True,
        episode_reward: EpisodeReward | None = None,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        if getattr(store, "_wade_execution", None) is not None:
            store = store._wade_execution.session()
        self.store = store
        self.max_steps = max_steps
        self.max_candidates = max_candidates
        self.validity_reward = validity_reward or ValidityReward()
        self.allow_stop = allow_stop
        self.episode_reward = episode_reward or EpisodeReward(
            mode="validity",
            lambda_validity=1.0,
        )
        self.action_catalog = ActionCatalog(store.exploration_columns, max_candidates)
        self.observation_encoder = ObservationEncoder(store, max_candidates)
        self.action_space = spaces.Discrete(self.action_catalog.size)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=self.observation_encoder.shape,
            dtype=np.float32,
        )
        self.render_mode = None
        self.candidates: list[CandidateSet] = []
        self.step_index = 0
        self.transitions: list[dict[str, Any]] = []

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if hasattr(self.store,"reset_history"):
            self.store.reset_history(self.max_steps)
        self.action_space.seed(seed)
        self.candidates = [self.store.root()]
        self.step_index = 0
        self.transitions = []
        self.episode_reward.reset()
        observation = self._observation()
        if hasattr(self.store,"decision_ready") and not self.store.capture:
            self.store.decision_ready()
        return observation, self._info(
            action=None,
            outcome=None,
            reward=RewardBreakdown(
                validity_reward=0.0,
                total_reward=0.0,
            ),
        )

    def step(self, action_index: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action_index):
            raise ValueError(f"action {action_index} is outside the action space")

        action_index = int(action_index)
        mask = self.action_masks()
        action = self.action_catalog.decode(action_index)
        if hasattr(self.store,"begin_action"):
            self.store.begin_action()
        self.step_index += 1
        terminated = False

        if not mask[action_index]:
            outcome = TransitionOutcome.INVALID
        elif action.operator is Operator.STOP:
            outcome = TransitionOutcome.STOP
            terminated = True
        else:
            outcome = self._apply(action)

        validity_reward = self.validity_reward(outcome)
        truncated = not terminated and self.step_index >= self.max_steps
        termination_reason = "stop" if terminated else "budget" if truncated else None
        step = StepRecord(
            step_index=self.step_index - 1,
            action=action,
            result=ResultSummary(
                candidate_count=len(self.candidates),
                row_counts=[candidate.row_count for candidate in self.candidates],
            ),
            validity_reward=validity_reward,
            terminated=terminated,
            truncated=truncated,
            outcome=outcome.value,
        )
        reward = self.episode_reward.evaluate(
            step,
            episode_done=terminated or truncated,
        )
        info = self._info(action, outcome, reward, termination_reason)
        self.transitions.append(info.copy())
        observation = self._observation()
        if hasattr(self.store,"finish_action"):
            self.store.finish_action(action,self.candidates,terminated or truncated)
        return observation, reward.total_reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        descriptors = [
            CandidateDescriptor(
                active=True,
                predicate_columns=candidate.predicate_columns,
            )
            for candidate in self.candidates
        ]
        return self.action_catalog.mask(descriptors, allow_stop=self.allow_stop)

    def _apply(self, action: EDAAction) -> TransitionOutcome:
        candidate = self.candidates[action.candidate_index]
        before = tuple(item.signature for item in self.candidates)
        try:
            results = self._dispatch(candidate, action)[: self.max_candidates]
        except EDAExecutionError:
            return TransitionOutcome.EXECUTION_FAILED

        if not results:
            return TransitionOutcome.EMPTY
        after = tuple(item.signature for item in results)
        if after == before:
            return TransitionOutcome.NOOP

        self.candidates = results
        return TransitionOutcome.VALID

    def _dispatch(self, candidate: CandidateSet, action: EDAAction) -> list[CandidateSet]:
        if action.operator is Operator.FACET:
            if action.column is None:
                raise EDAExecutionError("facet requires column")
            return self.store.facet(candidate, action.column, limit=self.max_candidates)
        if action.operator is Operator.NEIGHBOR:
            if action.column is None:
                raise EDAExecutionError("neighbor requires column")
            return self.store.neighbors(candidate, action.column)
        if action.operator is Operator.SUPERSET:
            return self.store.supersets(candidate)
        if action.operator is Operator.DISTRIBUTION:
            return self.store.distribution(candidate)
        raise EDAExecutionError(f"unsupported operator: {action.operator}")

    def _observation(self) -> np.ndarray:
        return self.observation_encoder.encode(
            self.candidates,
            step_index=self.step_index,
            max_steps=self.max_steps,
        )

    def _info(
        self,
        action: EDAAction | None,
        outcome: TransitionOutcome | None,
        reward: RewardBreakdown,
        termination_reason: str | None = None,
    ) -> dict[str, Any]:
        return {
            "action": action.model_dump(mode="json") if action is not None else None,
            "outcome": outcome.value if outcome is not None else None,
            "validity_reward": reward.validity_reward,
            "total_reward": reward.total_reward,
            "candidate_count": len(self.candidates),
            "row_counts": [candidate.row_count for candidate in self.candidates],
            "termination_reason": termination_reason,
        }
