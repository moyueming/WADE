from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from sb3_contrib import MaskablePPO

from kreda.contracts import (
    EDAAction,
    ResultSummary,
    Session,
    StepRecord,
)
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.sessions.identity import with_session_identity


class MaskedPolicy(Protocol):
    policy_type: str
    checkpoint: str | None

    def predict(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool,
    ) -> int: ...


class RandomMaskedPolicy:
    policy_type = "random"
    checkpoint = None

    def __init__(self, seed: int) -> None:
        self._random = np.random.default_rng(seed)

    def predict(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool,
    ) -> int:
        del observation, deterministic
        valid_actions = np.flatnonzero(action_mask)
        if valid_actions.size == 0:
            raise RuntimeError("the environment exposed no valid action")
        return int(self._random.choice(valid_actions))


class StableBaselinesMaskedPolicy:
    def __init__(
        self,
        model: MaskablePPO,
        checkpoint: str,
        *,
        policy_type: str = "maskable_ppo",
        observation_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.model = model
        self.checkpoint = checkpoint
        self.policy_type = policy_type
        self.observation_transform = observation_transform or (lambda value: value)

    def predict(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool,
    ) -> int:
        action, _ = self.model.predict(
            self.observation_transform(observation),
            action_masks=action_mask,
            deterministic=deterministic,
        )
        return int(action)


def generate_session(
    env: GalaxyEDAEnv,
    policy: MaskedPolicy,
    seed: int,
    deterministic: bool = True,
    identity_namespace: str | None = None,
) -> Session:
    observation, _ = env.reset(seed=seed)
    records: list[StepRecord] = []
    termination_reason = "environment_error"

    for step_index in range(env.max_steps):
        action_index = policy.predict(
            observation,
            env.action_masks(),
            deterministic=deterministic,
        )
        observation, _reward, terminated, truncated, info = env.step(action_index)
        records.append(
            StepRecord(
                step_index=step_index,
                action=EDAAction.model_validate(info["action"]),
                result=ResultSummary(
                    candidate_count=info["candidate_count"],
                    row_counts=info["row_counts"],
                ),
                validity_reward=info["validity_reward"],
                terminated=terminated,
                truncated=truncated,
                outcome=info["outcome"],
            )
        )
        if terminated or truncated:
            termination_reason = info["termination_reason"]
            break

    session = Session(
        session_id="pending",
        dataset="galaxy",
        dataset_version=env.store.dataset_version,
        environment_version=env.environment_version,
        policy_type=policy.policy_type,
        policy_checkpoint=policy.checkpoint,
        seed=seed,
        steps=records,
        termination_reason=termination_reason,
    )
    return with_session_identity(
        session,
        identity_namespace=identity_namespace,
    )
