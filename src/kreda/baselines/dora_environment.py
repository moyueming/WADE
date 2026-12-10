
from __future__ import annotations

import numpy as np

from kreda.baselines.dora_reward import Familiarity
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.environment import EvidenceEnv
from kreda.rl.io import canonical


class DoraEnvironment:
    def __init__(self, store, targets, *, horizon=20, context=None, execution_backend="reference",
                 target_index=None):
        self.target_index = None
        if execution_backend == "cached-v2":
            from kreda.baselines.dora_execution import ExecutionStore, TargetIndex
            store = ExecutionStore(store)
            self.target_index = target_index or TargetIndex(store, targets)
        elif execution_backend != "reference":
            raise ValueError("unknown DORA execution backend")
        self.store = store
        self.base = GalaxyEDAEnv(store, max_steps=horizon, max_candidates=10, allow_stop=False)
        if execution_backend == 'cached-v2':
            from kreda.baselines.dora_execution import CachedObservation
            self.base.observation_encoder = CachedObservation(store, 10)
        self.env = (EvidenceEnv(self.base, context=context) if context is not None else self.base)
        self.reward = Familiarity(targets)
        self.width = 1 + 3 * len(store.exploration_columns)
        self.operation_dim = 2 + 2 * len(store.exploration_columns)

    def reset(self, seed=None):
        self.env.reset(seed=seed)
        self.reward.reset()
        self.initial = True
        self.last_info = None
        
        return np.full(self.width * 10, -1., dtype=np.float64)

    def encode(self, candidate):
        state = [candidate.row_count]
        predicates = dict(candidate.signature)
        for column in self.store.exploration_columns:
            counts = self.store.bin_counts(candidate, column)
            positive = counts[counts > 0]
            p = positive / positive.sum() if len(positive) else positive
            state.extend([predicates.get(column, -1), len(positive), float(-(p * np.log(p)).sum())])
        return np.asarray(state, dtype=np.float64)

    def state(self):
        if self.initial:
            return np.full(self.width * 10, -1., dtype=np.float64)
        values = [self.encode(c) for c in self.base.candidates]
        values.extend([np.full(self.width, -1.)] * (10 - len(values)))
        return np.concatenate(values)

    def operation_state(self, set_index):
        return self.encode(self.base.candidates[set_index])

    def set_mask(self):
        return np.arange(10) < len(self.base.candidates)

    def operation_mask(self, set_index):
        start = 1 + set_index * self.operation_dim
        return self.base.action_masks()[start:start + self.operation_dim]

    def step(self, set_index, operation_index):
        if not self.set_mask()[set_index] or not self.operation_mask(set_index)[operation_index]:
            raise ValueError("illegal DORA set/operator pair")
        source = self.base.candidates[set_index]
        action_index = 1 + set_index * self.operation_dim + operation_index
        action = self.base.action_catalog.decode(action_index)
        key = canonical([source.signature, action.operator.value, action.column])
        _, _, terminated, truncated, info = self.env.step(action_index)
        self.last_info = info
        reward = 0.
        if info["outcome"] not in {"empty", "execution_failed", "invalid"}:
            self.initial = False
            for candidate in self.base.candidates:
                if self.target_index is not None:
                    reward += self.target_index.score(self.reward, candidate)
                else:
                    reward += self.reward.score(self.store.object_ids.iloc[candidate.row_indices],
                                                is_root=not candidate.predicates)
        return self.state(), reward, terminated or truncated, key
