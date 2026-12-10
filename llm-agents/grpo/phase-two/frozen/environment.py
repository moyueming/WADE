from __future__ import annotations

import gymnasium as gym
import numpy as np

from kreda.rl.evidence import EvidenceExtractor
from kreda.rl.schema import EvidenceStep


def shaped_reward(mode, terminal_score, previous, current, done):
    if mode == "terminal":
        return float(terminal_score) if done else 0.0
    if mode == "potential":
        return (float(terminal_score) if done else float(current)) - float(previous)
    raise ValueError(f"unknown reward mode: {mode}")


class EvidenceEnv(gym.Wrapper):
    def __init__(self, env, *, context, reward_model=None, potential=None, mode="terminal"):
        super().__init__(env)
        self.context = context
        if hasattr(env.store,"capture"):
            env.store.capture=True
        self.extractor = EvidenceExtractor(env.store)
        self.reward_model = reward_model
        self.potential = potential
        if mode not in {"terminal", "potential"}:
            raise ValueError("KREDA supports terminal or potential rewards")
        self.mode = mode
        if mode == "potential" and reward_model is not None and potential is None:
            raise ValueError("potential reward requires an independently fitted potential")
        self.steps = []
        self.seen = set()
        self.root = self.extractor.region(env.store.root())
        self.previous = 0.0

    def action_masks(self):
        return self.env.action_masks()

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.steps = []
        self.seen = {self.root.region_id}
        self.previous = (
            self.potential.score([], self.root, self.context)
            if self.reward_model is not None and self.mode == "potential"
            else 0.0
        )
        if hasattr(self.env.store,"decision_ready"):
            self.env.store.decision_ready()
        return observation, info

    def step(self, action_index):
        action = self.env.action_catalog.decode(int(action_index))
        source = (
            self.env.candidates[action.candidate_index]
            if action.candidate_index < len(self.env.candidates)
            else None
        )
        observation, reward, terminated, truncated, info = self.env.step(action_index)
        
        
        if truncated and self.env.step_index >= self.env.max_steps:
            terminated, truncated = True, False
            info = {**info, "terminated": True, "truncated": False}
        evidence = EvidenceStep(
            step_index=self.env.step_index - 1,
            action=action,
            outcome=info["outcome"],
            source=self.extractor.region(source) if source is not None else None,
            results=[
                self.extractor.relative_region(c, source, self.seen) for c in self.env.candidates
            ],
        )
        self.steps.append(evidence)
        self.seen.update(r.region_id for r in evidence.results)
        done = terminated or truncated
        if self.reward_model is not None:
            
            score = (
                self.reward_model.score(self.steps, self.root, self.context)
                if done
                else 0.0
            )
            current = (
                self.potential.score(self.steps, self.root, self.context)
                if self.mode == "potential" and not done
                else score
            )
            reward = shaped_reward(self.mode, score, self.previous, current, done)
            self.previous = current
            if not np.isfinite(reward):
                raise ValueError("nonfinite learned reward")
            info = {**info, "grade_reward": reward, "grade_score": score if done else None}
        if not done and hasattr(self.env.store,"decision_ready"):
            self.env.store.decision_ready()
        return observation, reward, terminated, truncated, {**info, "evidence": evidence}
