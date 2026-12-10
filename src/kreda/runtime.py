import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import gymnasium as gym
import yaml
from pydantic import BaseModel, ConfigDict, Field
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from kreda.config import ExperimentConfig, RewardConfig, load_experiment_config
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.envs.galaxy_store import GalaxyStore
from kreda.rewards import EpisodeReward


class GalaxyEnvironmentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str
    dataset_path: Path
    exploration_columns: list[str] = Field(min_length=1)
    n_bins: int = Field(ge=2)
    max_candidates: int = Field(ge=1)
    max_steps: int = Field(ge=1)
    allow_stop: bool = True


def load_galaxy_environment_config(path: Path) -> GalaxyEnvironmentConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return GalaxyEnvironmentConfig.model_validate(payload)


def worker_seeds(base_seed: int, num_workers: int) -> list[int]:
    if num_workers <= 0:
        raise ValueError("num_workers must be positive")
    return [base_seed + rank for rank in range(num_workers)]


def build_vector_environment(
    *,
    store: GalaxyStore,
    max_steps: int,
    max_candidates: int,
    allow_stop: bool = True,
    num_workers: int,
    base_seed: int,
    vector_backend: Literal["dummy", "subproc"],
    experiment: ExperimentConfig | None = None,
    reward_config: RewardConfig | None = None,
) -> VecEnv:
    seeds = worker_seeds(base_seed, num_workers)
    factories = [
        _environment_factory(
            store=store,
            max_steps=max_steps,
            max_candidates=max_candidates,
            allow_stop=allow_stop,
            worker_seed=seed,
            experiment=experiment,
            reward_config=reward_config,
        )
        for seed in seeds
    ]
    if vector_backend == "dummy":
        vector_env: VecEnv = DummyVecEnv(factories)
    elif vector_backend == "subproc":
        if sys.platform != "linux":
            raise RuntimeError(
                "subproc with a shared Galaxy store requires Linux fork; "
                "use vector_backend=dummy for local Windows debugging"
            )
        if num_workers < 2:
            raise ValueError("subproc requires at least 2 workers")
        vector_env = SubprocVecEnv(factories, start_method="fork")
    else:
        raise ValueError(f"unsupported vector backend: {vector_backend}")
    vector_env.seed(base_seed)
    return vector_env


def _environment_factory(
    *,
    store: GalaxyStore,
    max_steps: int,
    max_candidates: int,
    allow_stop: bool,
    worker_seed: int,
    experiment: ExperimentConfig | None,
    reward_config: RewardConfig | None,
) -> Callable[[], gym.Env]:
    def make_environment() -> gym.Env:
        return _build_single_environment(
            store=store,
            max_steps=max_steps,
            max_candidates=max_candidates,
            allow_stop=allow_stop,
            worker_seed=worker_seed,
            experiment=experiment,
            reward_config=reward_config,
        )

    return make_environment


def _build_single_environment(
    *,
    store: GalaxyStore,
    max_steps: int,
    max_candidates: int,
    allow_stop: bool,
    worker_seed: int,
    experiment: ExperimentConfig | None = None,
    reward_config: RewardConfig | None = None,
) -> gym.Env:
    if experiment is not None:
        if reward_config is not None:
            raise ValueError("pass experiment or reward_config, not both")
        reward_config = experiment.reward

    base = GalaxyEDAEnv(
        store,
        max_steps=max_steps,
        max_candidates=max_candidates,
        allow_stop=allow_stop,
        episode_reward=_build_episode_reward(reward_config),
    )
    env = base
    env.reset(seed=worker_seed)
    return env


def build_galaxy_environment(
    experiment_path: Path,
    *,
    row_limit: int | None = None,
    dataset_path_override: Path | None = None,
) -> tuple[ExperimentConfig, GalaxyEDAEnv, Path]:
    experiment_path = Path(experiment_path).resolve()
    experiment = load_experiment_config(experiment_path)
    environment_path = (experiment_path.parent / experiment.env_config).resolve()
    environment_config = load_galaxy_environment_config(environment_path)

    expected_columns = list(GalaxyStore.exploration_columns)
    if environment_config.exploration_columns != expected_columns:
        raise ValueError("exploration_columns must match the canonical Galaxy column order")

    project_root = environment_path.parents[2]
    dataset_path = (
        Path(dataset_path_override).resolve()
        if dataset_path_override is not None
        else (project_root / environment_config.dataset_path).resolve()
    )
    store = GalaxyStore.from_csv(
        dataset_path,
        n_bins=environment_config.n_bins,
        row_limit=row_limit,
    )
    env = _build_single_environment(
        store=store,
        max_steps=environment_config.max_steps,
        max_candidates=environment_config.max_candidates,
        allow_stop=environment_config.allow_stop,
        worker_seed=0,
        experiment=experiment,
    )
    return experiment, env, dataset_path


def _build_episode_reward(reward_config: RewardConfig | None) -> EpisodeReward | None:
    if reward_config is None:
        return None
    return EpisodeReward(mode=reward_config.mode, lambda_validity=reward_config.lambda_validity)
