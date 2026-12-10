import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecEnv

from kreda.envs.galaxy_env import GalaxyEDAEnv


def build_maskable_ppo(
    env: GalaxyEDAEnv | VecEnv,
    seed: int,
    n_steps: int = 64,
    batch_size: int = 64,
    num_workers: int | None = None,
    device: str = "cpu",
    torch_num_threads: int = 1,
) -> MaskablePPO:
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    env_workers = getattr(env, "num_envs", 1)
    actual_workers = env_workers if num_workers is None else num_workers
    if actual_workers <= 0:
        raise ValueError("num_workers must be positive")
    if env_workers != actual_workers:
        raise ValueError("num_workers must match env.num_envs")
    rollout_size = n_steps * actual_workers
    if batch_size <= 0 or batch_size > rollout_size:
        raise ValueError("batch_size must be positive and no larger than total rollout size")
    if rollout_size % batch_size != 0:
        raise ValueError("total rollout size must be divisible by batch_size")
    if torch_num_threads <= 0:
        raise ValueError("torch_num_threads must be positive")
    torch.set_num_threads(torch_num_threads)

    return MaskablePPO(
        "MlpPolicy",
        env,
        gamma=1.0,
        learning_rate=3e-4,
        n_steps=n_steps,
        batch_size=batch_size,
        ent_coef=0.01,
        seed=seed,
        device=device,
        verbose=0,
    )
