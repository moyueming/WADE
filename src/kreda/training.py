from argparse import Namespace

from pydantic import ValidationError

from kreda.config import TrainingConfig


def resolve_training_config(base: TrainingConfig, args: Namespace) -> TrainingConfig:
    payload = base.model_dump()
    for field in (
        "num_workers",
        "vector_backend",
        "device",
        "n_steps_per_worker",
        "batch_size",
        "torch_num_threads",
    ):
        value = getattr(args, field, None)
        if value is not None:
            payload[field] = value
    try:
        return TrainingConfig.model_validate(payload)
    except ValidationError as error:
        raise ValueError(f"invalid parallel training configuration: {error}") from error


def resolve_total_timesteps(
    configured: int,
    override: int | None,
    training: TrainingConfig,
) -> int:
    total_timesteps = configured if override is None else override
    rollout_size = training.num_workers * training.n_steps_per_worker
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")
    if total_timesteps % rollout_size != 0:
        raise ValueError(
            f"total_timesteps must be divisible by parallel rollout size {rollout_size}"
        )
    return total_timesteps
