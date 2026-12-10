
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from kreda.baselines.sources import verify_sources


def run_atena(interpreter, source_root, config_path, *, output, mode, checkpoint=None,
              episodes=100, seed_base=200000, allow_smoke=False):
    if mode not in {"train", "evaluate"}:
        raise ValueError("ATENA mode must be train or evaluate")
    verify_sources("atena", source_root)
    if Path(output).exists():
        raise FileExistsError(output)
    
    command = [str(Path(interpreter).absolute()), "-m", "kreda.baselines.atena_worker", mode,
               "--sources", str(Path(source_root).resolve()), "--config", str(Path(config_path).resolve()),
               "--output", str(Path(output).resolve()), "--episodes", str(episodes),
               "--seed-base", str(seed_base)]
    if checkpoint:
        command.extend(["--checkpoint", str(Path(checkpoint).resolve())])
    if allow_smoke:
        command.append("--allow-smoke")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    environment["PYTHONHASHSEED"] = "0"
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    subprocess.run(command, env=environment, check=True)
