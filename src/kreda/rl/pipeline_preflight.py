
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from kreda._compat import project_path
from kreda.rl.io import file_hash


def preflight(code, project):
    from kreda.baselines.sources import verify_sources
    from kreda.baselines.targets import load_targets
    from kreda.rl.config import load_store
    from kreda.rl.extra_seed_runner import preflight_extra

    code, project = Path(code), Path(project)
    manifest = code / "CODE_MANIFEST.json"
    for name, sha in json.loads(manifest.read_text()).items():
        candidate = (code / name).resolve()
        if not candidate.is_relative_to(code.resolve()) or file_hash(candidate) != sha:
            raise ValueError(f"release manifest mismatch: {name}")
    initial = project / "artifacts/grade/round1-reuse/mainline-seed0-v1"
    result = preflight_extra(project, initial, list(range(5)))
    config, store, dataset_id, _ = load_store(project_path(project, 'configs/kreda/galaxy.yaml'))
    if config.horizon != 20 or config.n_bins != 10 or config.max_candidates != 10 or config.row_limit:
        raise ValueError("expected the frozen full-table Galaxy horizon20 configuration")
    for method in ("atena", "dora"):
        verify_sources(method, code / "baseline-assets/official-sources" / method)
    targets, metadata = load_targets(code / "baseline-assets/dora-targets-official-seed0",
                                    dataset_id, store)
    if len(targets) != 13486:
        raise ValueError("expected 13486 frozen DORA targets")
    runtime = initial / "atena-recovery-v1/runtime-atena/bin/python"
    subprocess.run([str(runtime), "-c",
                    ("import sys,numpy,chainer,chainerrl; "
                     "assert sys.version_info[:2] == (3,11); assert sys.prefix != sys.base_prefix")],
                   check=True)
    result.update(context=config.context, horizon=config.horizon, max_candidates=config.max_candidates,
                  targets_sha256=metadata["targets_sha256"],
                  code_manifest_sha256=file_hash(manifest),
                  scope="all five-seed Galaxy training and development evaluation; no API")
    return result
