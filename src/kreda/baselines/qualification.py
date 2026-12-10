
import os
from pathlib import Path

from kreda.rl.pipeline_processes import option


def assess(method, metadata, seconds, expected):
    if metadata['actual_interactions'] != expected or seconds <= 0:
        raise ValueError('qualification did not complete its measured budget')
    changed = metadata['parameters_changed']
    if isinstance(changed, dict):
        changed = all(changed.values())
    updates = metadata.get('optimizer_updates', metadata.get('updates', 0))
    if not changed or updates <= 0:
        raise ValueError('qualification must include real optimizer updates')
    fps = expected / seconds
    hours = 204800 / fps / 3600
    return {'method': method, 'measured_interactions': expected, 'elapsed_seconds': seconds,
                'end_to_end_fps': fps, 'projected_seed_hours': hours,
                'within_five_hours': hours <= 5, 'optimizer_updates': updates,
                'scope': 'short-run projection including startup/save; not a completed full seed'}


def select_coordinators(processes, code, output):
    script = str(Path(code) / 'scripts/run_grade_resource_queue.py')
    default = '/root/autodl-tmp/GRADE/artifacts/grade/round1-reuse/train-dev-all-v2'
    return [p for p in processes if p['pid'] != os.getpid() and script in p['argv']
            and 'run' in p['argv'] and
            Path(option(p['argv'], '--output') or default) == Path(output)]
