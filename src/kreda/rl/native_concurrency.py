
import copy
import json
import os
from pathlib import Path

from kreda.rl.io import file_hash
from kreda.rl.pipeline_plan import model_id
from kreda.rl.pipeline_processes import option
from kreda.rl.resource_queue import verify_release


def execution_tasks(tasks):
    expected = ({f'source-ppo-{s}' for s in range(5)}
                | {f'train-{m}-{s}' for s in range(5) for m in ('grade', 'terminal', 'atena', 'dora')}
                | {f'development-{m}-{s}' for s in range(5)
                   for m in ('ppo', 'grade', 'terminal', 'atena', 'dora', 'random')})
    if len(tasks) != 55 or {t['id'] for t in tasks} != expected:
        raise ValueError('expected the saved 55-node graph')
    result = copy.deepcopy(tasks)
    for task in result:
        kind, method, seed = task['kind'], task['method'], task['seed']
        if kind == 'source':
            dependencies = []
        elif kind == 'development':
            dependencies = [] if method == 'random' else [model_id(method, seed)]
        elif method in {'atena', 'dora'}:
            dependencies = [f'development-{method}-0'] if seed else []
        else:
            dependencies = [model_id('ppo', seed)]
        if task['depends'] != dependencies:
            raise ValueError(f'unrecognized dependencies for {task["id"]}')
        if kind == 'train' and method in {'atena', 'dora'}:
            task['depends'] = []
    return result


def select_controller(processes, code, output):
    script = str(Path(code) / 'scripts/run_grade_native_restart.py')
    default = '/root/autodl-tmp/GRADE/artifacts/grade/round1-reuse/train-dev-native-v3'
    return [p for p in processes if p['pid'] != os.getpid() and script in p['argv']
            and 'run' in p['argv']
            and Path(option(p['argv'], '--output') or default) == Path(output)]


def load_native_plan(output):
    output = Path(output).resolve()
    plan = json.loads((output / 'plan.json').read_text(encoding='utf-8'))
    if plan.get('version') != 'galaxy-native-restart-r13':
        raise ValueError('requires the existing r13 native queue')
    execution_tasks(plan['tasks'])
    if {Path(t['output_root']).resolve() for t in plan['tasks']} != {output}:
        raise ValueError('task output scope differs from requested queue')
    migration = plan['migration']
    native = Path(migration['native_code'])
    verify_release(native, migration['native_manifest_sha256'])
    native_tasks = [t for t in plan['tasks'] if t['method'] in {'atena', 'dora'}]
    if any(Path(t['code']) != native or t.get('execution_backend') != 'cached-v2'
           or not t.get('fresh_native') or t['candidates'] for t in native_tasks):
        raise ValueError('native tasks must retain isolated r13 cached-v2 execution')
    other_codes = {t['code'] for t in plan['tasks'] if t['method'] not in {'atena', 'dora'}}
    if len(other_codes) != 1:
        raise ValueError('unexpected nonnative code snapshots')
    verify_release(other_codes.pop(), plan['provenance']['code_manifest_sha256'])
    previous = Path(migration['previous'])
    if file_hash(previous / 'plan.json') != migration['previous_plan_sha256']:
        raise ValueError('previous scientific plan changed')
    if not (output / 'status.json').exists():
        raise ValueError('r13 initial status missing; wait for initial handoff')
    return plan, native, previous


def verify_r13_controller(code):
    expected = {
        'scripts/run_grade_native_restart.py': 'd56bab73460acb448b6b7bf81a3792a7cc31ebc1757e931bd5e06e9f63b00cb9',
        'src/grade/rl/pipeline_scheduler.py': '733011b36cd09fb32e91662eee3d4e74d33f1e393acd209f42590c1fd60e4ab8',
        'src/grade/rl/native_restart.py': '63141e921ef0281fca8f16bddd8d3b3d070ed4e5ad5a37781a36526e8c38ed38',
    }
    for name, sha in expected.items():
        if file_hash(Path(code) / name) != sha:
            raise ValueError(f'unverified r13 shutdown behavior: {name}')
