
import os
import json
import math
from pathlib import Path

from kreda.rl.io import file_hash
from kreda.rl.native_restart import migrate
from kreda.rl.pipeline_processes import option
from kreda.rl.pipeline_scheduler import admission
from kreda.rl.resource_queue import verify_release
from kreda.rl.extra_seed_runner import sample_resources

CONTROLLERS = {
    'run_grade_sequential_native.py': '3a6aec950235296be120c3fc32acbc77e41522cc5a710a2233c8d60f4bc3498f',
    'run_grade_native_restart.py': 'd56bab73460acb448b6b7bf81a3792a7cc31ebc1757e931bd5e06e9f63b00cb9',
    'run_grade_native_concurrency.py': '7e41f332ff1da99101a1b19507ddfa063dfc0b0962df624e39cd28918fd67a19',
    'run_grade_shared_native_cpu.py': '20d53caeb48c2faf3078c554146a5ad985958c602efdb57d46ace24fe6ae38b9',
}
R19_CONTROLLER = 'ba584f965c8e13e936f3119d99a8c4e9333014940e93954873fc2aa997fe9a40'
R20_CONTROLLER = 'eae94154316e68780cc9f7a6dc73c6ff59871a6bb5250e0b2e77e4bb5d681b27'


def choose_atena_scheduling(report):
    if (report.get('status') != 'PARALLEL_CHECK_DONE' or not report.get('observations_exact')
            or report.get('reward_tolerance', 1) > 1e-12):
        raise ValueError('parallel replay not verified')
    rows = {r['label']: r for r in report['results']}
    if set(rows) != {'baseline-24', 'reuse-static-24', 'dynamic-24'}:
        raise ValueError('requires baseline, reuse-static and dynamic measurements')
    for row in rows.values():
        if (row['processes'] != 24 or row['interactions'] != 1280 or row['rows'] < 1
                or row['rows'] != rows['baseline-24']['rows']
                or not math.isfinite(row['rollout_seconds']) or row['rollout_seconds'] <= 0):
            raise ValueError('incompatible or invalid parallel measurement')
    
    return ('dynamic-slots' if rows['dynamic-24']['rollout_seconds'] <
            .95 * rows['reuse-static-24']['rollout_seconds'] else 'static-shards')


def migrate_sequential(plan, states, code, output):
    new, status = migrate(plan, states, code, output)
    tasks = {t['id']: t for t in new['tasks']}
    dependency = [t['id'] for t in new['tasks'] if t['method'] not in {'atena', 'dora'}]
    for method in ['atena', 'dora']:
        for seed in range(5):
            train = tasks[f'train-{method}-{seed}']
            train['depends'] = dependency
            if method == 'atena':
                train['atena_env_processes'] = 1
                train['encoded_statistics'] = True
                train['encoded_implementation'] = 'immutable-root-codes-v2-reuse'
                train['dynamic_slots'] = False
            else:
                train.update(dora_workers=1, dora_torch_threads=1, dora_parallel_networks=False)
            development = f'development-{method}-{seed}'
            tasks[development]['depends'] = [train['id']]
            dependency = [development]
    new.update(version='galaxy-sequential-native-single-worker', resources={
        'cpu_limit': 32, 'max_native_jobs': 1, 'atena_env_processes': 1,
        'dora_workers': 1, 'order': 'ATENA seed0-4, then DORA seed0-4; evaluation after each seed'})
    return new, status


def serial_admission(task, active, sample, *, cpu_limit=32):
    if task['method'] in {'atena', 'dora'} and active:
        return 'waiting for current job: one native seed/evaluation at a time'
    return admission(task, active, sample, cpu_limit=cpu_limit)


def serial_resources(cgroup=Path('/sys/fs/cgroup'), probe=sample_resources):
    sample = probe()
    
    
    path = cgroup / 'memory.stat'
    values = dict(line.split() for line in path.read_text().splitlines()) if path.exists() else {}
    reclaimable = max(0., min(int(values.get('inactive_file', 0)) / 1024**3,
                             sample['memory_used_gib']))
    return {**sample, 'raw_available_gib': sample['available_gib'],
            'reclaimable_file_gib': reclaimable,
            'available_gib': sample['available_gib'] + reclaimable}


def select_old_controllers(processes, output):
    default = Path('/root/autodl-tmp/GRADE/artifacts/grade/round1-reuse/train-dev-native-v3')
    def default_output(process):
        scripts = [Path(a) for a in process['argv'] if Path(a).name == 'run_grade_sequential_native.py']
        if not scripts:
            return default
        if scripts[0].is_file() and file_hash(scripts[0]) == R20_CONTROLLER:
            return default.parent / 'train-dev-native-encoded-v7'
        return default.parent / ('train-dev-native-24-v6' if scripts[0].is_file()
                                 and file_hash(scripts[0]) == R19_CONTROLLER else 'train-dev-native-serial-v4')
    return [p for p in processes if p['pid'] != os.getpid() and 'run' in p['argv']
            and any(Path(a).name in CONTROLLERS for a in p['argv'])
            and Path(option(p['argv'], '--output') or default_output(p)) == Path(output)]


def verify_old_controllers(processes):
    for process in processes:
        script = Path(next(a for a in process['argv'] if Path(a).name in CONTROLLERS))
        code = script.parent.parent
        verify_release(code)
        accepted = {CONTROLLERS[script.name]}
        if script.name == 'run_grade_sequential_native.py':
            accepted.add(R19_CONTROLLER)
            accepted.add(R20_CONTROLLER)
        if file_hash(script) not in accepted:
            raise ValueError(f'unknown old controller: {script}; no process stopped')
        if file_hash(code / 'src/grade/rl/native_restart.py') != \
                '63141e921ef0281fca8f16bddd8d3b3d070ed4e5ad5a37781a36526e8c38ed38':
            raise ValueError('unknown native handoff implementation')
        if file_hash(code / 'src/grade/rl/pipeline_scheduler.py') not in {
                'c97919d1206fe74e14057e441c974f36bb5469c1e157e8dfae92feb0b51ba3b1',
                'a66f8bf6868c41deb2c19522008e1307a46986e3d6b61b76637c4b076fc8f12b',
                '733011b36cd09fb32e91662eee3d4e74d33f1e393acd209f42590c1fd60e4ab8',
                'f07b7b0e2149e0a55c4c710d0728a5216a74f584795648cb78be60d1deedbfb8'}:
            raise ValueError('unknown scheduler shutdown implementation')


def load_previous_sequential(output):
    from kreda.rl.native_concurrency import load_native_plan
    output = Path(output).resolve()
    plan = json.loads((output / 'plan.json').read_text(encoding='utf-8'))
    
    
    if plan.get('version') == 'galaxy-native-restart-r13':
        original, code, ancestor = load_native_plan(output)
        return original, code, [ancestor]
    versions = {'galaxy-sequential-native-r17': 16, 'galaxy-sequential-native-r19': 24,
                'galaxy-sequential-native-r20': 24}
    if plan.get('version') not in versions:
        raise ValueError('requires the saved r13/r15 native queue or r17/r19/r20 serial queue')
    workers = versions[plan['version']]
    migration = plan['sequential_migration']
    code = Path(migration['code'])
    verify_release(code, migration['manifest_sha256'])
    parent = Path(migration['previous'])
    if file_hash(parent / 'plan.json') != migration['previous_plan_sha256']:
        raise ValueError('r17 ancestor plan changed')
    original, _, ancestors = load_previous_sequential(parent)
    if len(plan['tasks']) != 55 or {t['id'] for t in plan['tasks']} != {t['id'] for t in original['tasks']}:
        raise ValueError('unexpected r17 task graph')
    if plan['provenance'] != original['provenance']:
        raise ValueError('r17 frozen protocol changed')
    for task in plan['tasks']:
        if Path(task['output_root']).resolve() != output:
            raise ValueError('r17 output scope mismatch')
        if task['method'] in {'atena', 'dora'}:
            if Path(task['code']) != code or task['candidates']:
                raise ValueError('r17 native source changed')
            if task['kind'] == 'train' and task.get(
                    'atena_env_processes' if task['method'] == 'atena' else 'dora_workers') != workers:
                raise ValueError('r17 worker count changed')
    if not (output / 'status.json').exists():
        raise ValueError('r17 initial handoff not finished')
    return plan, code, [parent, *ancestors]
