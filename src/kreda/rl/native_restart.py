
from __future__ import annotations

import copy
import json
import os
import signal
import time
from pathlib import Path

from kreda.baselines.qualification import select_coordinators
from kreda.rl.io import file_hash
from kreda.rl.pipeline_handoff import same_process, signal_bound
from kreda.rl.pipeline_processes import entrypoint_names, option, process_table
from kreda.rl.resource_queue import coordinators, verify_r10_controller, verify_release


def migrate(plan, states, code, output):
    result, status = copy.deepcopy(plan), copy.deepcopy(states)
    for task in result['tasks']:
        task['output_root'] = str(output)
        name = task['id']
        if task['method'] in {'atena', 'dora'}:
            task.pop('fresh_atena', None)
            task.update(code=str(code), candidates=[], fresh_native=True,
                        execution_backend='cached-v2')
            status[name] = {'state': 'pending', 'attempts': [], 'attempt_limit': 2}
        else:
            old = states[name]
            paths = [a['path'] for a in reversed(old.get('attempts', []))]
            if old.get('receipt'):
                paths.insert(0, old['receipt']['path'])
            task['candidates'] = list(dict.fromkeys([*paths, *task['candidates']]))
    result.update(version='galaxy-native-restart-r13', resources={
        'cpu_limit': 31, 'max_active_jobs': 6, 'atena_env_processes': 8,
        'atena_reserved_cpus': 8, 'dora_reserved_cpus': 6})
    return result, status


def native_roots(tasks, states, processes):
    paths = {'atena': set(), 'dora': set()}
    for task in tasks:
        if task['method'] in paths:
            values = paths[task['method']]
            values.update(task['candidates'])
            old = states.get(task['id'], {})
            values.update(a['path'] for a in old.get('attempts', []))
            if old.get('receipt'):
                values.add(old['receipt']['path'])
    selected = []
    for process in processes:
        args = process['argv']
        if process['pid'] == os.getpid():
            continue
        names = entrypoint_names(args)
        for method, outputs in paths.items():
            launcher = ('kreda_baselines.py' in names and
                        bool({f'train-{method}', f'evaluate-{method}'} & set(args)))
            worker = (method == 'atena' and bool({'grade.baselines.atena_worker', 'kreda.baselines.atena_worker'} & set(args))
                      and bool({'train', 'evaluate'} & set(args)))
            if (launcher or worker) and option(args, '--output') in outputs:
                selected.append(process)
    return selected


def descendants(roots, processes):
    found = {p['pid']: p for p in roots if any(same_process(p, live) for live in processes)}
    while True:
        added = [p for p in processes if p.get('ppid') in found and p['pid'] not in found]
        if not added:
            break
        found.update({p['pid']: p for p in added})
    for process in found.values():
        if process['pid'] == os.getpid() or 'kreda_rl.py' in entrypoint_names(process['argv']):
            raise ValueError('nonnative worker inside native tree; no signals sent')
    return list(found.values())


def controller_targets(processes, task_code, queue_code, project, previous):
    targets = coordinators(processes, task_code, project, previous)
    targets += select_coordinators(processes, queue_code, previous)
    if any('qualify_native_baselines.py' in {Path(a).name for a in p['argv']}
           and 'run' in p['argv'] for p in processes):
        raise ValueError('r12 qualification is active; let it finish before native takeover')
    return list({p['pid']: p for p in targets}.values())


def verify_controllers(targets, task_code, queue_code):
    
    if any(str(Path(task_code) / 'scripts/run_grade_full_pipeline.py') in p['argv'] for p in targets):
        verify_r10_controller(task_code)
    if any(str(Path(queue_code) / 'scripts/run_grade_resource_queue.py') in p['argv'] for p in targets):
        verify_release(queue_code)
        for name, sha in {
            'scripts/run_grade_resource_queue.py': '87c9dd67bc097a087f087f86d424752ac4995ffb8b5f09e8b4a113f13fcf4feb',
            'src/grade/rl/pipeline_scheduler.py': '8ff81a14fbb00fba46cb0b650ce753a999c08ff28e1c9d0ce9a6a7331d0ac866',
        }.items():
            if file_hash(Path(queue_code) / name) != sha:
                raise ValueError(f'unverified coordinator: {queue_code}/{name}')


def stop_targets(targets, audit, *, native=False, probe=process_table,
                 send=signal_bound, pause=time.sleep, grace=20):
    
    def emit(process, sig):
        sent = send(process, sig, probe)
        with Path(audit).open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'time': time.time(), 'pid': process['pid'],
                                     'start_ticks': process['start_ticks'],
                                     'signal': int(sig), 'sent': sent,
                                     'scope': 'native' if native else 'controller'}) + '\n')
    frozen = []
    if native:
        targets = descendants(targets, probe())  
        try:
            while True:
                for process in targets:
                    if not any(same_process(process, p) for p in frozen):
                        emit(process, signal.SIGSTOP)
                        frozen.append(process)
                deadline = time.monotonic() + 10
                while any(current.get('process_state') not in {'T', 't'}
                          for current in probe()
                          if any(same_process(p, current) for p in frozen)):
                    if time.monotonic() >= deadline:
                        raise RuntimeError('native tree did not freeze; no termination attempted')
                    pause(.05)
                expanded = descendants(targets, probe())
                if len(expanded) == len(targets):
                    break
                targets = expanded
        except BaseException:
            for process in frozen:
                emit(process, signal.SIGCONT)
            raise
    try:
        for process in targets:
            emit(process, signal.SIGTERM)
    finally:
        for process in frozen:
            emit(process, signal.SIGCONT)
    def remaining():
        table = probe()
        return [p for p in targets if any(same_process(p, current) for current in table)]
    deadline = time.monotonic() + grace
    while remaining() and time.monotonic() < deadline:
        pause(.5)
    if remaining() and native:
        for process in remaining():
            emit(process, signal.SIGKILL)
        deadline = time.monotonic() + 10
        while remaining() and time.monotonic() < deadline:
            pause(.5)
    if remaining():
        raise RuntimeError('selected processes did not exit; no replacement queue started')
