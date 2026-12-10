
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from kreda._compat import project_path

from kreda.rl.io import file_hash, verify_publication, write_json
from kreda.rl.policy_queue import Plan, completed


@dataclass(frozen=True)
class EvaluationJob:
    method: str
    seed: int | None
    checkpoint: Path | None
    output: Path

    def command(self, project, reward, episodes, seed_base):
        command = [sys.executable, '-u', str(project_path(project, 'scripts/kreda_rl.py')), 'evaluate',
                   '--config', str(project_path(project, 'configs/kreda/galaxy.yaml')),
                   '--reward', str(reward), '--episodes', str(episodes),
                   '--seed-base', str(seed_base), '--output', str(self.output)]
        if self.checkpoint:
            command += ['--checkpoint', str(self.checkpoint)]
        return command


def evaluation_jobs(experiment, output):
    jobs = [EvaluationJob('random', None, None, output / 'random')]
    for mode in ('terminal', 'potential'):
        for seed in range(5):
            checkpoint = experiment / 'policies' / mode / f'seed{seed}/checkpoints/final.zip'
            jobs.append(EvaluationJob(mode, seed, checkpoint, output / mode / f'seed{seed}'))
    return jobs


def read_result(job, reward, episodes, seed_base):
    if not job.output.exists():
        return None
    verify_publication(job.output)
    metrics = json.loads((job.output / 'metrics.json').read_text(encoding='utf-8'))
    expected = {'sessions': episodes, 'seed_base': seed_base,
                'reward_hash': file_hash(reward / 'files.json'),
                'checkpoint_sha256': file_hash(job.checkpoint) if job.checkpoint else None}
    for key, value in expected.items():
        if metrics.get(key) != value:
            raise ValueError(f'evaluation mismatch: {job.output}: {key}')
    return metrics


def summarize(records):
    summary = {}
    for method in ('random', 'terminal', 'potential'):
        rows = [r for r in records if r['method'] == method]
        expected_seeds = {None} if method == 'random' else set(range(5))
        if len(rows) != len(expected_seeds) or {r['training_seed'] for r in rows} != expected_seeds:
            raise ValueError(f'incomplete or duplicate evaluation seeds: {method}')
        result = {'runs': len(rows), 'sessions_total': sum(r['sessions'] for r in rows)}
        result['method_label'] = {'random': 'Random', 'terminal': 'WADE (without potential)',
                                  'potential': 'WADE'}[method]
        for metric in ('effective_action_rate', 'mean_reward_model_score'):
            values = [r[metric] for r in rows]
            result[metric] = {'mean': statistics.mean(values),
                              'std': statistics.stdev(values) if len(values) > 1 else None}
        summary[method] = result
    return summary


def check_training(plan):
    verify_publication(plan.reward)
    verify_publication(plan.potential)
    for job in plan.jobs:
        if not completed(plan, job):
            raise ValueError(f'training not completed: {job.output}')


def write_report(jobs, reward, output, episodes, seed_base):
    records = []
    for job in jobs:
        result = read_result(job, reward, episodes, seed_base)
        if result is None:
            raise ValueError(f'evaluation missing: {job.output}')
        records.append({'method': job.method, 'training_seed': job.seed, **result})
    summary = {'episodes_per_run': episodes, 'seed_base': seed_base,
               'methods': summarize(records),
               'scope': 'Diagnostic only: frozen trajectory reward and effective action rate; '
                        'not independent analytical quality evaluation.',
               'std_definition': 'Sample standard deviation across five training seeds. '
                                 'Random has one evaluation run; std is null.'}
    write_json(output / 'summary.json', summary)
    fields = ['method', 'training_seed', 'sessions', 'effective_action_rate',
              'mean_reward_model_score', 'checkpoint_sha256', 'reward_hash']
    with (output / 'per-seed.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(summary, indent=2), flush=True)


def run_jobs(jobs, project, reward, output, episodes, seed_base, workers):
    pending = [j for j in jobs if read_result(j, reward, episodes, seed_base) is None]
    running = []
    logs = output / 'logs'
    logs.mkdir(exist_ok=True)
    environment = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                   'OPENBLAS_NUM_THREADS': '1'}
    while pending or running:
        while pending and len(running) < workers:
            job = pending.pop(0)
            with (logs / f'{job.method}-seed{job.seed}.log').open('ab', buffering=0) as log:
                child = subprocess.Popen(job.command(project, reward, episodes, seed_base),
                                         cwd=project, env=environment, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
            running.append((job, child))
            print(f'Started evaluation {job.method}/seed{job.seed} pid={child.pid}', flush=True)
        failed = []
        for job, child in list(running):
            code = child.poll()
            if code is None:
                continue
            running.remove((job, child))
            if code:
                failed.append(f'{job.method}/seed{job.seed} exit={code}')
            elif read_result(job, reward, episodes, seed_base) is None:
                failed.append(f'{job.output}: no result saved')
            else:
                print(f'Completed evaluation {job.method}/seed{job.seed}', flush=True)
        if failed:
            
            for _, child in running:
                child.wait()
            raise RuntimeError('Evaluation failed; inspect logs: ' + '; '.join(failed))
        if pending or running:
            time.sleep(2)


def main(project):
    parser = argparse.ArgumentParser(description='Fixed evaluation of all KREDA policy seeds and one masked-random reference.')
    parser.add_argument('command', choices=['check', 'run', 'report'])
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--reward', type=Path, required=True)
    parser.add_argument('--bootstrap', type=Path, default=Path('artifacts/bootstrap'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--seed-base', type=int, default=200000)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    if args.episodes < 1 or args.jobs < 1 or args.seed_base < 0:
        parser.error('episodes/jobs must be positive; seed-base must be nonnegative')
    project = Path(project).resolve()
    experiment, reward, output = args.experiment.resolve(), args.reward.resolve(), args.output.resolve()
    plan = Plan(project, reward, experiment / 'potential', args.bootstrap.resolve(), experiment,
                os.environ.get('KREDA_BASE_RUN_PREFIX', os.environ.get('GRADE_BASE_RUN_PREFIX', 'seed')))
    check_training(plan)
    print(f'Verified all {len(plan.jobs)} trained policies and checkpoint hashes', flush=True)
    if args.command == 'check':
        return
    jobs = evaluation_jobs(experiment, output)
    if args.command == 'report':
        write_report(jobs, reward, output, args.episodes, args.seed_base)
        return
    if sys.platform != 'linux':
        parser.error('batch execution requires Linux file locking')
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    with (output / '.evaluation.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('another evaluation batch is running') from exc
        frozen = {'episodes': args.episodes, 'seed_base': args.seed_base,
                  'reward_hash': file_hash(reward / 'files.json'),
                  'config_hash': file_hash(project_path(project, 'configs/kreda/galaxy.yaml')),
                  'checkpoints': {str(j.output.relative_to(output)):
                                  file_hash(j.checkpoint) if j.checkpoint else None for j in jobs}}
        protocol = output / 'protocol.json'
        if protocol.exists():
            if json.loads(protocol.read_text()) != frozen:
                raise ValueError('evaluation protocol changed; use a new output directory')
        else:
            write_json(protocol, frozen)
        run_jobs(jobs, project, reward, output, args.episodes, args.seed_base, args.jobs)
        write_report(jobs, reward, output, args.episodes, args.seed_base)
        print(f'Completed all {len(jobs)} evaluation runs', flush=True)
