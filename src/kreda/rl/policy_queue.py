
from __future__ import annotations

import argparse
import errno
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kreda._compat import project_path

from kreda.rl.io import file_hash, verify_publication, write_json
from kreda.rl.pipeline_processes import entrypoint_names


@dataclass(frozen=True)
class Job:
    mode: str
    seed: int
    output: Path


@dataclass(frozen=True)
class Plan:
    project: Path
    reward: Path
    potential: Path
    bootstrap: Path
    output: Path
    prefix: str = 'seed'

    @property
    def jobs(self):
        return [Job(mode, seed, self.output / 'policies' / mode / f'seed{seed}')
                for mode in ('terminal', 'potential') for seed in range(5)]

    def checkpoint(self, job):
        return self.bootstrap / f'{self.prefix}{job.seed}/checkpoints/final.zip'

    def expected(self, job):
        return {
            'kind': 'grade-policy-v1', 'seed': job.seed, 'gamma': 1.0,
            'workers': 16, 'rollout_steps': 256, 'batch_size': 512,
            'new_interactions': 102400, 'actual_interactions': 102400,
            'reward': {'mode': job.mode, 'artifact_hash': file_hash(self.reward / 'files.json')},
            'potential_hash': (file_hash(self.potential / 'files.json')
                               if job.mode == 'potential' else None),
        }

    def command(self, job):
        command = [sys.executable, '-u', str(project_path(self.project, 'scripts/kreda_rl.py')),
                   'train-policy', '--config', str(project_path(self.project, 'configs/kreda/galaxy.yaml')),
                   '--reward', str(self.reward), '--mode', job.mode,
                   '--initial-checkpoint', str(self.checkpoint(job)), '--seed', str(job.seed),
                   '--workers', '16', '--backend', 'dummy', '--rollout-steps', '256',
                   '--batch-size', '512', '--timesteps', '102400', '--threads', '1',
                   '--output', str(job.output)]
        if job.mode == 'potential':
            command += ['--potential', str(self.potential)]
        return command


def completed(plan, job):
    if not job.output.exists():
        return False
    verify_publication(job.output)
    metadata = json.loads((job.output / 'run_metadata.json').read_text(encoding='utf-8'))
    for key, value in plan.expected(job).items():
        if metadata.get(key) != value:
            raise ValueError(f'completed output mismatch: {job.output}: {key}')
    checkpoint = job.output / 'checkpoints/final.zip'
    if not checkpoint.is_file() or file_hash(checkpoint) != metadata.get('checkpoint_sha256'):
        raise ValueError(f'checkpoint missing or corrupted: {checkpoint}')
    source = metadata.get('initialization', {}).get('checkpoint_sha256')
    if source != file_hash(plan.checkpoint(job)):
        raise ValueError(f'initial checkpoint mismatch: {job.output}')
    return True


@dataclass(frozen=True)
class Process:
    pid: int
    ppid: int
    start: str
    state: str
    argv: tuple[str, ...]
    cwd: Path


def read_processes(proc=Path('/proc')):
    result = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] == 'Z':
                continue
            argv = tuple(os.fsdecode(arg) for arg in
                         (entry / 'cmdline').read_bytes().split(b'\0') if arg)
            if not {'kreda_rl.py', 'run_kreda_policy_seeds.sh'} & entrypoint_names(argv):
                continue
            cwd = (entry / 'cwd').resolve(strict=True)
            result.append(Process(int(entry.name), int(fields[1]), fields[19],
                                  fields[0], argv, cwd))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as exc:
            
            try:
                current = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
                if current[0] in {'Z', 'X'}:
                    continue
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError:
                pass
            raise RuntimeError(f'cannot inspect process {entry.name}; refusing unsafe scheduling') from exc
    return result


def argument(argv, name):
    if name in argv:
        return argv[argv.index(name) + 1]
    return next((a.split('=', 1)[1] for a in argv if a.startswith(name + '=')), None)


def training_runs(processes):
    matches = {}
    for proc in processes:
        if 'train-policy' not in proc.argv:
            continue
        if 'kreda_rl.py' not in entrypoint_names(proc.argv):
            continue
        output = argument(proc.argv, '--output')
        if output:
            matches[proc.pid] = (proc, (proc.cwd / output).resolve())
    roots = {}
    for proc, output in matches.values():
        parent = matches.get(proc.ppid)
        if parent and parent[1] == output:
            continue  
        if output in roots:
            raise ValueError(f'duplicate trainers for {output}: {roots[output]}, {proc.pid}')
        roots[output] = proc.pid
    return roots


def legacy_queues(plan, processes):
    matches = []
    for proc in processes:
        argv = proc.argv
        if len(argv) != 6 or Path(argv[0]).name not in {'bash', 'sh'}:
            continue
        if (proc.cwd / argv[1]).resolve() not in {
            plan.project / 'scripts/run_kreda_policy_seeds.sh',
            plan.project / 'scripts/run_grade_policy_seeds.sh',
        }:
            continue
        if (proc.cwd / argv[5]).resolve() != plan.output:
            continue
        actual = [(proc.cwd / a).resolve() for a in argv[2:5]]
        if actual != [plan.reward, plan.potential, plan.bootstrap]:
            raise ValueError('legacy queue uses different reward/potential/bootstrap paths')
        matches.append(proc)
    return matches


def verified_legacy(plan, proc):
    current = next((p for p in read_processes() if p.pid == proc.pid), None)
    if current is None:
        return None
    if (current.start != proc.start or current.argv != proc.argv
            or current.cwd != proc.cwd or not legacy_queues(plan, [current])):
        raise RuntimeError('legacy PID changed; refusing to signal it')
    return current


def retire_legacy_posix(plan, proc):
    
    original = verified_legacy(plan, proc)
    if original is None:
        return
    
    
    try:
        os.kill(proc.pid, 19)
    except ProcessLookupError:
        return
    retired = False
    try:
        for _ in range(40):
            current = verified_legacy(plan, proc)
            if current is None:
                retired = True
                return
            if current.state == 'T':
                os.kill(proc.pid, 9)
                retired = True
                return
            time.sleep(0.05)
        raise RuntimeError('legacy shell did not stop; takeover cancelled')
    finally:
        
        if not retired and original.state != 'T':
            try:
                current = verified_legacy(plan, proc)
                if current is not None and current.state == 'T':
                    os.kill(proc.pid, 18)
            except (OSError, RuntimeError):
                pass


def retire_legacy(plan, proc):
    
    used_pidfd = False
    if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
        try:
            descriptor = os.pidfd_open(proc.pid)
            try:
                if verified_legacy(plan, proc) is None:
                    return
                
                signal.pidfd_send_signal(descriptor, 9)
                used_pidfd = True
            finally:
                os.close(descriptor)
        except ProcessLookupError:
            return
        except OSError as exc:
            if exc.errno not in {errno.ENOSYS, errno.EINVAL, errno.EPERM, errno.EOPNOTSUPP}:
                raise
    if not used_pidfd:
        print('pidfd unavailable; using verified stop/recheck shell takeover', flush=True)
        retire_legacy_posix(plan, proc)
    print(f'Retired legacy queue shell pid={proc.pid}; training children preserved', flush=True)


class Runner:
    def __init__(self, plan, jobs):
        self.plan, self.limit = plan, jobs
        self.children = {}
        self.done = set()
        self.last_status = None

    def save_status(self, status):
        self.plan.output.mkdir(parents=True, exist_ok=True)
        temporary = self.plan.output / '.policy-queue-status.tmp'
        write_json(temporary, {
            **status, 'queue_pid': os.getpid(),
            'updated_at': datetime.now(UTC).isoformat(),
        })
        temporary.replace(self.plan.output / 'policy-queue-status.json')

    def mark_stopped(self, error):
        previous = self.last_status or {'completed': len(self.done), 'total': len(self.plan.jobs),
                                        'max_jobs': self.limit}
        self.save_status({**previous, 'state': 'stopped', 'error': str(error),
                          'last_observed_active': previous.get('active'), 'active': None})

    def active(self):
        processes = read_processes()
        if legacy_queues(self.plan, processes):
            raise RuntimeError('legacy serial queue is running; use --take-over')
        return training_runs(processes)

    def launch(self, job):
        logs = self.plan.output / 'logs'
        logs.mkdir(parents=True, exist_ok=True)
        
        with (logs / f'{job.mode}-seed{job.seed}.log').open('ab', buffering=0) as log:
            child = subprocess.Popen(self.plan.command(job), cwd=self.plan.project,
                                     stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        print(f'Started {job.mode}/seed{job.seed} pid={child.pid}', flush=True)
        return child

    def tick(self):
        
        for output, child in list(self.children.items()):
            code = child.poll()
            if code is not None:
                del self.children[output]
                if code:
                    raise RuntimeError(f'training failed (exit={code}): {output}; inspect its log')
                job = next(j for j in self.plan.jobs if j.output == output)
                if not completed(self.plan, job):
                    raise RuntimeError(f'training exited without published output: {output}')
                self.done.add(output)
        active = set(self.active()) | set(self.children)
        pending = []
        
        for job in self.plan.jobs:
            if job.output in active or job.output in self.done:
                continue
            if completed(self.plan, job):
                self.done.add(job.output)
            else:
                pending.append(job)
        for job in pending[:max(0, self.limit - len(active))]:
            self.children[job.output] = self.launch(job)
            active.add(job.output)
        own = {j.output for j in self.plan.jobs}
        finished = len(self.done) == len(own) and not active & own
        status = {'completed': len(self.done), 'total': len(own),
                  'state': 'completed' if finished else 'running',
                  'active': sorted(str(p) for p in active & own),
                  'other_training_jobs': len(active - own), 'max_jobs': self.limit}
        if status != self.last_status:
            print(json.dumps(status), flush=True)
            self.last_status = status
        self.save_status(status)  
        return finished


def inspect(plan):
    verify_publication(plan.reward)
    verify_publication(plan.potential)
    for job in plan.jobs:
        if not plan.checkpoint(job).is_file():
            raise ValueError(f'missing bootstrap checkpoint: {plan.checkpoint(job)}')
    processes = read_processes()
    active = training_runs(processes)
    done = [j for j in plan.jobs if j.output not in active and completed(plan, j)]
    legacy = legacy_queues(plan, processes)
    info = {'completed': len(done), 'total': len(plan.jobs),
            'active': {str(p): pid for p, pid in active.items()},
            'legacy_queue_pids': [p.pid for p in legacy],
            'logical_cpus': os.cpu_count(),
            'affinity_cpus': len(os.sched_getaffinity(0))}
    
    for name in ('cpu.max', 'cpu.stat', 'cpu/cpu.cfs_quota_us', 'cpu/cpu.cfs_period_us'):
        path = Path('/sys/fs/cgroup') / name
        if path.is_file():
            info[name] = path.read_text().strip()
    print(json.dumps(info, indent=2), flush=True)
    return legacy


def main(project=None):
    parser = argparse.ArgumentParser(description='Bounded Linux policy queue; adopt existing trainers without changing PPO settings.')
    for name in ('reward', 'potential', 'bootstrap', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--poll-seconds', type=float, default=5)
    parser.add_argument('--take-over', action='store_true',
                        help='retire matching legacy serial shell only; preserve its trainer')
    parser.add_argument('--dry-run', action='store_true', help='inspect only; no signals or training')
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('this queue runs on Linux servers')
    if args.jobs < 1 or args.poll_seconds <= 0:
        parser.error('jobs and poll-seconds must be positive')
    plan = Plan(Path(project or Path.cwd()).resolve(), args.reward.resolve(),
                args.potential.resolve(), args.bootstrap.resolve(), args.output.resolve(),
                os.environ.get('KREDA_BASE_RUN_PREFIX', os.environ.get('GRADE_BASE_RUN_PREFIX', 'seed')))
    if args.dry_run:
        inspect(plan)
        return 0
    import fcntl

    plan.output.mkdir(parents=True, exist_ok=True)
    with (plan.output / '.policy-queue.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('another policy queue already owns this round') from exc
        runner = Runner(plan, args.jobs)
        try:
            legacy = inspect(plan)
            if legacy and not args.take_over:
                raise RuntimeError('legacy serial queue is running; use --take-over')
            for proc in legacy:
                retire_legacy(plan, proc)
            
            for _ in range(20):
                if not legacy_queues(plan, read_processes()):
                    break
                time.sleep(0.1)
            while not runner.tick():
                time.sleep(args.poll_seconds)
        except (Exception, KeyboardInterrupt) as exc:
            runner.mark_stopped(exc)
            raise
        print(f'Completed all {len(plan.jobs)} policy training jobs', flush=True)
    return 0
