
import os
from collections import deque
from pathlib import Path

from kreda.rl.extra_seed_runner import sample_resources
from kreda.rl.io import file_hash
from kreda.rl.pipeline_processes import option
from kreda.rl.pipeline_scheduler import admission, requirements
from kreda.rl.resource_queue import verify_release


def shared_admission(task, active, sample, *, cpu_limit=31):
    if task['method'] not in {'atena', 'dora'}:
        return admission(task, active, sample, cpu_limit=cpu_limit)
    if len(active) >= 6:
        return 'waiting for six-job capacity'
    cpus, memory = requirements(task)
    threshold = min(cpu_limit, 28)
    if sample['cores'] + cpus > threshold:
        return f"waiting for measured CPU: recent_peak={sample['cores']:.1f}, new={cpus}, limit={threshold}"
    if sample['available_gib'] < memory + 8:
        return f"waiting for memory: recent_free={sample['available_gib']:.1f}, need={memory + 8} GiB"
    if task['kind'] == 'train':
        count = sum(t['kind'] == 'train' and t['method'] == task['method'] for t in active)
        if count >= {'atena': 2, 'dora': 4}[task['method']]:
            return f"waiting for {task['method']} training capacity"
    return None


class ConservativeSamples:
    def __init__(self, probe=sample_resources):
        self.probe = probe
        self.recent = deque(maxlen=6)

    def __call__(self):
        
        for _ in range(3 if not self.recent else 1):
            self.recent.append(self.probe())
        latest = self.recent[-1]
        return {**latest, 'latest_cores': latest['cores'],
                'latest_available_gib': latest['available_gib'],
                'cores': max(s['cores'] for s in self.recent),
                'available_gib': min(s['available_gib'] for s in self.recent),
                'sample_count': len(self.recent)}


def r14_controllers(processes, code, output):
    script = str(Path(code) / 'scripts/run_grade_native_concurrency.py')
    default = '/root/autodl-tmp/GRADE/artifacts/grade/round1-reuse/train-dev-native-v3'
    return [p for p in processes if p['pid'] != os.getpid() and script in p['argv']
            and 'run' in p['argv']
            and Path(option(p['argv'], '--output') or default) == Path(output)]


def verify_r14_controller(code):
    verify_release(code)
    for name, sha in {
        'scripts/run_grade_native_concurrency.py': '7e41f332ff1da99101a1b19507ddfa063dfc0b0962df624e39cd28918fd67a19',
        'src/grade/rl/pipeline_scheduler.py': '733011b36cd09fb32e91662eee3d4e74d33f1e393acd209f42590c1fd60e4ab8',
    }.items():
        if file_hash(Path(code) / name) != sha:
            raise ValueError(f'unverified r14 shutdown behavior: {name}')
