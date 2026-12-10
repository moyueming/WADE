import argparse
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from kreda.rl.io import file_hash, read_jsonl, verify_publication, write_json
from kreda.rl.release_feedback import check_materials, read_json, run_expert, verify_fit
from kreda.rl.release_protocol import (
    EVALUATION_EPISODES, FEEDBACK_ROUNDS, HORIZON, POLICY_STEPS, TRAINING_SEEDS,
    cpu_environment, evaluation_seed_base, training_window, validate_evaluation_blocks,
)

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'configs/kreda/galaxy.yaml'
NATIVE = ROOT / 'native-baselines/run.py'
CPU = ROOT / 'cpu-baselines'
CPU_METHODS = ('ppo', 'a2c')
NATIVE_METHODS = ('dora', 'atena')


def evaluation_settings():
    return [(seed, evaluation_seed_base(seed), EVALUATION_EPISODES) for seed in TRAINING_SEEDS]


def native_actions(phase):
    action = {'controls': 'control', 'refine': 'finish'}.get(phase, phase)
    return [(method, action) for method in NATIVE_METHODS]


def run(script, *args, environment=None):
    env = cpu_environment()
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(ROOT.parent / 'src'), env.get('PYTHONPATH')]))
    env.update(environment or {})
    subprocess.run([sys.executable, '-u', str(script), *map(str, args)], cwd=script.parent, env=env, check=True)


def checkpoint_path(output, arm):
    return output / 'checkpoints' / ('final.zip' if arm.startswith('ppo') else 'final.pt')


def cpu_snapshot(checkpoint, arm):
    if arm == 'ppo-wade':
        verify_publication(checkpoint.parent.parent)
    meta = read_json(checkpoint.parent.parent / ('run_metadata.json' if arm == 'ppo-wade' else 'receipt.json'))
    if meta['checkpoint_sha256'] != file_hash(checkpoint):
        raise ValueError('saved checkpoint hash changed')
    return meta


def initialize_policy(method, seed, directory):
    arm = 'ppo' if method == 'ppo' else 'a2c-init'
    dest = directory / method / 'origins' / f'seed-{seed}'
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage = dest.with_name(f'.{dest.name}-{uuid4().hex}')
        run(CPU / 'train.py', '--config', CONFIG, '--output', stage, '--arm', arm, '--seed', seed,
            '--initialize-only')
        stage.rename(dest)
    path = checkpoint_path(dest, arm)
    meta = cpu_snapshot(path, arm)
    if (meta['arm'], meta['seed'], meta['total_interactions'], meta.get('release_initialization')) != (
        arm, seed, 0, True
    ):
        raise ValueError('release requires an untrained checkpoint for this seed')
    return path


def train_control(arm, seed, directory, source=None):
    dest = directory / arm / f'seed-{seed}'
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage = dest.with_name(f'.{dest.name}-{uuid4().hex}')
        inputs = ('--source', source, '--paired-budget') if source else ()
        run(CPU / 'train.py', '--config', CONFIG, '--output', stage, '--arm', arm, '--seed', seed, *inputs)
        stage.rename(dest)
    path = checkpoint_path(dest, arm)
    meta = cpu_snapshot(path, arm)
    if (meta['arm'], meta['seed'], meta['total_interactions'], meta['source_sha256']) != (
        arm, seed, POLICY_STEPS, file_hash(source) if source else None
    ):
        raise ValueError('saved control does not match the selected starting point or budget')
    return path


def cpu_workflow(action, method, round_name, root, parents, *args):
    run(CPU / 'workflow.py', action, method, round_name, root, CONFIG,
        *(parents[seed] for seed in TRAINING_SEEDS), *args)


def fit_policy(method, round_name, root, parents, seed):
    arm = method + '-wade'
    dest = root / 'policies' / f'seed-{seed}'
    fit = verify_fit(root, check_materials(root, method, round_name, parents))
    binding = file_hash(fit / 'binding.json')
    source = parents[seed]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage = dest.with_name(f'.{dest.name}-{uuid4().hex}')
        if method == 'ppo':
            cpu_workflow('train', method, round_name, root, parents, '--output', stage, '--seed', seed)
        else:
            run(CPU / 'train.py', '--config', CONFIG, '--output', stage, '--arm', arm, '--seed', seed,
                '--source', source, '--release-round', round_name, '--feedback-binding', binding,
                '--reward', fit / 'reward', '--potential', fit / 'potential')
        stage.rename(dest)
    checkpoint = checkpoint_path(dest, arm)
    meta = cpu_snapshot(checkpoint, arm)
    start, end = training_window(round_name)
    if (meta['seed'], meta['release_round'], meta['feedback_binding'], meta['stage_start_interactions'],
            meta.get('total_policy_interactions', meta.get('total_interactions')), meta['wade_interactions']) != (
                seed, round_name, binding, start, end, end
            ):
        raise ValueError('saved policy does not match the current release round')
    source_hash = meta.get('initialization', {}).get('checkpoint_sha256', meta.get('source_sha256'))
    if source_hash != file_hash(source):
        raise ValueError('saved policy does not match the same seed parent')
    return checkpoint


def evaluate(arm, directory, checkpoints):
    blocks = []
    for seed, seed_base, _ in evaluation_settings():
        checkpoint = checkpoints[seed]
        output = directory / 'evaluation' / arm / f'seed-{seed}'
        if not output.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            stage = output.with_name(f'.{output.name}-{uuid4().hex}')
            run(CPU / 'evaluate.py', '--arm', arm, '--seed', seed, '--config', CONFIG,
                '--checkpoint', checkpoint, '--output', stage, '--release')
            stage.rename(output)
        verify_publication(output)
        if read_json(output / 'evaluation.json') != {'arm': arm, 'training_seed': seed, 'seed_base': seed_base,
                                                     'checkpoint_sha256': file_hash(checkpoint)}:
            raise ValueError('cached evaluation does not match the training checkpoint')
        rows = read_jsonl(output / 'traces.jsonl')
        if any(row['split'] != 'evaluation' or len(row['steps']) != HORIZON for row in rows):
            raise ValueError('invalid terminal trajectories')
        blocks.append((seed, [row['seed'] for row in rows]))
    validate_evaluation_blocks(blocks)
    write_json(directory / 'evaluation' / arm / 'manifest.json', {
        'arm': arm, 'policy_interactions': POLICY_STEPS, 'training_seeds': list(TRAINING_SEEDS),
        'origin_policy_interactions': 0,
        'blocks': [{'training_seed': seed, 'evaluation_seeds': seeds,
                    'trace_sha256': file_hash(directory / 'evaluation' / arm / f'seed-{seed}' / 'traces.jsonl')}
                   for seed, seeds in blocks],
    })


def run_cpu(phase, directory, method, round_name, responses):
    if phase == 'controls' and method not in CPU_METHODS:
        evaluate(method, directory, {s: train_control(method, s, directory) for s in TRAINING_SEEDS})
        return
    origins = {s: initialize_policy(method, s, directory) for s in TRAINING_SEEDS}
    if phase == 'controls':
        evaluate(method, directory, {s: train_control(method, s, directory, origins[s]) for s in TRAINING_SEEDS})
        return
    initial = directory / method / 'initial'
    if phase == 'prepare':
        cpu_workflow('prepare', method, 'initial', initial, origins)
        return
    if phase == 'fit' and round_name == 'initial':
        cpu_workflow('fit', method, 'initial', initial, origins, '--responses', responses or initial / 'expert')
        return
    if phase == 'midpoint':
        for seed in TRAINING_SEEDS:
            fit_policy(method, 'initial', initial, origins, seed)
        return
    midpoint = {s: checkpoint_path(initial / 'policies' / f'seed-{s}', method + '-wade') for s in TRAINING_SEEDS}
    for seed, path in midpoint.items():
        if not path.is_file():
            raise ValueError(f'run midpoint first: missing checkpoint for {method} seed {seed}')
        verified = fit_policy(method, 'initial', initial, origins, seed)
        if verified != path:
            raise ValueError('unexpected midpoint path')
    refresh = directory / method / 'refresh'
    if phase == 'refresh':
        cpu_workflow('prepare', method, 'refresh', refresh, midpoint)
    elif phase == 'fit':
        cpu_workflow('fit', method, 'refresh', refresh, midpoint, '--responses', responses or refresh / 'expert')
    elif phase == 'refine':
        evaluate(method + '-wade', directory, {s: fit_policy(method, 'refresh', refresh, midpoint, s)
                                               for s in TRAINING_SEEDS})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('family', choices=('cpu', 'native'))
    parser.add_argument('phase', choices=('controls', 'prepare', 'label', 'fit', 'midpoint', 'refresh', 'refine'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--method')
    parser.add_argument('--round', choices=FEEDBACK_ROUNDS)
    parser.add_argument('--responses', type=Path)
    parser.add_argument('--base-url')
    parser.add_argument('--max-calls', type=int)
    args = parser.parse_args()
    methods = CPU_METHODS if args.family == 'cpu' else NATIVE_METHODS
    if args.family == 'cpu' and args.phase == 'controls':
        methods += ('dqn', 'reinforce')
    if args.method and args.method not in methods:
        parser.error('method is unavailable for this family and phase')
    if args.phase in ('fit', 'label') and not args.round:
        parser.error('specify --round initial or --round refresh')
    if args.responses and (not args.method or args.phase != 'fit'):
        parser.error('custom responses require fit and an explicit method')
    if args.phase == 'label' and (not args.base_url or not args.method or not args.max_calls or args.max_calls < 1):
        parser.error('label requires --method, --base-url and a positive --max-calls')
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    home = ROOT if args.family == 'cpu' else NATIVE.parent
    directory = (args.output or home / 'output/release-zero').resolve()
    for method in (args.method,) if args.method else methods:
        if args.phase == 'label':
            root = directory / method / args.round
            material = root / 'materials'
            verify_publication(material)
            collection = read_json(material / 'collection.json')
            if (collection['method'], collection['round']) != (method, args.round):
                raise ValueError('training expert material belongs to another method or round')
            run_expert(material, root / 'expert', args.base_url, args.max_calls)
        elif args.family == 'native':
            action = dict(native_actions(args.phase))[method]
            options = ('--round', args.round) if args.phase == 'fit' else ()
            if args.responses:
                options += ('--responses', args.responses.resolve())
            run(NATIVE, action, method, *options, environment={'WADE_NATIVE_RELEASE_OUTPUT': str(directory)})
        else:
            run_cpu(args.phase, directory, method, args.round, args.responses and args.responses.resolve())


if __name__ == '__main__':
    main()
