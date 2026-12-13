import argparse
from pathlib import Path
from uuid import uuid4

import torch

from kreda.rl.collection import collect_pairs, validate_corpus
from kreda.rl.config import load_store
from kreda.rl.io import file_hash, publication, read_jsonl, verify_publication, write_json, write_jsonl
from kreda.rl.judging import prepare_judge
from kreda.rl.learning import fit_potential, fit_reward
from kreda.rl.policy import train_policy, validate_checkpoint
from kreda.rl.release_feedback import accepted_labels, check_materials, read_json, verify_fit
from kreda.rl.release_protocol import (
    COLLECTION_GROUPS, COMPUTE_THREADS, FEEDBACK_ROUNDS, HORIZON,
    TRAINING_SEEDS, bind_collection, collection_seed, training_window,
)
from kreda.rl.schema import Trace
from train import load_policy, validity_source


def checkpoint_metadata(method, path):
    name = 'run_metadata.json' if method == 'ppo' else 'receipt.json'
    return read_json(path.parent.parent / name)


def validate_parent(method, round_name, path, seed, cfg, store, dataset_id):
    meta = checkpoint_metadata(method, path)
    if meta['seed'] != seed:
        raise ValueError('wrong training seed')
    start, _ = training_window(round_name)
    if method == 'ppo':
        validate_checkpoint(path, store, dataset_id, cfg)
        if round_name == 'initial' and not validity_source(meta['reward']):
            raise ValueError('invalid original PPO reward')
        if round_name == 'refresh' and meta.get('total_policy_interactions') != start:
            raise ValueError('invalid PPO midpoint budget')
    else:
        expected_arm = 'a2c-init' if round_name == 'initial' else 'a2c-wade'
        expected = (expected_arm, 'COMPLETE', dataset_id, start, file_hash(path))
        observed = tuple(meta[k] for k in ('arm', 'state', 'dataset_id', 'total_interactions', 'checkpoint_sha256'))
        if observed != expected:
            raise ValueError('invalid A2C source')
    if round_name == 'initial' and not meta.get('release_initialization'):
        raise ValueError('initial collection requires an untrained checkpoint')
    if round_name == 'refresh' and meta.get('release_round') != 'initial':
        raise ValueError('collection requires the initial WADE checkpoint')


def prepare(method, round_name, root, parents, config):
    if (root / 'materials').exists():
        check_materials(root, method, round_name, parents)
        return
    cfg, store, dataset_id, _ = load_store(config)
    if cfg.horizon != HORIZON:
        raise ValueError('unexpected collection horizon')
    binding = bind_collection(method, round_name, parents)
    depths = binding['prefix_lengths']
    anchors, remainder = divmod(COLLECTION_GROUPS, len(depths))
    if remainder:
        raise ValueError('pair budget must divide evenly across prefix lengths')
    all_traces, all_pairs = {}, {}
    for seed in TRAINING_SEEDS:
        checkpoint = parents[seed]
        validate_parent(method, round_name, checkpoint, seed, cfg, store, dataset_id)
        shard = root / f'rollouts-{seed}'
        source = dict(checkpoint=binding['checkpoints'][str(seed)], round=round_name, seed=seed,
                      prefix_lengths=depths, dataset_id=dataset_id)
        if not shard.exists():
            policy = load_policy(checkpoint)
            if method == 'ppo' and policy.num_timesteps != training_window(round_name)[0]:
                raise ValueError('invalid PPO stage length in checkpoint')
            raw = []
            traces, pairs = collect_pairs(
                store, dataset_id=dataset_id, context=cfg.context, groups=anchors,
                prefix_lengths=depths, horizon=cfg.horizon, max_candidates=cfg.max_candidates,
                seed_base=collection_seed(round_name, seed), policy=policy,
                policy_source=f'{method}-seed-{seed}-{round_name}', raw_traces=raw,
            )
            staged_shard = shard.with_name(f'.{shard.name}-{uuid4().hex}')
            with publication(staged_shard) as dest:
                write_jsonl(dest / 'raw.jsonl', raw)
                write_jsonl(dest / 'traces.jsonl', traces)
                write_jsonl(dest / 'pairs.jsonl', pairs)
                write_json(dest / 'source.json', source)
            staged_shard.rename(shard)
        verify_publication(shard)
        if read_json(shard / 'source.json') != source:
            raise ValueError('rollout shard source changed')
        if len(read_jsonl(shard / 'raw.jsonl')) != 2 * COLLECTION_GROUPS:
            raise ValueError('rollout shard does not have the full raw budget')
        for trace in read_jsonl(shard / 'traces.jsonl'):
            all_traces.setdefault(trace['trace_id'], Trace.model_validate(trace))
        for pair in read_jsonl(shard / 'pairs.jsonl'):
            key = tuple(sorted((pair['a'], pair['b'])))
            all_pairs.setdefault(key, pair)
        print('COLLECTED', method, round_name, seed, flush=True)
    pairs = list(all_pairs.values())
    if not pairs:
        raise ValueError('no distinct continuation pairs')
    trace_ids = {p[k] for p in pairs for k in ('a', 'b')}
    traces = [t for key, t in all_traces.items() if key in trace_ids]
    validate_corpus(traces, pairs)
    staged_materials = root / ('.materials-' + uuid4().hex)
    prepare_judge(traces, pairs, staged_materials, collection=binding)
    staged_materials.rename(root / 'materials')
    print('READY_FOR_LABELS', method, round_name, len(pairs), flush=True)


def fit(root, material, responses):
    pairs = read_jsonl(material / 'pairs.jsonl')
    labels, receipt = accepted_labels(material, responses, pairs)
    if (root / 'fit').exists():
        cached = read_json(verify_fit(root, material) / 'binding.json')
        if any(cached.get(k) != v for k, v in receipt.items()):
            raise ValueError('saved fit uses different expert responses')
        return
    traces = [Trace.model_validate(row) for row in read_jsonl(material / 'traces.jsonl')]
    selected = {r['pair_id'] for r in labels}
    split_counts = {p['split'] for p in pairs if p['pair_id'] in selected}
    if not {'train', 'validation'} <= split_counts:
        raise ValueError('accepted preferences must cover train and validation')
    used = {p[k] for p in pairs if p['pair_id'] in selected for k in ('a', 'b')}
    staged = root / ('.fit-' + uuid4().hex)
    with publication(staged) as out:
        reward, potential = out / 'reward', out / 'potential'
        fit_reward(traces, pairs, labels, reward, evaluate_test=False, threads=COMPUTE_THREADS, progress=True)
        fit_potential([t for t in traces if t.trace_id in used], reward, potential,
                      evaluate_test=False, threads=COMPUTE_THREADS, progress=True)
        receipt['artifacts'] = {p.relative_to(out).as_posix(): file_hash(p)
                                for p in (reward / 'files.json', potential / 'files.json')}
        write_json(out / 'binding.json', receipt)
    staged.rename(root / 'fit')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'fit', 'train'))
    parser.add_argument('method', choices=('ppo', 'a2c'))
    parser.add_argument('round', choices=FEEDBACK_ROUNDS)
    parser.add_argument('root', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('checkpoints', nargs=len(TRAINING_SEEDS), type=Path)
    parser.add_argument('--responses', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, choices=TRAINING_SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(COMPUTE_THREADS)
    parents = dict(zip(TRAINING_SEEDS, args.checkpoints))
    if args.action == 'prepare':
        return prepare(args.method, args.round, args.root, parents, args.config)
    material = check_materials(args.root, args.method, args.round, parents)
    if args.action == 'fit':
        return fit(args.root, material, args.responses)
    feedback = verify_fit(args.root, material)
    binding = file_hash(feedback / 'binding.json')
    cfg, store, dataset_id, identity = load_store(args.config)
    source = parents[args.seed]
    validate_parent(args.method, args.round, source, args.seed, cfg, store, dataset_id)
    train_policy(cfg, store, dataset_id, identity, reward_path=feedback / 'reward',
                 potential_path=feedback / 'potential', mode='potential', checkpoint=source,
                 output=args.output, seed=args.seed, release_round=args.round, feedback_binding=binding)


if __name__ == '__main__':
    main()
