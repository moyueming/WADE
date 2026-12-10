import argparse
import json
from pathlib import Path

import numpy as np
import torch

from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.collection import choose_action
from kreda.rl.config import load_store
from kreda.rl.data import trace_from_env
from kreda.rl.environment import EvidenceEnv
from kreda.rl.io import file_hash, publication, write_json, write_jsonl
from kreda.rl.release_protocol import (
    COMPUTE_THREADS, EVALUATION_EPISODES, HORIZON, POLICY_STEPS, TRAINING_SEEDS, evaluation_seed_base,
)
from train import load_policy


def validate_final_checkpoint(path, arm, seed, dataset_id, *, release=False):
    suffix = 'zip' if arm in ('ppo', 'ppo-wade') else 'pt'
    if path.name != f'final.{suffix}':
        raise ValueError('evaluation requires a final checkpoint')
    name = 'run_metadata.json' if arm == 'ppo-wade' else 'receipt.json'
    meta = json.loads((path.parent.parent / name).read_bytes())
    if (arm != 'ppo-wade' and (meta.get('arm') != arm or meta.get('state') != 'COMPLETE')) or (
        arm == 'ppo-wade' and meta.get('reward', {}).get('mode') != 'potential'
    ):
        raise ValueError('checkpoint arm mismatch or incomplete training')
    if release and arm.endswith('-wade') and (meta.get('release_round'), meta.get('wade_interactions')) != (
        'refresh', POLICY_STEPS
    ):
        raise ValueError('evaluation requires the refreshed WADE policy')
    if (meta.get('seed'), meta.get('total_policy_interactions', meta.get('total_interactions')),
            meta.get('dataset_id'), meta.get('checkpoint_sha256')) != (seed, POLICY_STEPS, dataset_id, file_hash(path)):
        raise ValueError('checkpoint must match the training seed, dataset, budget and hash')


def evaluate(config, checkpoint, output, arm, seed, release=False):
    torch.set_num_threads(COMPUTE_THREADS)
    cfg, store, dataset_id, _ = load_store(config)
    if cfg.horizon != HORIZON:
        raise ValueError('evaluation horizon mismatch')
    validate_final_checkpoint(checkpoint, arm, seed, dataset_id, release=release)
    policy = load_policy(checkpoint)
    base = evaluation_seed_base(seed)
    env = EvidenceEnv(GalaxyEDAEnv(store, max_steps=cfg.horizon, max_candidates=cfg.max_candidates,
                                  allow_stop=False), context=cfg.context)
    try:
        with publication(output) as dest:
            rows = []
            for rollout_seed in range(base, base + EVALUATION_EPISODES):
                env.reset(seed=rollout_seed)
                policy.set_random_seed(rollout_seed)
                rng = np.random.default_rng(rollout_seed)
                for _ in range(HORIZON):
                    env.step(choose_action(env, rng, policy))
                rows.append(trace_from_env(env, dataset_id=dataset_id, seed=rollout_seed,
                                           lineage_id=f'evaluation-{rollout_seed}', split='evaluation',
                                           policy_source=f'{arm}-seed-{seed}'))
            write_jsonl(dest / 'traces.jsonl', rows)
            write_json(dest / 'evaluation.json', {'arm': arm, 'training_seed': seed, 'seed_base': base,
                                                  'checkpoint_sha256': file_hash(checkpoint)})
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    for name in ('config', 'output', 'checkpoint'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--arm', choices=('ppo', 'ppo-wade', 'a2c', 'a2c-wade', 'dqn', 'reinforce'), required=True)
    parser.add_argument('--seed', type=int, choices=TRAINING_SEEDS, required=True)
    parser.add_argument('--release', action='store_true')
    args = parser.parse_args()
    evaluate(**vars(args))


if __name__ == '__main__':
    main()
