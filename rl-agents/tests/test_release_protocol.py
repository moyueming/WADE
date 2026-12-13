import importlib.util
from pathlib import Path

import pytest
import yaml

from kreda.baselines.cli import parser as native_parser
from kreda.rl.cli import parser as rl_parser
from kreda.rl.release_protocol import (
    BLIND_EFFORT,
    BLIND_MODEL,
    HALFWAY,
    POLICY_STEPS,
    TRAINING_SEEDS,
    evaluation_seed_base,
    validate_evaluation_blocks,
)

ROOT = Path(__file__).resolve().parents[1]


def load_entry(relative):
    spec = importlib.util.spec_from_file_location('release_entry', ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rl_entrypoints_match_the_exact_policy_budget_and_cpu_profile():
    assert (HALFWAY, POLICY_STEPS) == (102400, 204800)
    config = yaml.safe_load((ROOT / 'experiments/01_ppo_validity/config.yaml').read_text())
    assert config['total_timesteps'] == HALFWAY
    assert (config['training']['vector_backend'], config['training']['torch_num_threads']) == ('dummy', 1)
    cpu = load_entry('cpu-baselines/train.py')
    assert set(cpu.ARMS) == {'ppo', 'a2c-init', 'a2c', 'a2c-wade', 'dqn', 'reinforce'}
    assert all(end == (HALFWAY if arm == 'a2c-init' else POLICY_STEPS) for arm, (_, end) in cpu.ARMS.items())
    for method, extra in [('dora', ['--targets', 'targets']), ('atena', ['--python', 'python'])]:
        a = native_parser().parse_args([f'train-{method}', '--output', 'out', *extra])
        assert a.timesteps == POLICY_STEPS
        assert getattr(a, 'torch_threads', getattr(a, 'env_processes', 1)) == 1
    args = rl_parser().parse_args(['train-policy', '--reward', 'r', '--potential', 'p', '--mode', 'potential',
                                  '--config', 'config', '--initial-checkpoint', 'c', '--output', 'out', '--seed', '4'])
    assert (args.timesteps, args.threads, args.backend) == (HALFWAY, 1, 'dummy')


def test_release_protocol_rejects_reused_or_missing_seed_blocks():
    assert TRAINING_SEEDS == (0, 1, 2, 3, 4)
    blocks = [(s, list(range(evaluation_seed_base(s), evaluation_seed_base(s) + 20))) for s in TRAINING_SEEDS]
    validate_evaluation_blocks(blocks)
    assert len({e for _, group in blocks for e in group}) == 100
    with pytest.raises(ValueError):
        validate_evaluation_blocks(blocks[:-1])
    with pytest.raises(ValueError):
        validate_evaluation_blocks([*blocks[:-1], (0, blocks[-1][1])])
    with pytest.raises(ValueError):
        validate_evaluation_blocks([*blocks[:-1], (4, blocks[0][1])])


def test_blind_pilot_uses_the_release_judge_profile():
    assert (BLIND_MODEL, BLIND_EFFORT) == ('gpt-6.2-astra', 'medium')
    judge = rl_parser().parse_args(['run-judge', '--judge', 'material', '--base-url', 'https://example.invalid',
                                   '--max-calls', '40', '--output', 'out'])
    assert (judge.model, judge.reasoning_effort) == (BLIND_MODEL, BLIND_EFFORT)


def test_public_seed_jobs_are_sequential_and_use_the_same_blocks():
    batch = load_entry('run_five_seeds.py')
    assert batch.evaluation_settings() == [(s, 520000000 + s * 10000, 20) for s in range(5)]
    assert batch.native_actions('controls') == [('dora', 'control'), ('atena', 'control')]
    assert batch.native_actions('refine') == [('dora', 'finish'), ('atena', 'finish')]


def test_formal_blind_cannot_override_the_model_or_effort():
    args = ['run-blind', '--judge', 'material', '--base-url', 'https://example.invalid',
            '--max-calls', '40', '--output', 'out']
    parsed = rl_parser().parse_args(args)
    assert (parsed.model, parsed.reasoning_effort) == (BLIND_MODEL, BLIND_EFFORT)
    with pytest.raises(SystemExit):
        rl_parser().parse_args([*args, '--model', 'other'])
    with pytest.raises(SystemExit):
        rl_parser().parse_args([*args, '--reasoning-effort', 'high'])


def test_wade_rounds_have_separate_sampling_seeds_and_exact_raw_budget():
    from kreda.rl.release_protocol import COLLECTION_GROUPS, RAW_TRAJECTORIES, collection_seed, training_window

    assert RAW_TRAJECTORIES == 2 * len(TRAINING_SEEDS) * COLLECTION_GROUPS == 1000
    allocations = [set(range(collection_seed(round_name, seed), collection_seed(round_name, seed) + COLLECTION_GROUPS))
                   for round_name in ('initial', 'refresh') for seed in TRAINING_SEEDS]
    assert sum(map(len, allocations)) == len(set.union(*allocations))
    assert training_window('initial') == (0, HALFWAY)
    assert training_window('refresh') == (HALFWAY, POLICY_STEPS)


def test_feedback_cannot_bind_the_other_round_or_a_different_policy(tmp_path):
    from kreda.rl.release_protocol import bind_collection, verify_collection

    parents = {}
    for seed in TRAINING_SEEDS:
        parent = tmp_path / f'{seed}.pt'
        parent.write_bytes(bytes([seed]))
        parents[seed] = parent
    binding = bind_collection('ppo', 'initial', parents)
    assert binding['prefix_lengths'] == [5, 10]
    verify_collection(binding, 'ppo', 'initial', parents)
    with pytest.raises(ValueError):
        verify_collection(dict(binding, prefix_lengths=[5]), 'ppo', 'initial', parents)
    with pytest.raises(ValueError):
        verify_collection(binding, 'ppo', 'refresh', parents)
    with pytest.raises(ValueError):
        verify_collection(binding, 'a2c', 'initial', parents)
    parents[1].write_bytes(b'changed')
    with pytest.raises(ValueError):
        verify_collection(binding, 'ppo', 'initial', parents)


def test_ppo_pairs_use_both_fork_depths_within_the_original_budget(store):
    from kreda.rl.collection import collect_pairs
    from kreda.rl.io import digest
    from kreda.rl.release_protocol import COLLECTION_GROUPS, PPO_PREFIX_LENGTHS

    raw = []
    traces, pairs = collect_pairs(store, dataset_id='tiny', context='Compare Galaxy populations',
                                  groups=1, prefix_lengths=PPO_PREFIX_LENGTHS, raw_traces=raw)
    assert len(raw) * (COLLECTION_GROUPS // len(PPO_PREFIX_LENGTHS)) * len(TRAINING_SEEDS) == 1000
    assert [p['prefix_length'] for p in pairs] == [5, 10]
    index = {t.trace_id: t for t in traces}
    for p in pairs:
        a, b, d = index[p['a']], index[p['b']], p['prefix_length']
        assert a.steps[:d] == b.steps[:d] and a.steps[d].action != b.steps[d].action
        assert p['pair_id'] == digest({k: p[k] for k in ('a', 'b', 'prefix_length')})


def test_release_collection_retains_raw_rollouts_when_pairs_are_duplicates(store):
    import numpy as np
    from kreda.rl.collection import collect_pairs

    class FixedPolicy:
        def set_random_seed(self, seed):
            pass

        def predict(self, observation, action_masks, deterministic=False):
            return np.flatnonzero(action_masks)[0], None

    raw = []
    traces, pairs = collect_pairs(store, dataset_id='tiny', context='Compare Galaxy populations',
                                  horizon=20, groups=4, prefix_lengths=[5], policy=FixedPolicy(),
                                  raw_traces=raw)
    assert len(raw) == len({trace.seed for trace in raw}) == 8
    assert len(traces) == 2 and len(pairs) == 1
    assert raw[0].steps[:5] == raw[1].steps[:5]


def test_expert_label_import_requires_material_and_both_orientations(tmp_path):
    from kreda.rl.io import file_hash, publication, write_json, write_jsonl
    from kreda.rl.release_feedback import accepted_labels

    material, expert = tmp_path / 'materials', tmp_path / 'expert'
    with publication(material) as out:
        write_json(out / 'collection.json', {'method': 'a2c', 'round': 'initial'})
    expert.mkdir()
    protocol = {'judge_sha256': file_hash(material / 'files.json'), 'model': 'gpt-6.2-sol',
                'reasoning_effort': 'medium'}
    write_json(expert / 'protocol.json', protocol)
    responses = [{ 'pair_id': 'x', 'orientation': side, 'winner': winner, 'confidence': 0.8,
                  'reason': 'A comparison grounded in the trajectory evidence'}
                 for side, winner in [('ab', 'A'), ('ba', 'B')]]
    write_jsonl(expert / 'responses.jsonl', responses[:1])
    with pytest.raises(ValueError, match='missing judge responses'):
        accepted_labels(material, expert, [{'pair_id': 'x'}])
    write_jsonl(expert / 'responses.jsonl', responses)
    labels, receipt = accepted_labels(material, expert, [{'pair_id': 'x'}])
    assert labels == [{'pair_id': 'x', 'target': 1.0}]
    assert receipt['accepted_pairs'] == 1
    write_json(expert / 'protocol.json', {**protocol, 'judge_sha256': 'wrong'})
    with pytest.raises(ValueError, match='frozen materials'):
        accepted_labels(material, expert, [{'pair_id': 'x'}])


def test_native_midpoint_and_refresh_use_the_verified_parent_for_each_seed(tmp_path, monkeypatch):
    from kreda.rl.io import file_hash, publication, write_json

    native = load_entry('native-baselines/run.py')
    monkeypatch.setattr(native, 'OUT', tmp_path)
    for stage, steps, round_name in [('origin', 0, None), ('midpoint', HALFWAY, 'initial'),
                                     ('refine', POLICY_STEPS, 'refresh')]:
        with publication(tmp_path / 'dora' / f'{stage}-3') as out:
            model = out / 'model.pt'
            model.write_bytes(stage.encode())
            write_json(out / 'run_metadata.json', {'seed': 3, 'total_policy_interactions': steps,
                                                   'release_round': round_name, 'wade_interactions': steps,
                                                   'release_initialization': stage == 'origin',
                                                   'checkpoint_sha256': file_hash(model)})
    assert native.stage_inputs('dora', 'collect0', 3)[:2] == (tmp_path / 'dora/origin-3', 0)
    assert native.stage_inputs('dora', 'refresh-collect0', 3)[:2] == (tmp_path / 'dora/midpoint-3', HALFWAY)
    assert native.stage_inputs('dora', 'evaluate', 3)[:2] == (tmp_path / 'dora/refine-3', POLICY_STEPS)
    with pytest.raises(ValueError, match='seed'):
        native.validate_parent('dora', tmp_path / 'dora/midpoint-3', 'midpoint', 2)


@pytest.mark.parametrize('arm,suffix', [('ppo-wade', 'zip'), ('a2c-wade', 'pt')])
def test_release_evaluation_requires_a_204800_step_refreshed_checkpoint(tmp_path, monkeypatch, arm, suffix):
    from kreda.rl.io import file_hash, write_json

    monkeypatch.syspath_prepend(str(ROOT / 'cpu-baselines'))
    evaluator = load_entry('cpu-baselines/evaluate.py')
    checkpoint = tmp_path / 'checkpoints' / f'final.{suffix}'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'fixture')
    receipt = tmp_path / ('run_metadata.json' if suffix == 'zip' else 'receipt.json')
    metadata = {'seed': 3, 'dataset_id': 'fixture', 'checkpoint_sha256': file_hash(checkpoint),
                'state': 'COMPLETE', 'arm': arm, 'reward': {'mode': 'potential'},
                'release_round': 'refresh', 'wade_interactions': POLICY_STEPS}
    write_json(receipt, {**metadata, 'total_policy_interactions': POLICY_STEPS})
    evaluator.validate_final_checkpoint(checkpoint, arm, 3, 'fixture', release=True)
    write_json(receipt, {**metadata, 'total_policy_interactions': POLICY_STEPS + HALFWAY})
    with pytest.raises(ValueError, match='budget'):
        evaluator.validate_final_checkpoint(checkpoint, arm, 3, 'fixture', release=True)
