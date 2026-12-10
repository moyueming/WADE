import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from kreda.rl.io import digest, file_hash, read_jsonl, verify_publication, write_json
from kreda.rl.release_feedback import check_materials, read_json, verify_fit
from kreda.rl.release_protocol import (
    ATENA_SLOTS, COLLECTION_GROUPS, COMPUTE_THREADS, EVALUATION_EPISODES, HALFWAY, HORIZON,
    POLICY_STEPS, PREFIX_STEPS, TRAINING_SEEDS, collection_seed, cpu_environment,
    evaluation_seed_base,
)

BASE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("WADE_NATIVE_RELEASE_OUTPUT", BASE / "output" / "release-zero"))
DATASET = "d14ec29b31145ad1a7ccdc25c04cee599598b1842e2cc683bcfd758058bbb885"
METHODS = ("dora", "atena")
TRAIN_STAGES = {"origin", "midpoint", "refine", "control-midpoint", "control"}
COLLECT_STAGES = {"collect0", "collect1", "refresh-collect0", "refresh-collect1"}
EVAL_STAGES = {"evaluate", "evaluate-control"}


def parent_stage(stage):
    return {
        'origin': None, 'midpoint': 'origin', 'refine': 'midpoint', 'control-midpoint': 'origin',
        'control': 'control-midpoint', 'evaluate': 'refine', 'evaluate-control': 'control',
        'collect0': 'origin', 'collect1': 'origin', 'refresh-collect0': 'midpoint',
        'refresh-collect1': 'midpoint',
    }[stage]


def collection_inputs(method, round_name):
    parent = 'origin' if round_name == 'initial' else 'midpoint'
    refs = {}
    for seed in TRAINING_SEEDS:
        path = OUT / method / f'{parent}-{seed}'
        validate_parent(method, path, parent, seed)
        refs[seed] = path / 'files.json'
    return refs


def validate_parent(method, path, stage, seed):
    verify_publication(path)
    meta = read_json(path / 'run_metadata.json')
    absolute = {'origin': 0, 'midpoint': HALFWAY, 'control-midpoint': HALFWAY,
                'control': POLICY_STEPS, 'refine': POLICY_STEPS}[stage]
    trained_seed = meta.get('seed') if method == 'dora' else meta['configuration']['seed']
    if trained_seed != seed or meta.get('total_policy_interactions') != absolute:
        raise ValueError('native checkpoint seed or interaction budget mismatch')
    if stage == 'origin' and not meta.get('release_initialization'):
        raise ValueError('release requires an untrained native checkpoint')
    expected_round = {'midpoint': 'initial', 'refine': 'refresh'}.get(stage)
    if meta.get('release_round') != expected_round or (
        expected_round is not None and meta.get('wade_interactions') != absolute
    ):
        raise ValueError('native checkpoint round mismatch')
    hashes = {'model.pt': meta['checkpoint_sha256']} if method == 'dora' else {
        f'checkpoint/{name}': sha for name, sha in meta['checkpoint_hashes'].items()
    }
    for name, expected in hashes.items():
        if file_hash(path / name) != expected:
            raise ValueError('native checkpoint content mismatch')
    return absolute


def stage_inputs(method, stage, seed):
    name = parent_stage(stage)
    parent = OUT / method / f'{name}-{seed}' if name else None
    offset = validate_parent(method, parent, name, seed) if parent else 0
    round_name = {'midpoint': 'initial', 'refine': 'refresh'}.get(stage)
    feedback = None
    if round_name:
        root = OUT / method / round_name
        material = check_materials(root, method, round_name, collection_inputs(method, round_name))
        feedback = verify_fit(root, material) / 'feedback.npz'
    binding = {
        'stage': stage, 'training_seed': seed,
        'parent': file_hash(parent / 'files.json') if parent else None,
        'feedback': file_hash(feedback.parent / 'binding.json') if feedback else None,
    }
    return parent, offset, round_name, feedback, binding


def command(method, stage, seed, dest):
    if seed not in TRAINING_SEEDS or method not in METHODS or stage not in TRAIN_STAGES | COLLECT_STAGES | EVAL_STAGES:
        raise ValueError("Unsupported WADE stage")
    from kreda.rl.config import load_store

    config_path = BASE.parent / "configs/kreda/galaxy.yaml"
    cfg, store, db, identity = load_store(config_path)
    if cfg.horizon != HORIZON:
        raise ValueError("native release horizon mismatch")
    if db != DATASET:
        raise ValueError("Galaxy dataset does not match historical runs")
    parent, offset, round_name, feedback, _ = stage_inputs(method, stage, seed)
    training = stage in TRAIN_STAGES
    evaluation = stage in EVAL_STAGES
    branch = int(stage[-1]) if stage in COLLECT_STAGES else None
    harvest = 'refresh' if stage.startswith('refresh-') else 'initial'
    start = evaluation_seed_base(seed) if evaluation else collection_seed(harvest, seed)
    if method == "dora":
        from low_dora import A3CConfig, train_dora
        from kreda.baselines.dora_evaluation import evaluate_dora
        from kreda.baselines.targets import load_targets

        if training:
            targets, meta = load_targets(BASE / "targets", db, store)
            opt = A3CConfig(
                workers=1, episodes=HALFWAY // HORIZON, execution_backend="cached-v2",
                torch_threads=COMPUTE_THREADS, parallel_networks=False
            )
            return train_dora(
                cfg,
                store,
                db,
                identity,
                targets,
                meta,
                output=dest,
                seed=seed,
                options=opt,
                continuation=parent,
                feedback=feedback,
                release_round=round_name,
                expected_offset=offset,
                initialize_only=stage == 'origin',
            )
        import torch

        torch.set_num_threads(1)
        return evaluate_dora(
            cfg,
            store,
            db,
            checkpoint=parent,
            output=dest,
            episodes=EVALUATION_EPISODES if evaluation else COLLECTION_GROUPS,
            seed_base=start,
            branch=branch,
        )
    req = dict(
        dataset_path=str((config_path.parent / cfg.dataset_path).resolve()),
        dataset_id=db,
        dataset_sha256=identity["csv_sha256"],
        context=cfg.context,
        horizon=HORIZON,
        row_limit=None,
        seed=seed,
        histogram_edges={c: [None, *v[1:-1], None] for c, v in identity["bin_edges"].items()},
        workers=ATENA_SLOTS,
        timesteps=0 if stage == 'origin' else HALFWAY,
        initialize_only=stage == 'origin',
        update_interval=2048,
        batch_size=64,
        epochs=10,
        stack_obs_num=3,
        data_cache_size=4,
        execution_backend="cached-v2",
        env_processes=1,
        cache_processes=256,
        encoded_statistics=True,
        dynamic_slots=False,
        smoke_only=False,
        schedule_steps=POLICY_STEPS,
    )
    del store
    if training and parent:
        req.update(offset_steps=offset, resume_policy=str(parent))
    if feedback:
        req.update(feedback=str(feedback), release_round=round_name)
    if branch is not None:
        req["branch"] = branch
    reqfile = dest.with_suffix(".request.json")
    write_json(reqfile, req)
    mode = "train" if training else "evaluate"
    args = [
        os.environ["ATENA_PY"],
        "-u",
        "-m",
        "low_atena",
        mode,
        "--sources",
        str(BASE / "official/atena"),
        "--config",
        str(reqfile),
        "--output",
        str(dest),
    ]
    if mode == "evaluate":
        args += [
            "--checkpoint",
            str(parent),
            "--episodes",
            str(EVALUATION_EPISODES if evaluation else COLLECTION_GROUPS),
            "--seed-base",
            str(start),
        ]
    environment = cpu_environment()
    environment["PYTHONPATH"] = os.pathsep.join([str(BASE.parents[1] / "src"), str(BASE)])
    if __name__ == "__main__":
        sys.stdout.flush()
        os.execve(args[0], args, environment)
    subprocess.run(args, check=True, env=environment)


def traces(path):
    verify_publication(path)
    return read_jsonl(path / "traces.jsonl")


def pairs(method, round_name):
    seen = set()
    for seed in TRAINING_SEEDS:
        prefix_stage = 'collect' if round_name == 'initial' else 'refresh-collect'
        branches = []
        for branch in (0, 1):
            stage = f'{prefix_stage}{branch}'
            path = OUT / method / f'{stage}-{seed}'
            verify_publication(path)
            if read_json(path / 'stage.json') != stage_inputs(method, stage, seed)[-1]:
                raise ValueError('candidate input checkpoint changed')
            branches.append(read_jsonl(path / 'traces.jsonl'))
        a, b = branches
        if len(a) != COLLECTION_GROUPS or len(b) != COLLECTION_GROUPS:
            raise ValueError("incomplete candidate collection")
        for ep, (left, right) in enumerate(zip(a, b)):
            if any(
                t["seed"] != collection_seed(round_name, seed) + ep
                or t["dataset_id"] != DATASET
                or t["split"] != "train"
                or len(t["steps"]) != HORIZON
                for t in (left, right)
            ):
                raise ValueError("candidate provenance mismatch")
            from renderer import render

            x, y = render(left), render(right)

            def history(card, depth):
                steps = card["steps"][:depth]
                ids = {card["root"]}
                for st in steps:
                    ids.update(st.get("results", []))
                    ids.update(st[k] for k in ("population", "source") if k in st)
                return digest([steps, {i: card["populations"][i] for i in sorted(ids)}])

            prefix = history(x, PREFIX_STEPS)
            if prefix != history(y, PREFIX_STEPS):
                raise ValueError("prefix mismatch")
            ids = sorted((history(x, HORIZON), history(y, HORIZON)))
            key = digest(ids)
            if ids[0] == ids[1] or key in seen:
                continue
            seen.add(key)
            yield key, prefix, left, right


def run_stage(method, stage, seed):
    root = OUT / method
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"{stage}-{seed}"
    binding = stage_inputs(method, stage, seed)[-1]
    if dest.exists():
        verify_publication(dest)
        if read_json(dest / 'stage.json') != binding:
            raise ValueError('saved stage was produced from different inputs')
        return
    tmp = root / f".{stage}-{seed}-{uuid4().hex[:8]}"
    print("START", method, stage, seed, flush=True)
    started = time.monotonic()
    subprocess.run(
        [sys.executable, "-u", str(Path(__file__)), "worker", method, stage, str(seed), str(tmp)],
        check=True, env=cpu_environment(),
    )
    verify_publication(tmp)
    write_json(tmp / 'stage.json', binding)
    inventory = read_json(tmp / 'files.json')
    inventory['stage.json'] = file_hash(tmp / 'stage.json')
    write_json(tmp / 'files.json', inventory)
    if stage in TRAIN_STAGES:
        validate_parent(method, tmp, stage, seed)
    tmp.rename(dest)
    write_json(
        root / f"{stage}-{seed}-cost.json",
        {
            "elapsed_seconds": time.monotonic() - started,
            "policy_steps": HALFWAY if stage in TRAIN_STAGES and stage != "origin" else 0,
            "rollout_steps": HORIZON * COLLECTION_GROUPS
            if stage in COLLECT_STAGES
            else HORIZON * EVALUATION_EPISODES
            if stage in EVAL_STAGES
            else 0,
        },
    )
    print("DONE", method, stage, seed, flush=True)


def main():
    action = sys.argv[1]
    if action == "worker":
        return command(sys.argv[2], sys.argv[3], int(sys.argv[4]), Path(sys.argv[5]))
    from feedback_pipeline import fit, materials, pack_results

    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'control', 'fit', 'midpoint', 'refresh', 'finish'))
    parser.add_argument('method', nargs='?', choices=METHODS)
    parser.add_argument('--round', choices=('initial', 'refresh'))
    parser.add_argument('--responses', type=Path)
    args = parser.parse_args()
    if args.action == 'fit' and (not args.round or (args.responses and not args.method)):
        parser.error('fit requires a round and an explicit method when using custom responses')
    for method in (args.method,) if args.method else METHODS:
        if args.action == 'fit':
            fit(method, args.round, args.responses or OUT / method / args.round / 'expert')
            continue
        stages = {
            'prepare': ('origin', 'collect0', 'collect1'),
            'midpoint': ('midpoint',),
            'refresh': ('refresh-collect0', 'refresh-collect1'),
            'finish': ('refine', 'evaluate'),
            'control': ('origin', 'control-midpoint', 'control', 'evaluate-control'),
        }[args.action]
        for seed in TRAINING_SEEDS:
            for stage in stages:
                run_stage(method, stage, seed)
        if args.action in ('prepare', 'refresh'):
            materials(method, 'initial' if args.action == 'prepare' else 'refresh')
        if args.action == 'finish' and all((OUT / method / f'evaluate-control-{seed}').exists()
                                           for seed in TRAINING_SEEDS):
            pack_results(method)


if __name__ == '__main__':
    main()
