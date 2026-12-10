from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from kreda.contracts import Session
from kreda.rl.collection import collect_pairs, validate_corpus
from kreda.rl.config import load_store
from kreda.rl.data import enrich_legacy, reconcile
from kreda.rl.io import (
    file_hash,
    publication,
    read_jsonl,
    verify_publication,
    write_json,
    write_jsonl,
)
from kreda.rl.judging import prepare_judge
from kreda.rl.learning import fit_potential, fit_reward
from kreda.rl.policy import (
    evaluate_policy,
    train_policy,
    validate_checkpoint,
)
from kreda.rl.release_protocol import BLIND_EFFORT, BLIND_MODEL, COMPUTE_THREADS, HALFWAY, PPO_SLOTS, TRAINING_SEEDS
from kreda.rl.schema import Trace


def load_pools(paths):
    traces, pairs = {}, {}
    anchor_lengths = set()
    for path in paths:
        path = Path(path)
        verify_publication(path)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("kind") == "grade-legacy-enrichment-v1":
            raise ValueError(
                "legacy enrichment is audit-only; collect shared-prefix pools for training"
            )
        anchor = manifest.get("anchor_length")
        if anchor is None and manifest.get("prefix_lengths"):
            anchor = min(manifest["prefix_lengths"])
        if anchor is not None and manifest.get("version")!="kreda-cross-prefix-v1":
            anchor_lengths.add(anchor)
        if len(anchor_lengths) > 1:
            raise ValueError(
                "pool anchor lengths differ; keep the same minimum prefix length across rounds"
            )
        for row in read_jsonl(path / "traces.jsonl"):
            trace = Trace.model_validate(row)
            if trace.trace_id in traces and traces[trace.trace_id].split != trace.split:
                raise ValueError("trace crosses splits between pools")
            if trace.trace_id in traces and traces[trace.trace_id] != trace:
                raise ValueError("conflicting contents for the same trace ID")
            traces.setdefault(trace.trace_id, trace)
        for pair in read_jsonl(path / "pairs.jsonl"):
            if pair["pair_id"] in pairs and pairs[pair["pair_id"]] != pair:
                raise ValueError("conflicting duplicate pair")
            pairs[pair["pair_id"]] = pair
    validate_corpus(list(traces.values()), list(pairs.values()))
    return list(traces.values()), list(pairs.values())


def parser():
    result = argparse.ArgumentParser(
        description="KREDA RL: evidence, shared-prefix preferences, reward/potential learning, PPO"
    )
    commands = result.add_subparsers(dest="command", required=True)

    def stage(name):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        return command

    collect = stage("collect")
    collect.add_argument("--config", type=Path, required=True)
    collect.add_argument("--checkpoint", type=Path)
    collect.add_argument("--groups", type=int, default=100)
    collect.add_argument("--prefix-lengths", nargs="+", type=int, default=[5, 10])
    collect.add_argument("--seed-base", type=int, default=20000)
    replay = stage("replay")
    replay.add_argument("--config", type=Path, required=True)
    replay.add_argument("--sessions", type=Path, required=True)
    prep = stage("prepare-judge")
    prep.add_argument("--pools", type=Path, nargs="+", required=True)
    prep.add_argument("--calibration-pairs",type=int,default=0)
    for name in ("run-judge", "run-blind"):
        judge = stage(name)
        judge.add_argument("--judge", type=Path, required=True)
        judge.add_argument("--base-url", required=True)
        judge.add_argument("--max-calls", type=int, required=True)
        judge.add_argument("--timeout", type=float, default=120)
        judge.add_argument("--workers", type=int, default=1)
        judge.add_argument("--max-tokens", type=int)
        if name == "run-blind":
            judge.set_defaults(model=BLIND_MODEL, reasoning_effort=BLIND_EFFORT, thinking=None)
        else:
            judge.add_argument("--model", default=BLIND_MODEL)
            judge.add_argument("--reasoning-effort", choices=["low", "medium", "high", "max"], default=BLIND_EFFORT)
            judge.add_argument("--thinking", choices=["enabled", "disabled"])
    labels = stage("import-labels")
    labels.add_argument("--judge", type=Path, required=True)
    labels.add_argument("--responses", type=Path, nargs="+", required=True)
    labels.add_argument("--minimum-confidence", type=float, default=0.6)
    reward = stage("fit-reward")
    reward.add_argument("--judge", type=Path, required=True)
    reward.add_argument("--labels", type=Path, required=True)
    reward.add_argument("--epochs", type=int, default=100)
    reward.add_argument("--hidden-dim", type=int, default=32)
    reward.add_argument("--seed", type=int, default=0)
    reward.add_argument("--learning-rate", type=float, default=0.001)
    reward.add_argument("--weight-decay", type=float, default=1e-5)
    reward.add_argument("--batch-size", type=int, default=32)
    reward.add_argument("--patience", type=int, default=15)
    reward.add_argument("--skip-test", action="store_true")
    reward.add_argument("--label-smoothing",type=float,default=0.)
    reward.add_argument("--calibration-judge",type=Path)
    reward.add_argument("--calibration-labels",type=Path)
    reward.add_argument(
        "--feature-mode", choices=["full", "behavior", "no_history"], default="full"
    )
    potential = stage("fit-potential")
    potential.add_argument("--pools", type=Path, nargs="+", required=True)
    potential.add_argument("--reward", type=Path, required=True)
    potential.add_argument("--epochs", type=int, default=100)
    potential.add_argument("--seed", type=int, default=0)
    potential.add_argument("--threads", type=int, default=2)
    potential.add_argument("--skip-test", action="store_true")
    potential.add_argument("--progress", action="store_true")
    policy = stage("train-policy")
    policy.add_argument("--reward", type=Path, required=True)
    policy.add_argument("--potential", type=Path)
    policy.add_argument("--mode", choices=["terminal", "potential"], required=True)
    policy.add_argument("--config", type=Path, required=True)
    policy.add_argument("--initial-checkpoint", type=Path, required=True)
    policy.add_argument("--seed", type=int, choices=TRAINING_SEEDS, required=True)
    policy.add_argument("--workers", type=int, choices=[PPO_SLOTS], default=PPO_SLOTS)
    policy.add_argument("--backend", choices=["dummy"], default="dummy")
    policy.add_argument("--rollout-steps", type=int, default=256)
    policy.add_argument("--batch-size", type=int, default=512)
    policy.add_argument("--timesteps", type=int, choices=[HALFWAY], default=HALFWAY)
    policy.add_argument("--threads", type=int, choices=[COMPUTE_THREADS], default=COMPUTE_THREADS)
    evaluation = stage("evaluate")
    evaluation.add_argument("--config", type=Path, required=True)
    evaluation.add_argument("--checkpoint", type=Path)
    evaluation.add_argument("--reward", type=Path)
    evaluation.add_argument("--episodes", type=int, default=100)
    evaluation.add_argument("--seed-base", type=int, default=10000)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.output.exists() and args.command not in {"run-judge", "run-blind"}:
        raise FileExistsError(f"refusing to overwrite existing output: {args.output}")
    if args.command in {"collect", "replay", "train-policy", "evaluate"}:
        config, store, dataset_id, identity = load_store(args.config)
    if args.command == "collect":
        from sb3_contrib import MaskablePPO

        if args.checkpoint:
            validate_checkpoint(args.checkpoint, store, dataset_id, config)
        policy = MaskablePPO.load(args.checkpoint, device="cpu") if args.checkpoint else None
        traces, pairs = collect_pairs(
            store,
            dataset_id=dataset_id,
            context=config.context,
            groups=args.groups,
            prefix_lengths=args.prefix_lengths,
            horizon=config.horizon,
            seed_base=args.seed_base,
            max_candidates=config.max_candidates,
            policy=policy,
            policy_source=str(args.checkpoint or "random"),
        )
        with publication(args.output) as path:
            write_jsonl(path / "traces.jsonl", traces)
            write_jsonl(path / "pairs.jsonl", pairs)
            write_json(
                path / "manifest.json",
                {
                    "kind": "grade-pool-v1",
                    "dataset_id": dataset_id,
                    "dataset_identity": identity,
                    "config": config.model_dump(mode="json"),
                    "checkpoint_sha256": file_hash(args.checkpoint) if args.checkpoint else None,
                    "groups_requested": args.groups,
                    "seed_base": args.seed_base,
                    "prefix_lengths": args.prefix_lengths,
                    "unique_traces": len(traces),
                    "pairs": len(pairs),
                    "lineages": len({t.lineage_id for t in traces}),
                    "split_pairs": {
                        s: sum(p["split"] == s for p in pairs)
                        for s in ("train", "validation", "test")
                    },
                },
            )
    elif args.command == "replay":
        sessions = [
            Session.model_validate(row.get("session", row)) for row in read_jsonl(args.sessions)
        ]
        if any(len(s.steps) != config.horizon or s.termination_reason == "stop" for s in sessions):
            raise ValueError(
                "legacy sessions must match configured fixed horizon with STOP disabled"
            )
        traces = [
            enrich_legacy(
                store,
                s,
                context=config.context,
                dataset_id=dataset_id,
                max_candidates=config.max_candidates,
            )
            for s in sessions
        ]
        traces = list({t.trace_id: t for t in traces}.values())
        with publication(args.output) as path:
            write_jsonl(path / "traces.jsonl", traces)
            write_jsonl(path / "pairs.jsonl", [])
            write_json(
                path / "manifest.json",
                {
                    "kind": "grade-legacy-enrichment-v1",
                    "dataset_id": dataset_id,
                    "dataset_identity": identity,
                    "source_sha256": file_hash(args.sessions),
                    "sessions": len(traces),
                    "scope": "replayed evidence only; old preference labels are not imported",
                },
            )
    elif args.command == "prepare-judge":
        traces, pairs = load_pools(args.pools)
        if args.calibration_pairs:
            from kreda.rl.collection import calibration_pairs
            pairs = calibration_pairs(traces,args.calibration_pairs)
        if not pairs:
            raise ValueError("no continuation pairs; generate a shared-prefix pool first")
        prepare_judge(traces, pairs, args.output)
    elif args.command in {"run-judge", "run-blind"}:
        from kreda.rl.judge_runner import run_judge

        report = run_judge(
            args.judge,
            args.output,
            model=args.model,
            base_url=args.base_url,
            max_calls=args.max_calls,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            thinking=args.thinking,
            reasoning_effort=args.reasoning_effort,
            workers=args.workers,
            api_key=os.environ.get("KREDA_JUDGE_API_KEY") or os.environ.get("GRADE_JUDGE_API_KEY"),
        )
        if report["missing"]:
            raise SystemExit(
                f"Judge incomplete: {report}. Resume this command; max-calls is a cumulative budget."
            )
    elif args.command == "import-labels":
        verify_publication(args.judge)
        manifest = json.loads((args.judge / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("prompt_revision"):
            raise ValueError(
                "use scripts/revise_kreda_judge.py import-labels to preserve prompt versions"
            )
        if not 0 <= args.minimum_confidence <= 1:
            raise ValueError("confidence threshold must be in [0,1]")
        pairs = read_jsonl(args.judge / "pairs.jsonl")
        responses = [row for p in args.responses for row in read_jsonl(p)]
        accepted, rejected = reconcile(pairs, responses, minimum_confidence=args.minimum_confidence)
        with publication(args.output) as path:
            write_jsonl(path / "accepted.jsonl", accepted)
            write_jsonl(path / "rejected.jsonl", rejected)
            write_json(
                path / "manifest.json",
                {
                    "judge_sha256": file_hash(args.judge / "files.json"),
                    "response_sha256": [file_hash(p) for p in args.responses],
                    "accepted": len(accepted),
                    "rejected": len(rejected),
                    "minimum_confidence": args.minimum_confidence,
                },
            )
    elif args.command == "fit-reward":
        verify_publication(args.labels)
        verify_publication(args.judge)
        label_manifest = json.loads((args.labels / "manifest.json").read_text(encoding="utf-8"))
        if label_manifest["judge_sha256"] != file_hash(args.judge / "files.json"):
            raise ValueError("labels belong to another judge dataset")
        traces, pairs = load_pools([args.judge])
        accepted=read_jsonl(args.labels / "accepted.jsonl")
        if args.calibration_judge or args.calibration_labels:
            if not args.calibration_judge or not args.calibration_labels:
                raise ValueError("provide both calibration judge and labels")
            verify_publication(args.calibration_labels)
            cm=json.loads((args.calibration_judge/"manifest.json").read_bytes())
            lm=json.loads((args.calibration_labels/"manifest.json").read_bytes())
            if cm.get("version")!="kreda-cross-prefix-v1" or lm["judge_sha256"]!=file_hash(args.calibration_judge/"files.json"):
                raise ValueError("calibration provenance mismatch")
            traces,pairs=load_pools([args.judge,args.calibration_judge])
            accepted+=read_jsonl(args.calibration_labels/"accepted.jsonl")
        fit_reward(
            traces,
            pairs,
            accepted,
            args.output,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            label_smoothing=args.label_smoothing,
            seed=args.seed,
            feature_mode=args.feature_mode,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            patience=args.patience,
            evaluate_test=not args.skip_test,
        )
    elif args.command == "fit-potential":
        traces, _ = load_pools(args.pools)
        fit_potential(
            traces,
            args.reward,
            args.output,
            epochs=args.epochs,
            seed=args.seed,
            evaluate_test=not args.skip_test,
            threads=args.threads,
            progress=args.progress,
        )
    elif args.command == "train-policy":
        train_policy(
            config,
            store,
            dataset_id,
            identity,
            reward_path=args.reward,
            potential_path=args.potential,
            mode=args.mode,
            checkpoint=args.initial_checkpoint,
            output=args.output,
            seed=args.seed,
            workers=args.workers,
            backend=args.backend,
            rollout_steps=args.rollout_steps,
            batch_size=args.batch_size,
            timesteps=args.timesteps,
            threads=args.threads,
        )
    elif args.command == "evaluate":
        evaluate_policy(
            config,
            store,
            dataset_id,
            checkpoint=args.checkpoint,
            reward_path=args.reward,
            output=args.output,
            episodes=args.episodes,
            seed_base=args.seed_base,
        )
    print(f"Completed {args.command}: {args.output}")


if __name__ == "__main__":
    main()
