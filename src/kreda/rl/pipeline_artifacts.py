
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from kreda.baselines.sources import source_lock
from kreda.rl.io import digest, file_hash, verify_publication
from kreda.rl.pipeline_plan import model_id


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(actual, expected, field):
    if actual != expected:
        raise ValueError(f"{field} mismatch: expected {expected!r}, found {actual!r}")


def ready(path, kind):
    path = Path(path)
    if (path / "INCOMPLETE").exists():
        return False
    if kind == "source":
        return (path / "run_metadata.json").is_file() and (path / "checkpoints/final.zip").is_file()
    return (path / "files.json").is_file()


def validate(task, path, protocol, resolved):
    path = Path(path)
    kind, method, seed = task["kind"], task["method"], task["seed"]
    if (path / "INCOMPLETE").exists():
        raise ValueError(f"incomplete artifact: {path}")
    if kind != "source":
        verify_publication(path)
    receipt = {"path": str(path), "method": method, "seed": seed, "kind": kind}
    if kind == "development":
        return {**receipt, **validate_rollouts(task, path, protocol, resolved)}
    meta = read(path / "run_metadata.json")
    if method in {"ppo", "grade", "terminal"}:
        model = path / "checkpoints/final.zip"
        sha = file_hash(model)
        if method == "ppo":
            require(sha, protocol["initializations"][str(seed)]["sha256"], "PPO hash")
        else:
            require(sha, meta.get("checkpoint_sha256"), "checkpoint hash")
            require(meta.get("kind"), "grade-policy-v1", "model kind")
            for key in ("dataset_id", "context", "horizon", "max_candidates"):
                require(meta.get(key), protocol[key], key)
            require(meta.get("reward"), {"mode": "potential" if method == "grade" else "terminal",
                                        "artifact_hash": protocol["reward_sha256"]}, "reward")
            require(meta.get("potential_hash"), protocol["potential_sha256"]
                    if method == "grade" else None, "Phi")
            require(meta.get("initialization", {}).get("checkpoint_sha256"),
                    protocol["initializations"][str(seed)]["sha256"], "initialization")
            require(meta["initialization"].get("transfer_mode"),
                    "policy_state_fresh_optimizer", "optimizer reset")
            for key, value in {"new_interactions": 102400, "actual_interactions": 102400,
                               "workers": 16, "rollout_steps": 256, "batch_size": 512,
                               "gamma": 1.}.items():
                require(meta.get(key), value, key)
        require(meta.get("seed"), seed, "seed")
        with zipfile.ZipFile(model) as archive:
            steps = json.loads(archive.read("data"))["num_timesteps"]
        require(steps, 102400, "checkpoint num_timesteps")
        return {**receipt, "checkpoint_sha256": sha, "actual_interactions": steps,
                "total_policy_interactions": 102400 if method == "ppo" else 204800}
    require(meta.get("smoke_only"), False, "smoke_only")
    require(meta.get("source_revision"), source_lock(method)["revision"], "official revision")
    require(meta.get("actual_interactions"), 204800, "actual_interactions")
    if method == "atena":
        require(meta.get("kind"), "atena-native-basic-v1", "model kind")
        config = meta["configuration"]
        if task.get('encoded_statistics'):
            require(config.get('encoded_statistics'), True, 'ATENA encoded statistics')
            require(meta['settings'].get('encoded_statistics'), task.get('encoded_implementation', 'immutable-root-codes-v1'), 'ATENA statistics implementation')
        if task.get('dynamic_slots'):
            require(config.get('dynamic_slots'), True, 'ATENA dynamic scheduling')
            require(meta['settings'].get('scheduling'), 'dynamic-slots', 'ATENA slot scheduling implementation')
        for key in ("dataset_id", "context", "horizon"):
            require(config.get(key), protocol[key], key)
        require(config.get("dataset_sha256"), protocol["identity"]["csv_sha256"], "CSV hash")
        for key, value in {"seed": seed, "workers": 64, "timesteps": 204800,
                           "update_interval": 2048, "batch_size": 64, "epochs": 10,
                           "stack_obs_num": 3, "row_limit": None, "data_cache_size": 32}.items():
            require(config.get(key), value, key)
        if config.get("execution_backend", "official") not in {"official", "vectorized-v1", "cached-v2"}:
            raise ValueError("unknown ATENA backend")
        if task.get("execution_backend"):
            require(config.get("execution_backend"), task["execution_backend"], "ATENA backend")
            require(config.get("env_processes"), task.get('atena_env_processes', 1), "ATENA environment processes")
            require(meta["settings"].get("environment_python_hash_seed"), 0, "ATENA environment hash seed")
        elif task.get("fresh_atena"):
            require(config.get("execution_backend"), "vectorized-v1", "fresh ATENA backend")
        require(meta["reward_checks"]["humanity"], 0, "ATENA humanity")
        require(meta["parameters_changed"], True, "ATENA parameter updates")
        if meta["optimizer_updates"] <= 0 or not meta["checkpoint_hashes"]:
            raise ValueError("ATENA did not update/save model")
        for name, sha in meta["checkpoint_hashes"].items():
            if Path(name).name != name:
                raise ValueError("invalid ATENA checkpoint name")
            require(file_hash(path / "checkpoint" / name), sha, "ATENA checkpoint hash")
        return {**receipt, "checkpoint_hashes": meta["checkpoint_hashes"],
                "checkpoint_sha256": digest(meta["checkpoint_hashes"]),
                "execution_backend": config.get("execution_backend", "official"),
                "actual_interactions": 204800, "total_policy_interactions": 204800}
    require(meta.get("kind"), "dora-a3c-v1", "model kind")
    if task.get("execution_backend"):
        require(meta["options"].get("execution_backend"), task["execution_backend"], "DORA backend")
    for key in ("dataset_id", "context", "horizon", "max_candidates"):
        require(meta.get(key), protocol[key], key)
    require(meta.get("seed"), seed, "seed")
    require(meta["targets"]["targets_sha256"], protocol["targets_sha256"], "DORA target hash")
    for key, value in {"workers": task.get('dora_workers', 1), "episodes": 10240, "update_interval": 20,
                       "lstm_steps": 5, "smoke": False, "gamma": .99,
                       "actor_lr": .00003, "critic_lr": .00003, "entropy_beta": .01}.items():
        require(meta["options"].get(key), value, f"DORA {key}")
    if 'dora_torch_threads' in task:
        require(meta['options'].get('torch_threads'), task['dora_torch_threads'], 'DORA tensor threads')
        require(meta['options'].get('parallel_networks'), task.get('dora_parallel_networks', False),
                'DORA parallel networks')
    require(meta["reward"]["familiarity"], .75, "familiarity weight")
    require(meta["reward"]["counter_curiosity"], .25, "curiosity weight")
    require(meta["completed_episodes"], 10240, "DORA episodes")
    if not all(meta["parameters_changed"].values()) or meta["updates"] <= 0:
        raise ValueError("DORA did not update all networks")
    require(file_hash(path / "model.pt"), meta["checkpoint_sha256"], "DORA checkpoint hash")
    return {**receipt, "checkpoint_sha256": meta["checkpoint_sha256"],
            "actual_interactions": 204800, "total_policy_interactions": 204800}


def validate_rollouts(task, path, protocol, resolved):
    from kreda.rl.schema import Trace

    method = task["method"]
    meta = read(path / "metrics.json")
    require(meta.get("sessions"), task["episodes"], "sessions")
    if method == "atena":
        require(meta.get("smoke_only"), False, "smoke_only")
        require(meta.get("checkpoint_hashes"),
                resolved[model_id(method, task["seed"])]["checkpoint_hashes"], "checkpoint hashes")
    else:
        expected = (resolved[model_id(method, task["seed"])]["checkpoint_sha256"]
                    if method != "random" else None)
        require(meta.get("checkpoint_sha256"), expected, "evaluation checkpoint hash")
        if method == "dora":
            require(meta.get("smoke_only"), False, "smoke_only")
    seen, ids = [], set()
    with (path / "traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            for key in ("dataset_id", "context", "horizon"):
                require(row.get(key), protocol[key], key)
            require(len(row["steps"]), protocol["horizon"], "steps / horizon")
            require([step["step_index"] for step in row["steps"]],
                    list(range(protocol["horizon"])), "step sequence")
            require(row.get("split"), "evaluation", "split")
            if method == "atena":
                require(row["schema_version"], "atena-native-trace-v1", "trace schema")
                require(row["trace_id"], digest({k: v for k, v in row.items() if k != "trace_id"}),
                        "ATENA trace digest")
                for step in row["steps"]:
                    if not {"query_state", "filtered_population", "grouped_rows",
                            "grouped_preview", "grouped_preview_limit"} <= step.keys():
                        raise ValueError("ATENA native evidence missing")
                    require(step["reward_components"]["humanity"], 0, "ATENA humanity")
            else:
                Trace.model_validate(row)
                require(row["trace_id"], digest({k: row[k] for k in ("dataset_id", "context", "steps")}),
                        "trace digest")
            seen.append(row["seed"])
            ids.add(row["trace_id"])
    require(seen, list(range(task["seed_base"], task["seed_base"] + task["episodes"])),
            "rollout seeds / count")
    return {"sessions": len(seen), "seed_base": task["seed_base"],
            "distinct_trace_ids": len(ids), "traces_sha256": file_hash(path / "traces.jsonl"),
            "checkpoint_sha256": meta.get("checkpoint_sha256"),
            "diagnostics": {k: meta.get(k) for k in ("effective_action_rate", "mean_reward_model_score")},
            "scope": "development execution/evidence checks; no independent quality score"}
