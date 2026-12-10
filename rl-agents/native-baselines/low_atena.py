
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from contextlib import ExitStack
from pathlib import Path

from kreda.baselines.atena_progress import TrainingProgress
from kreda.baselines.atena_schema import create_runtime, reset_seeded
from kreda.baselines.sources import verify_sources
from kreda.rl.io import canonical, digest, file_hash, publication, verify_publication, write_json


def clean(value):
    if hasattr(value, "_asdict"):
        return {key: clean(v) for key, v in value._asdict().items()}
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def model_hash(agent):
    result = hashlib.sha256()
    for name, parameter in sorted(agent.model.namedparams()):
        result.update(name.encode())
        result.update(parameter.array.tobytes())
    return result.hexdigest()


def native_reward_checks(env):
    
    import numpy as np

    reset_seeded(env, 0)
    import Utilities.Configuration.config as cfg

    previous = cfg.arch
    cfg.arch = "FFGaussian"
    _, back, _, info = env.step(np.array([0, 0, 0, 0., 0, 0]))
    back_humanity = info["reward_info"].humanity
    column = env.env_dataset_prop.KEYS.index("redshift")
    term = float(env.data.redshift.dropna().iloc[0])
    _, _, _, filtered = env.step(np.array([1, column, 2, 0., 0, 0]), filter_term=term)
    _, _, _, grouped = env.step(np.array([2, column, 0, 0., 0, 0]))
    cfg.arch = previous
    humanity = [back_humanity, filtered["reward_info"].humanity, grouped["reward_info"].humanity]
    if back != -1 or any(v != 0 for v in humanity):
        raise ValueError("ATENA official basic reward invariants failed")
    return {"back_at_root": back, "humanity": 0,
            "filter": clean(vars(filtered["reward_info"])),
            "group": clean(vars(grouped["reward_info"]))}


def train(request, source_root, output):
    import numpy as np

    workers, steps = request["workers"], request["timesteps"]
    from kreda.baselines.atena_parallel import ProcessEnvironments, validate_count
    processes = validate_count(workers, request.get('env_processes', 1))
    initializing = request.get('initialize_only', False)
    if initializing and (steps != 0 or request.get('resume_policy') or request.get('feedback') or request.get('offset_steps')):
        raise ValueError('invalid zero-step ATENA initialization')
    if (not initializing and steps < 1) or min(workers, request['horizon'], request['update_interval'],
                                                request['batch_size'], request['epochs']) < 1:
        raise ValueError('invalid ATENA training counts')
    if steps % (workers * request["horizon"]) or steps % request["update_interval"]:
        raise ValueError("timesteps must be divisible by workers*horizon and update_interval")
    with publication(output) as out, TrainingProgress(steps) as progress, ExitStack() as resources:
        print(f"ATENA: loading native environment, vector_envs={workers}, interactions={steps}",
              flush=True)
        factory, agent, _, settings = create_runtime(source_root, request)
        progress.update(phase="creating environments")
        use_pool = processes > 1 or bool(request.get("dynamic_slots"))
        envs = [] if initializing else [factory() for _ in range(1 if use_pool else workers)]
        progress.update(phase='native reward checks')
        checks = {} if initializing else native_reward_checks(envs[0])
        if not initializing:
            print('ATENA: official reward checks passed; starting PPO', flush=True)
        progress.update(phase='resetting environments')
        parallel = None
        if use_pool and not initializing:
            parallel = resources.enter_context(ProcessEnvironments(source_root, request))
            observations = parallel.observations
            settings['rng_streams'] = 'independent per vector slot; ordered synchronous PPO batches'
            settings['environment_python_hash_seed'] = 0
            settings['scheduling'] = getattr(parallel, 'scheduling', 'static-shards')
        else:
            observations = [reset_seeded(env, request["seed"] * 1000003 + request.get("offset_steps",0) + i)
                            for i, env in enumerate(envs)]
        settings['env_processes'] = processes
        offset0=request.get('offset_steps',0)
        schedule=request.get('schedule_steps',steps)
        if request.get('resume_policy'):
            parent=Path(request['resume_policy'])
            verify_publication(parent)
            previous=json.loads((parent/'run_metadata.json').read_bytes())
            if previous.get('profile')!='lowmem10-v1' or previous['configuration']['seed']!=request['seed'] or previous.get('total_policy_interactions')!=offset0 or previous['configuration']['dataset_id']!=request['dataset_id']:
                raise ValueError('wrong ATENA starting policy')
            for name,expected in previous['checkpoint_hashes'].items():
                if file_hash(parent/'checkpoint'/name)!=expected: raise ValueError('ATENA starting file mismatch')
            agent.load(str(parent/'checkpoint'))
            agent.optimizer.alpha=.0003*(1-offset0/schedule)
            agent.clip_eps=.2*(1-offset0/schedule)
        if request.get('feedback'):
            from kreda.baselines.native_feedback import Feedback
            scorers=[Feedback(request['feedback']) for _ in range(workers)]
        initial = model_hash(agent)
        total_reward, humanity = 0., 0.
        for offset in range(0, steps, workers):
            progress.update(phase="policy inference")
            actions = agent.batch_act_and_train(observations)
            if parallel:
                progress.update(phase=f'waiting for {processes} environment processes')
                results = parallel.exchange('step', actions.tolist())
                progress.update(interactions=offset + workers)
                if (offset + workers) % 640 == 0 or offset == 0:
                    m = parallel.last_metrics
                    print(f"ATENA: parallel_batch interactions={offset + workers}, "
                          f"wall_s={m['wall_s']:.3f}, effective_cores={m['effective_cores']:.2f}, "
                          f"slowest_work_item_s={max(x['wall_s'] for x in m['shards']):.3f}, "
                          f"scheduling={settings['scheduling']}", flush=True)
            else:
                results = []
                for index, (env, action) in enumerate(zip(envs, actions)):
                    progress.update(phase=f"environment {index + 1}/{workers}")
                    obs, reward, done, info = env.step(int(action))
                    detail={'humanity': info['reward_info'].humanity}
                    if request.get('feedback'): detail['features']=native_features(info,request,(offset//workers)%request['horizon'])
                    results.append((obs,reward,done,detail))
                    progress.update(interactions=offset + index + 1)
            next_observations, rewards, dones, infos = map(list, zip(*results))
            if request.get('feedback'):
                rewards=[scorer.advance_row(info['features'],done) for scorer,info,done in zip(scorers,infos,dones)]
            if not np.isfinite(rewards).all() or not np.isfinite(next_observations).all():
                raise ValueError("ATENA produced nonfinite observations/rewards")
            progress.update(phase="PPO observe/update")
            agent.batch_observe_and_train(next_observations, rewards, dones, [False] * workers)
            progress.update(updates=int(agent.optimizer.t))
            total_reward += sum(rewards)
            humanity += sum(info['humanity'] for info in infos)
            
            fraction = (offset0 + offset + workers) / schedule
            agent.optimizer.alpha = .0003 * (1 - fraction)
            agent.clip_eps = .2 * (1 - fraction)
            if (offset + workers) % request["update_interval"] == 0 or offset + workers == steps:
                print(f"ATENA: interactions={offset + workers}/{steps}, "
                      f"optimizer_updates={int(agent.optimizer.t)}", flush=True)
            progress.update(phase="resetting completed environments")
            seeds = [request['seed'] * 1000003 + offset0 + offset + workers + i if done else None
                     for i, done in enumerate(dones)]
            if parallel:
                reset = parallel.exchange('reset', seeds) if any(dones) else [None] * workers
                observations = [r if done else obs for r, done, obs in
                                zip(reset, dones, next_observations)]
            else:
                observations = [reset_seeded(env, s) if s is not None else obs
                                for env, s, obs in zip(envs, seeds, next_observations)]
        if any(not np.isfinite(p.array).all() for p in agent.model.params()):
            raise ValueError("nonfinite ATENA model parameters")
        progress.update(phase="saving checkpoint")
        agent.save(str(out / "checkpoint"))
        checkpoint_hashes = {p.name: file_hash(p) for p in (out / "checkpoint").iterdir()}
        meta = {
            "kind": "atena-native-basic-v1", "method": "ATENA",
            "algorithm": "official ChainerRL PPO / FFParamSoftmax",
            "source_revision": verify_sources("atena", source_root)["revision"],
            "configuration": request, "settings": settings,
            "smoke_only": request.get("smoke_only", False),
            "actual_interactions": steps, "optimizer_updates": int(agent.optimizer.t),
            "parameters_changed": model_hash(agent) != initial,
            "coherency": "official-basic; humanity=0; original penalties retained",
            "reward_checks": checks, "reward_sum": total_reward, "humanity_sum": humanity,
            "checkpoint_hashes": checkpoint_hashes,
            "dependency_versions": {name: importlib.metadata.version(name)
                                    for name in ["chainer", "chainerrl", "gym", "numpy", "pandas", "scipy"]},
            "compatibility": ["SciPy random alias", "seed restored after upstream reset",
                              "ordered vector environments, native batched PPO; execution in settings",
                              "reward scale 1 (actual upstream envs.py behavior)"],
        }
        meta.update(profile='lowmem10-v1', parent_sha256=file_hash(Path(request['resume_policy'])/'files.json') if request.get('resume_policy') else None, total_policy_interactions=offset0+steps)
        if request.get('feedback'):
            meta.update(method='ATENA+WADE',feedback_sha256=file_hash(request['feedback']),total_policy_interactions=offset0+steps)
        if initializing:
            meta['release_initialization'] = True
        if request.get('release_round'):
            meta.update(release_round=request['release_round'], wade_interactions=offset0 + steps)
        write_json(out / "run_metadata.json", meta)
    return meta


def population_evidence(frame, edges):
    import numpy as np

    statistics = {}
    for column, bins in edges.items():
        values = frame[column].dropna().to_numpy(dtype=float)
        statistics[column] = {
            "valid_count": len(values), "missing_count": int(frame[column].isna().sum()),
            "mean": float(values.mean()) if len(values) else None,
            "std": float(values.std()) if len(values) else None,
            "bin_counts": np.histogram(values, bins)[0].tolist(),
        }
    return clean({"row_count": len(frame), "statistics": statistics})


_population_cache = {}


def native_features(info,request,index):
    import numpy as np
    from kreda.baselines.native_feedback import features
    edges={col:np.array([-np.inf,*values[1:-1],np.inf]) for col,values in request['histogram_edges'].items()}
    frame,group=info['raw_display']
    state=clean(info['state'])
    key=(request['dataset_id'],canonical(state['filtering']),len(frame),canonical(request['histogram_edges']))
    if key not in _population_cache:
        if len(_population_cache)>=256: _population_cache.pop(next(iter(_population_cache)))
        _population_cache[key]=population_evidence(frame,edges)
    return features({'step_index':index,'filtered_population':_population_cache[key],'raw_action':info['raw_action'],'query_state':state,'grouped_rows':0 if group is None else len(group)})


def evaluate(request, source_root, output, checkpoint, episodes, seed_base, allow_smoke):
    import numpy as np

    if episodes < 1:
        raise ValueError("episodes must be positive")
    verify_publication(checkpoint)
    meta = json.loads((checkpoint / "run_metadata.json").read_text(encoding="utf8"))
    if meta["kind"] != "atena-native-basic-v1":
        raise ValueError("not an ATENA basic checkpoint")
    if meta["smoke_only"] and not allow_smoke:
        raise ValueError("smoke ATENA models cannot be used for formal evaluation")
    for key in ["dataset_id", "dataset_sha256", "context", "horizon", "row_limit"]:
        if request.get(key) != meta["configuration"].get(key):
            raise ValueError(f"ATENA checkpoint mismatch: {key}")
    for name, expected in meta["checkpoint_hashes"].items():
        if Path(name).name != name or file_hash(checkpoint / "checkpoint" / name) != expected:
            raise ValueError("ATENA checkpoint hash mismatch")
    factory, agent, frame, _ = create_runtime(source_root, meta["configuration"])
    agent.load(str(checkpoint / "checkpoint"))
    env = factory()
    columns = ["u", "g", "r", "i", "z", "petroRad_r", "redshift"]
    if request.get("histogram_edges"):
        edges = {c: [-np.inf, *values[1:-1], np.inf]
                 for c, values in request["histogram_edges"].items()}
    else:
        edges = {c: np.r_[-np.inf, np.unique(np.quantile(frame[c].dropna(),
                               np.linspace(0, 1, 11)))[1:-1], np.inf] for c in columns}
    with publication(output) as out:
        with (out / "traces.jsonl").open("w", encoding="utf8") as stream:
            for seed in range(seed_base, seed_base + episodes):
                observation = reset_seeded(env, seed)
                records = []
                for step in range(request["horizon"]):
                    if step==5 and request.get('branch') is not None:
                        import random
                        rng_seed=seed+10000000*(request['branch']+1)
                        np.random.seed(rng_seed);random.seed(rng_seed)
                    action = int(agent.act(observation))
                    observation, reward, done, info = env.step(action)
                    filtered, grouped = info["raw_display"]
                    records.append(clean({
                        "step_index": step, "action_index": action,
                        "action": info["action"], "raw_action": info["raw_action"],
                        "query_state": info["state"], "display": env.dhist[-1],
                        "filtered_population": population_evidence(filtered, edges),
                        "grouped_rows": len(grouped) if grouped is not None else None,
                        "grouped_preview": json.loads(grouped.head(50).to_json(
                            orient="split")) if grouped is not None else None,
                        "grouped_preview_limit": 50,
                        "reward": reward, "reward_components": vars(info["reward_info"]),
                        "done": done,
                    }))
                agent.stop_episode()
                trace = {"schema_version": "atena-native-trace-v1", "method": "ATENA",
                         "dataset_id": request["dataset_id"], "context": request["context"],
                         "seed": seed, "horizon": request["horizon"], "split": "train" if request.get("branch") is not None else "evaluation",
                         "root": population_evidence(frame, edges), "histogram_edges": clean(edges),
                         "steps": records}
                trace["trace_id"] = digest(trace)
                stream.write(canonical(trace) + "\n")
        write_json(out / "metrics.json", {
            "method": "ATENA", "sessions": episodes, "seed_base": seed_base,
            "smoke_only": meta["smoke_only"], "checkpoint_hashes": meta["checkpoint_hashes"],
            "scope": "native actions and database evidence; independent quality evaluation pending",
        })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "evaluate"])
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-base", type=int, default=200000)
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()
    verify_sources("atena", args.sources)
    request = json.loads(args.config.read_text(encoding="utf8"))
    actual_hash = file_hash(request["dataset_path"])
    if request.get("dataset_sha256", actual_hash) != actual_hash:
        raise ValueError("ATENA input CSV hash mismatch")
    request["dataset_sha256"] = actual_hash
    if args.mode == "train":
        result = train(request, args.sources, args.output)
        print(canonical({k: result[k] for k in ["method", "actual_interactions", "smoke_only"]}))
    else:
        evaluate(request, args.sources, args.output, args.checkpoint,
                 args.episodes, args.seed_base, args.allow_smoke)


if __name__ == "__main__":
    main()
