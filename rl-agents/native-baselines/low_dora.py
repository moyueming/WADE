
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from threading import Lock
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from kreda.baselines.dora_environment import DoraEnvironment
from kreda.baselines.dora_networks import DualActorCritic, keras_initialization
from kreda.baselines.dora_reward import CounterCuriosity
from kreda.baselines.sources import source_lock
from kreda.baselines.targets import validate_target_provenance
from kreda.rl.io import file_hash, publication, write_json


@dataclass(frozen=True)
class A3CConfig:
    workers: int = 6
    episodes: int = 5120
    update_interval: int = 20
    lstm_steps: int = 5
    gamma: float = .99
    actor_lr: float = .00003
    critic_lr: float = .00003
    entropy_beta: float = .01
    smoke: bool = False
    execution_backend: str = "reference"
    torch_threads: int = 1
    parallel_networks: bool = False

    def validate(self):
        if self.torch_threads < 1:
            raise ValueError('torch_threads must be positive')
        if min(self.workers, self.episodes, self.update_interval, self.lstm_steps) < 1:
            raise ValueError("A3C counts must be positive")
        if self.episodes < self.workers:
            raise ValueError("episodes must be at least workers")
        if not 0 <= self.gamma <= 1 or min(self.actor_lr, self.critic_lr) <= 0:
            raise ValueError("invalid A3C optimizer parameters")
        if self.execution_backend not in {"reference", "cached-v2"}:
            raise ValueError("unknown DORA execution backend")


def n_step_targets(rewards, next_value, done, gamma):
    result = np.zeros(len(rewards), dtype=np.float64)
    value = 0. if done else float(next_value)
    for index in reversed(range(len(rewards))):
        value = float(rewards[index]) + gamma * value
        result[index] = value
    return result


def _parameter_hash(module):
    result = hashlib.sha256()
    for parameter in module.parameters():
        result.update(parameter.detach().numpy().tobytes())
    return result.hexdigest()


def _actor_loss(network, states, actions, advantages, entropy_beta):
    logits = network(states)
    probabilities = torch.softmax(logits, dim=-1)
    entropy = -(probabilities * torch.log_softmax(logits, dim=-1)).sum(-1).mean()
    
    policy = (F.cross_entropy(logits, actions, reduction="none") * advantages).mean()
    return policy - entropy_beta * entropy


def update_networks(model, optimizers, states, operations, set_actions, op_actions,
                    advantages, returns, entropy_beta, executor=None):
    
    def update(name):
        network = getattr(model, name)
        if name == 'critic':
            loss = F.mse_loss(network(states).flatten(), returns)
        else:
            loss = _actor_loss(network, states if name == 'set_actor' else operations,
                               set_actions if name == 'set_actor' else op_actions,
                               advantages, entropy_beta)
        if not torch.isfinite(loss):
            raise ValueError(f'nonfinite DORA {name} loss')
        optimizers[name].zero_grad()
        loss.backward()
        if any(not torch.isfinite(p.grad).all() for p in network.parameters() if p.requires_grad):
            raise ValueError(f'nonfinite DORA {name} gradient')
        optimizers[name].step()

    names = ['set_actor', 'operation_actor', 'critic']
    if executor is None:
        for name in names:
            update(name)
    else:
        
        
        futures = [executor.submit(update, name) for name in names]
        errors = []
        for future in futures:
            try:
                future.result()
            except BaseException as error:
                errors.append(error)
        if errors:
            raise errors[0]


def train_dora(config, store, dataset_id, identity, targets, target_metadata, *,
               output, seed, options=None, continuation=None, feedback=None, release_round=None,
               expected_offset=None, initialize_only=False):
    options = options or A3CConfig()
    options.validate()
    if initialize_only and (continuation or feedback or expected_offset):
        raise ValueError('invalid zero-step DORA initialization')
    episodes = 0 if initialize_only else options.episodes
    if config.max_candidates != 10:
        raise ValueError("official DORA requires 10 candidate slots")
    if not targets or set(map(str, targets)) - set(store.object_ids):
        raise ValueError("DORA targets must be nonempty and present in the database")
    if not options.smoke:
        validate_target_provenance(targets, target_metadata, dataset_id)
    torch.set_num_threads(options.torch_threads)
    torch.manual_seed(seed)
    with publication(output) as out, ExitStack() as resources:
        update_pool = (resources.enter_context(ThreadPoolExecutor(max_workers=3))
                       if options.parallel_networks else None)
        print(f"DORA: initializing native-size={not options.smoke}, workers={options.workers}, "
              f"episodes={episodes}, horizon={config.horizon}", flush=True)
        prototype = DoraEnvironment(store, targets, horizon=config.horizon)
        model = DualActorCritic(prototype.width * 10, prototype.width,
                               prototype.operation_dim, smoke=options.smoke)
        keras_initialization(model)
        names = ["set_actor", "operation_actor", "critic"]
        initial = {name: _parameter_hash(getattr(model, name)) for name in names}
        optimizers = {
            name: torch.optim.Adam(getattr(model, name).parameters(),
                                   lr=options.critic_lr if name == "critic" else options.actor_lr,
                                   eps=1e-7)
            for name in names
        }
        if feedback and not continuation:
            raise ValueError('continuation requires fitted feedback')
        episode_offset=0
        prior_counts={}
        if continuation:
            from kreda.rl.io import verify_publication
            import json
            parent = Path(continuation)
            verify_publication(parent)
            meta = json.loads((parent/'run_metadata.json').read_bytes())
            if (meta.get('profile') != 'lowmem10-v1' or meta['seed'] != seed or meta['options'] != asdict(options)
                    or meta['dataset_id'] != dataset_id or meta['context'] != config.context or meta['horizon'] != config.horizon
                    or meta.get('total_policy_interactions') != (expected_offset if expected_offset is not None else options.episodes * config.horizon)
                    or meta['checkpoint_sha256'] != file_hash(parent/'model.pt')):
                raise ValueError('wrong DORA starting policy')
            saved = torch.load(parent/'model.pt', map_location='cpu', weights_only=True, mmap=True)
            if saved['targets'] != list(map(str,targets)):
                raise ValueError('wrong DORA targets')
            model.load_state_dict(saved['model'])
            prior_counts = saved['counters']
            episode_offset = meta['total_policy_interactions'] // config.horizon
            for name in names: optimizers[name].load_state_dict(saved['optimizers'][name])
            del saved
        if options.workers != 1 or options.parallel_networks:
            raise ValueError("lowmem requires one sampler and sequential updates")
        local_models = [model]
        for local in local_models:
            local.cached_inference = options.execution_backend == "cached-v2"
        if episodes:
            print("DORA: networks initialized; starting A3C rollouts", flush=True)
        lock = Lock()
        counts, logs = dict(prior_counts), []
        updates = [0]
        started = time.monotonic()

        def worker(worker_id):
            env = DoraEnvironment(store, targets, horizon=config.horizon,
                                  execution_backend=options.execution_backend, context=config.context if feedback else None)
            if feedback:
                from kreda.baselines.native_feedback import Feedback
                scorer=Feedback(feedback)
            local = local_models[worker_id]
            curiosity = CounterCuriosity(counts, config.horizon)
            for episode in range(worker_id, episodes, options.workers):
                episode_seed = seed * 1000003 + episode_offset + episode
                rng = np.random.default_rng(episode_seed)
                state = env.reset(seed=episode_seed)
                curiosity.reset()
                set_history = [np.full(env.width * 10, -1.) for _ in range(options.lstm_steps)]
                op_history = [np.full(env.width, -1.) for _ in range(options.lstm_steps)]
                set_history[-1] = state
                batch = []
                total_f, total_c, policy_return = 0., 0., 0.
                for step in range(config.horizon):
                    selected = local.sample("set_actor", set_history, env.set_mask(), rng)
                    op_history = op_history[1:] + [env.operation_state(selected)]
                    operation = local.sample("operation_actor", op_history,
                                             env.operation_mask(selected), rng)
                    state, familiarity, done, key = env.step(selected, operation)
                    with lock:
                        intrinsic = curiosity.visit(key)
                    reward = .75 * familiarity + .25 * intrinsic
                    if feedback:
                        reward=scorer.advance(env.env.steps[-1].model_dump(mode='json'),done)
                    policy_return += reward
                    total_f += familiarity
                    total_c += intrinsic
                    batch.append((set_history, op_history, selected, operation, reward))
                    next_history = set_history[1:] + [state]
                    if len(batch) == options.update_interval or done:
                        states = torch.tensor(np.asarray([b[0] for b in batch]), dtype=torch.float64)
                        operations = torch.tensor(np.asarray([b[1] for b in batch]),
                                                  dtype=torch.float64)
                        with torch.no_grad():
                            bootstrap = local.critic(torch.tensor(np.asarray(next_history)[None],
                                                                   dtype=torch.float64)).item()
                            returns = torch.tensor(n_step_targets([b[4] for b in batch],
                                                                   bootstrap, done, options.gamma))
                            advantages = returns - local.critic(states).flatten()
                        with lock:
                            update_networks(model, optimizers, states, operations,
                                            torch.tensor([b[2] for b in batch]),
                                            torch.tensor([b[3] for b in batch]),
                                            advantages, returns, options.entropy_beta, update_pool)
                            curiosity.flush()
                            updates[0] += 1
                        batch = []
                    set_history = next_history
                with lock:
                    logs.append({"episode": episode, "worker": worker_id,
                                 "familiarity": total_f, "curiosity": total_c,
                                 "reward": policy_return,
                                 "target_coverage": len(env.reward.best) / len(env.reward.targets)})
                    if len(logs) % 100 == 0 or len(logs) == episodes:
                        elapsed = time.monotonic() - started
                        print(f"DORA: episodes={len(logs)}/{episodes}, "
                              f"interactions={len(logs) * config.horizon}, updates={updates[0]}, "
                              f"elapsed_s={elapsed:.1f}, "
                              f"fps={len(logs) * config.horizon / elapsed:.2f}",
                              flush=True)

        if episodes:
            with ThreadPoolExecutor(max_workers=options.workers) as executor:
                list(executor.map(worker, range(options.workers)))
        training_seconds = time.monotonic() - started
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("nonfinite DORA parameters")
        checkpoint = out / "model.pt"
        torch.save({"model": model.state_dict(), "optimizers": {
            name: optimizer.state_dict() for name, optimizer in optimizers.items()
        }, "counters": counts, "targets": list(map(str, targets))}, checkpoint)
        metadata = {
            "kind": "dora-a3c-v1", "method": "DORA", "algorithm": "dual-actor-A3C",
            "implementation": "PyTorch port; shared Galaxy executor; serialized shared updates",
            "source_revision": source_lock("dora")["revision"], "seed": seed,
            "dataset_id": dataset_id, "identity": identity, "context": config.context,
            "horizon": config.horizon, "max_candidates": config.max_candidates,
            "options": asdict(options), "smoke_only": options.smoke,
            "reward": {"familiarity": .75, "counter_curiosity": .25, "target_set_size": 2000,
                       "counter_update": "cumulative_episode_at_each_update"},
            "targets": target_metadata,
            "actual_interactions": episodes * config.horizon,
            "completed_episodes": len(logs), "updates": updates[0],
            "training_seconds": training_seconds,
            "training_fps": episodes * config.horizon / training_seconds if episodes else 0.0,
            "workers_used": sorted({item["worker"] for item in logs}),
            "parameters_changed": {name: _parameter_hash(getattr(model, name)) != initial[name]
                                   for name in names},
            "checkpoint_sha256": file_hash(checkpoint),
            "torch_version": str(torch.__version__),
            "nondeterminism": "asynchronous worker update ordering; seed is not bit reproducibility",
        }
        metadata.update(profile="lowmem10-v1", total_policy_interactions=(episode_offset + len(logs))*config.horizon,
                        parent_sha256=file_hash(Path(continuation)/"model.pt") if continuation else None,
                        nondeterminism="one sampler, serial parameter updates")
        if feedback:
            metadata.update(method='DORA+WADE', native_reward_diagnostics=metadata.pop('reward'), reward={'mode':'potential','feedback_sha256':file_hash(feedback)}, total_policy_interactions=(episode_offset+episodes)*config.horizon)
        if initialize_only:
            metadata['release_initialization'] = True
        if release_round:
            metadata.update(release_round=release_round,
                            wade_interactions=metadata['total_policy_interactions'])
        write_json(out / "run_metadata.json", metadata)
        write_json(out / "training.json", sorted(logs, key=lambda item: item["episode"]))
    return metadata
