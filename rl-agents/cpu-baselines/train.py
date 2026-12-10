import argparse
import hashlib
import json
import os
import random
import shutil
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym
from torch import nn
from torch.nn import functional as F

from kreda.rl.release_protocol import COMPUTE_THREADS, HALFWAY, POLICY_STEPS, PPO_SLOTS, TRAINING_SEEDS, training_window


ARMS = {
    "ppo": (HALFWAY, POLICY_STEPS), "a2c-init": (0, HALFWAY), "a2c": (HALFWAY, POLICY_STEPS),
    "a2c-wade": (HALFWAY, POLICY_STEPS), "dqn": (0, POLICY_STEPS), "reinforce": (0, POLICY_STEPS),
}


def sha(path):
    with Path(path).open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def validity_source(reward):
    if reward.get("mode") == "validity":
        return reward.get("lambda_validity",1) == 1
    return (reward.get("mode") == "task" and reward.get("lambda_task") == 1
            and reward.get("lambda_preference") == 0 and reward.get("requires_scorer") is False)


def save_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def mlp(n, m):
    return nn.Sequential(nn.Linear(n, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, m))


class Agent(nn.Module):
    def __init__(self, n, m, alg):
        super().__init__()
        self.head = mlp(n, m)
        self.value = mlp(n, 1) if alg == "a2c" else None
        self.alg = alg

    def set_random_seed(self, seed):
        torch.manual_seed(seed)

    @torch.no_grad()
    def predict(self, observation, action_masks, deterministic=False):
        scores = self.head(torch.as_tensor(observation, dtype=torch.float32))
        mask = torch.as_tensor(action_masks, dtype=torch.bool)
        if not mask.any(-1).all():
            raise ValueError("no legal decision")
        scores = scores.masked_fill(~mask, -torch.inf)
        out = scores.argmax(-1) if deterministic or self.alg == "dqn" else torch.distributions.Categorical(logits=scores).sample()
        return out.cpu().numpy(), None


class Native(gym.Wrapper):
    def action_masks(self):
        return self.env.action_masks()

    def step(self, action):
        o,r,t,tr,info = self.env.step(action)
        if tr and self.env.step_index >= self.env.max_steps:
            return o,r,True,False,{**info,"terminated":True,"truncated":False}
        return o,r,t,tr,info


def load_policy(path):
    path = Path(path)
    if path.suffix == ".zip":
        from sb3_contrib import MaskablePPO
        return MaskablePPO.load(path, device="cpu")
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = Agent(state["n"], state["m"], state["algorithm"])
    model.load_state_dict(state["weights"], strict=True)
    return model.eval()


def returns(rewards, dones, tail):
    out = []
    for reward, done in zip(rewards[::-1], dones[::-1]):
        tail = float(reward) + (0. if done else tail)
        out.append(tail)
    return out[::-1]


def q_target(r, done, scores, mask):
    if not mask.any(-1).logical_or(done).all():
        raise ValueError("empty mask on a live DQN state")
    return r + torch.where(done, 0., scores.masked_fill(~mask, -torch.inf).amax(-1))


def optimize(loss, optimizer, model):
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    optimizer.step()


def logpoint(directory, row):
    with (directory / "metrics.jsonl").open("a", encoding="utf-8") as h:
        h.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(row, allow_nan=False), flush=True)


def custom_loop(arm, env, out, seed, start, end, interval, source, dataset_id,
                dqn_warmup=2048, batch=64, horizon=20, release_round=None, initialize_only=False):
    if initialize_only and (arm != "a2c-init" or start != 0 or end != 0):
        raise ValueError("invalid zero-step A2C initialization")
    if (end <= start and not initialize_only) or (end-start) % interval or interval % horizon:
        raise ValueError("invalid exact interaction or episode boundary")
    out = Path(out)
    ck = out / "checkpoints"
    ck.mkdir(parents=True, exist_ok=False)
    stage_seed = seed + (start if release_round == 'refresh' else 0)
    rng = np.random.default_rng(stage_seed)
    torch.manual_seed(stage_seed)
    random.seed(stage_seed)
    n, m = int(np.prod(env.observation_space.shape)), int(env.action_space.n)
    alg = "a2c" if arm.startswith("a2c") else arm
    model = Agent(n, m, alg)
    source_hash = sha(source) if source else None
    if arm in ("a2c", "a2c-wade"):
        if not source:
            raise ValueError("paired A2C branch requires initialization")
        data = torch.load(source, weights_only=True, map_location="cpu")
        expected_arm = 'a2c-wade' if release_round == 'refresh' else 'a2c-init'
        if (data['arm'], data['seed'], data['dataset_id'], data['total_interactions']) != (expected_arm, seed, dataset_id, start):
            raise ValueError("incompatible paired A2C start")
        if start == 0 and not data.get('release_initialization'):
            raise ValueError('A2C release requires an untrained starting checkpoint')
        model.load_state_dict(data["weights"], strict=True)
    elif source or start:
        raise ValueError("unexpected initial state")
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    if release_round == 'refresh':
        if data.get('release_round') != 'initial':
            raise ValueError('A2C refresh requires the same seed initial WADE checkpoint')
        opt.load_state_dict(data['optimizer'])
    target = None
    replay = deque(maxlen=32768)
    if alg == "dqn":
        target = Agent(n, m, alg).eval()
        target.load_state_dict(model.state_dict())
    trace = []
    updates, episodes = 0, 0
    db_s = 0.
    t0 = time.perf_counter()
    progress_at = t0
    def save_checkpoint(step):
        path = ck / f"stage_{step}.pt"
        torch.save(dict(arm=arm, algorithm=alg, weights=model.state_dict(), seed=seed,
                        total_interactions=step, dataset_id=dataset_id, n=n, m=m,
                        release_round=release_round, release_initialization=initialize_only,
                        optimizer=opt.state_dict()), path)
        row = dict(arm=arm, seed=seed, total_interactions=step, stage_interactions=step-start,
                   episodes=episodes, gradient_updates=updates, wall_seconds=time.perf_counter()-t0,
                   env_step_seconds_including_feedback=db_s, source_sha256=source_hash, checkpoint=path.name,
                   checkpoint_sha256=sha(path), dataset_id=dataset_id)
        logpoint(out, row)
        return path, row

    if initialize_only:
        path, row = save_checkpoint(0)
        shutil.copy2(path, ck / 'final.pt')
        return row
    obs, _ = env.reset(seed=stage_seed)
    for step in range(start+1, end+1):
        mask = np.asarray(env.action_masks(), dtype=bool)
        if alg == "dqn" and rng.random() < max(.05, 1. - .95*(step-1)/30720):
            action = int(rng.choice(np.flatnonzero(mask)))
        else:
            action = int(model.predict(obs, mask)[0])
        tic = time.perf_counter()
        nxt, reward, terminated, truncated, _ = env.step(action)
        db_s += time.perf_counter()-tic
        done = bool(terminated or truncated)
        if not np.isfinite(reward):
            raise ValueError("nonfinite reward")
        if alg == "dqn":
            nextmask = np.zeros(m, bool) if done else np.asarray(env.action_masks(), dtype=bool)
            replay.append((obs, action, reward, done, nxt, nextmask))
            if step >= max(dqn_warmup,batch) and step % 4 == 0:
                cols = list(zip(*[replay[int(i)] for i in rng.choice(len(replay), batch, replace=False)]))
                x,a,r,d,y,k = (torch.as_tensor(np.asarray(col), dtype=dt) for col,dt in zip(
                    cols,(torch.float32,torch.long,torch.float32,torch.bool,torch.float32,torch.bool)))
                with torch.no_grad():
                    target_values = q_target(r,d,target.head(y),k)
                optimize(F.smooth_l1_loss(model.head(x).gather(1,a[:,None])[:,0],target_values),opt,model)
                updates += 1
            if step % 1000 == 0:
                target.load_state_dict(model.state_dict())
        else:
            trace.append((obs,mask,action,reward,done))
            if (alg == "reinforce" and done) or (alg == "a2c" and (len(trace) >= 5 or done)):
                states,masks,actions,rewards,dones = zip(*trace)
                x = torch.as_tensor(np.asarray(states), dtype=torch.float32)
                a = torch.tensor(actions)
                dist = torch.distributions.Categorical(logits=model.head(x).masked_fill(~torch.as_tensor(np.asarray(masks)), -torch.inf))
                tail = 0.
                if not done and model.value is not None:
                    with torch.no_grad():
                        tail = float(model.value(torch.as_tensor(nxt, dtype=torch.float32)).item())
                ret = torch.tensor(returns(list(rewards), list(dones), tail))
                if model.value is None:
                    loss = -(dist.log_prob(a)*ret).mean()
                else:
                    v = model.value(x)[:,0]
                    loss = -(dist.log_prob(a)*(ret-v.detach())).mean()+.5*F.mse_loss(v,ret)-.01*dist.entropy().mean()
                optimize(loss,opt,model)
                updates += 1
                trace.clear()
                execution=getattr(getattr(env.unwrapped,"store",None),"engine",None)
                if execution is not None:
                    execution.reset_policy(f"{seed}:{updates}")
        if done:
            episodes += 1
            obs,_ = env.reset()
        else:
            obs = nxt
        if time.perf_counter()-progress_at >= 60:
            progress_at = time.perf_counter()
            print(f"RUNNING | {arm}-{seed} | total={step}/{end} | gradient_updates={updates}",flush=True)
        if (step-start) % interval == 0:
            if trace:
                raise ValueError("model checkpoint is not an update boundary")
            path, row = save_checkpoint(step)
    shutil.copy2(path,ck / "final.pt")
    return row


def ppo_loop(factory, out, source, seed, dataset_id, start=HALFWAY, end=POLICY_STEPS,
             workers=PPO_SLOTS, rollout_steps=256, batch_size=512, interval=25600, initialize_only=False):
    from kreda.agents.bootstrap import build_maskable_ppo
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
    batch_steps = workers * rollout_steps
    if (end-start) % batch_steps or (end-start) % interval or interval % workers:
        raise ValueError("PPO exact budget not divisible by rollout or checkpoint interval")
    ck = out / "checkpoints"
    ck.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    source_hash = sha(source) if source else None
    vec = DummyVecEnv([factory] * workers)
    try:
        model = build_maskable_ppo(vec, seed=seed,n_steps=rollout_steps,batch_size=batch_size,num_workers=workers,torch_num_threads=COMPUTE_THREADS)
        if initialize_only:
            if start != 0 or end != 0 or source:
                raise ValueError('invalid zero-step PPO initialization')
            path = ck / 'final.zip'
            model.save(path)
            return dict(arm='ppo', seed=seed, total_interactions=0, stage_interactions=0,
                        gradient_updates=0, wall_seconds=time.perf_counter()-t0, source_sha256=None,
                        checkpoint=path.name, checkpoint_sha256=sha(path), dataset_id=dataset_id)
        src = MaskablePPO.load(source,device="cpu")
        if model.action_space != src.action_space or model.observation_space != src.observation_space or int(src.num_timesteps) != start:
            raise ValueError("PPO source spaces or training budget mismatch")
        model.policy.load_state_dict(src.policy.state_dict(),strict=True)
        del src
        class Recorder(BaseCallback):
            def _on_step(self):
                if time.perf_counter()-getattr(self,"progress_at",t0) >= 60:
                    self.progress_at = time.perf_counter()
                    print(f"RUNNING | ppo-{seed} | total={start+self.num_timesteps}/{end}",flush=True)
                if self.num_timesteps % interval == 0 and self.num_timesteps % batch_steps != 0:
                    self.record(self.num_timesteps//batch_steps*batch_steps)
                return True
            def _on_rollout_start(self):
                if self.num_timesteps and self.num_timesteps % interval == 0:
                    self.record(self.num_timesteps)
            def record(self, trained):
                steps = self.num_timesteps
                path = ck / f"stage_{start+steps}.zip"
                self.model.save(path)
                self.row = dict(arm="ppo",seed=seed,total_interactions=start+steps,
                    stage_interactions=steps,optimized_stage_interactions=trained,
                    gradient_updates=self.model._n_updates*(batch_steps//batch_size),
                    wall_seconds=time.perf_counter()-t0,source_sha256=source_hash,checkpoint=path.name,
                    checkpoint_sha256=sha(path),dataset_id=dataset_id)
                logpoint(out,self.row)
        cb = Recorder()
        model.learn(total_timesteps=end-start, callback=cb)
        cb.record(end-start)
        shutil.copy2(ck / cb.row["checkpoint"],ck / "final.zip")
        return cb.row
    finally:
        vec.close()


def main():
    ap = argparse.ArgumentParser()
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--root",type=Path)
    inputs.add_argument("--config",type=Path)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--seed",type=int,choices=TRAINING_SEEDS,required=True)
    ap.add_argument("--arm",choices=ARMS,required=True)
    for k in ("source","reward","potential"):
        ap.add_argument("--"+k,type=Path)
    ap.add_argument('--release-round', choices=('initial', 'refresh'))
    ap.add_argument('--feedback-binding')
    ap.add_argument('--paired-budget', action='store_true')
    ap.add_argument('--initialize-only', action='store_true')
    args = ap.parse_args()
    began = time.perf_counter()
    from kreda.rl.config import load_store
    from kreda.envs.galaxy_env import GalaxyEDAEnv
    from kreda.rl.environment import EvidenceEnv
    from kreda.rl.learning import FrozenEvidenceModel
    from kreda.rl.policy import assert_compatible, validate_checkpoint
    torch.set_num_threads(1)
    base = args.root.resolve() / "base" if args.root else None
    cfg,store,did,identity = load_store(args.config or base / "configs/kreda/galaxy.yaml")
    if base:
        protocol = json.loads((base / "protocol.json").read_text(encoding="utf-8"))
        if did != protocol["dataset_id"] or identity != protocol["dataset_identity"] or cfg.context != protocol["context"]:
            raise ValueError("frozen dataset/context mismatch")
    start,end = ARMS[args.arm]
    if args.release_round:
        if args.arm != 'a2c-wade' or not args.feedback_binding:
            ap.error('a WADE release round requires A2C and a feedback binding')
        start, end = training_window(args.release_round)
    if args.paired_budget:
        if args.arm not in ('ppo', 'a2c'):
            ap.error('matched budget requires an original reward control')
        start, end = 0, POLICY_STEPS
    if args.initialize_only:
        if args.arm not in ('ppo', 'a2c-init') or args.source or args.release_round or args.paired_budget:
            ap.error('initialize-only requires PPO or A2C without a source')
        start = end = 0
    kwargs = dict(context=cfg.context)
    if args.arm == "a2c-wade":
        if not args.reward or not args.potential:
            raise ValueError("both WADE models required")
        r = FrozenEvidenceModel.load(args.reward)
        phi = FrozenEvidenceModel.load(args.potential,reward_path=args.reward)
        assert_compatible(r,cfg,did)
        assert_compatible(phi,cfg,did)
        if r.kind != "reward" or phi.kind != "potential":
            raise ValueError("incompatible WADE model kinds")
        kwargs.update(reward_model=r,potential=phi,mode="potential")
    elif args.reward or args.potential:
        raise ValueError("unexpected feedback")
    def factory():
        torch.set_num_threads(1)
        env = GalaxyEDAEnv(store,max_steps=cfg.horizon,max_candidates=cfg.max_candidates,allow_stop=False)
        return EvidenceEnv(env,**kwargs) if args.arm == "a2c-wade" else Native(env)
    if args.arm == "ppo":
        source = args.source or (args.root / f"bootstrap/seed{args.seed}/checkpoints/final.zip" if args.root else None)
        if not args.initialize_only:
            if source is None:
                raise ValueError('PPO continuation requires the same seed starting checkpoint')
            meta = validate_checkpoint(source, store, did, cfg)
            if meta.get('seed') != args.seed or not validity_source(meta['reward']):
                raise ValueError('wrong PPO seed/reward')
            if args.paired_budget and not meta.get('release_initialization'):
                raise ValueError('paired PPO requires an untrained starting checkpoint')
        row = ppo_loop(factory, args.output, source, args.seed, did, start=start, end=end,
                       initialize_only=args.initialize_only)
        if args.initialize_only:
            save_json(args.output / 'run_metadata.json', {
                **row, 'reward': {'mode': 'validity'}, 'release_initialization': True,
            })
    else:
        env = factory()
        try:
            row = custom_loop(args.arm,env,args.output,args.seed,start,end,25600,args.source,did,horizon=cfg.horizon, release_round=args.release_round,
                              initialize_only=args.initialize_only)
        finally:
            env.close()
    row.update(state="COMPLETE",stage_wall_seconds_including_setup=time.perf_counter()-began,
               reward_sha256=sha(args.reward/"files.json") if args.reward else None,
               potential_sha256=sha(args.potential/"files.json") if args.potential else None)
    if args.release_round:
        row.update(release_round=args.release_round, stage_start_interactions=start,
                   feedback_binding=args.feedback_binding, wade_interactions=end)
    if args.initialize_only:
        row['release_initialization'] = True
    save_json(args.output / "receipt.json",row)


if __name__ == "__main__":
    main()
