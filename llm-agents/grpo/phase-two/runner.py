import json
import os
import random
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from formal_state import restore, save, write_json
from grpo import advantages, backward, distribution

OUT = Path("/out")
REWARDS = {"valid":1., "invalid_output":-1., "invalid":-1., "execution_failed":-1., "empty":-.5, "noop":-.1}


def main():
    import torch_npu
    import yaml
    from peft import get_peft_model, get_peft_model_state_dict, LoraConfig
    from transformers import AutoTokenizer
    from safetensors.torch import load_file
    from kreda.rl.io import digest, file_hash
    from probe import equal_state, load_base, GalaxyStore, rollout
    from feedback import provenance, FullFeedback

    arm = os.environ["GRPO_ARM"]
    assert arm in ("execution","full","curiosity","atena-style") and torch.npu.device_count() == 1
    start = monotonic()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)
    rng = random.Random(42)
    cfg = yaml.safe_load(Path("/pilot/configs/kreda/galaxy.yaml").read_text())
    assert cfg["horizon"] == 20
    csv = Path("/galaxy/galaxies.csv")
    froot = Path("/feedback")
    protocol = dict(version="kreda-grpo-v1",arm=arm,seed=42,group_size=4,groups=32,horizon=20,
                    first_sampling_seed=54001,temperature=.7,token_limit=64,context_limit=4096,
                    learning_rate=1e-5,clip=.2,beta=0.,gamma=1.,accumulation=4,epochs=1,
                    lora_rank=4,lora_alpha=8,advantage="same-root depth-matched standardized return-to-go",
                    feedback=provenance(froot) if arm=="full" else REWARDS, config=cfg,
                    image=os.environ["GRPO_IMAGE"],csv=file_hash(csv), files={str(p):file_hash(p) for p in
                    [*sorted(Path("/job").glob("*.py")),Path("/model/config.json"),Path("/model/tokenizer.json"),
                     *sorted(Path("/pilot/src").rglob("*.py")),Path("/pilot/tools/kreda_llm_pilot/run.py")]})
    mode=os.environ.get("WADE_EXECUTION")
    if arm == "curiosity":
        from curiosity import RULE, score_group
        if mode != "aewo":
            raise ValueError("curiosity must match the full arm's AEWO runtime")
        protocol.update(version="kreda-curiosity-16plus16-v1", feedback=RULE, phases=[16,16])
    if arm == "atena-style":
        from statistical import RULE, root_evidence, score
        if mode != "aewo":
            raise ValueError("ATENA-style requires the curiosity arm's AEWO runtime")
        protocol.update(version="kreda-atena-style-16plus16-v1",feedback=RULE,phases=[16,16])
    two_phase = os.environ.get("KREDA_PHASE_ONE") == "1"
    if two_phase:
        from boundary import initial, need, phase_one_groups, require_rehearsal, seal
        need(arm == "full" and mode == "aewo", "wrong two-phase configuration")
        initial(protocol["feedback"])
        require_rehearsal(OUT/"rehearsal"/"passed.json")
        protocol.update(version="kreda-grpo-16plus16-v1", refresh_after=16)
    if mode:
        protocol["physical_execution"]=mode
    phase_two = os.environ.get("KREDA_PHASE_TWO") == "1"
    if phase_two:
        from transition import first_restore, need, transition_protocol
        need(not two_phase, "conflicting phase flags")
        protocol = transition_protocol(protocol)
    sig = digest(protocol)
    if (OUT/"setup.json").exists() and json.loads((OUT/"setup.json").read_text()) != protocol:
        raise ValueError("different protocol; refusing to mix runs")
    write_json(OUT/"setup.json",protocol)
    feedback = FullFeedback(froot) if arm=="full" else None
    store = GalaxyStore.from_csv(csv,n_bins=cfg["n_bins"])
    if arm == "atena-style":
        reward_root = root_evidence(store)
    execution=None
    if mode:
        from kreda.envs.aewo import Execution
        execution=Execution(store,mode)
    tok = AutoTokenizer.from_pretrained("/model",local_files_only=True)
    print("Loading original Qwen3.5-9B:",arm,flush=True)
    net = load_base()
    targets = [n for n,_ in net.named_modules() if ".language_model." in n and n.endswith((".self_attn.q_proj",".self_attn.v_proj"))]
    model = get_peft_model(net,LoraConfig(r=4,lora_alpha=8,target_modules=targets,bias="none",lora_dropout=0.))
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    actor = {n:p for n,p in model.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in actor.values()) == 557056
    opt = torch.optim.AdamW(actor.values(),lr=1e-5,weight_decay=0.,foreach=False)
    empty = torch.nn.Module()
    ck = OUT/"resume.pt"
    state = dict(groups=0,updates=0,attempts=[],elapsed=0.,milestone_seconds={"0":0.},tied_depths=0)
    if arm == "curiosity":
        state["curiosity_counts"] = {}
    if ck.exists():
        state = restore(ck,sig,actor,empty,opt,rng,torch.npu)
        print("RESTORED",state["groups"],flush=True)
    elif (OUT/"progress.json").exists():
        raise ValueError("missing GRPO checkpoint")
    elif phase_two:
        state = first_restore(OUT,actor,empty,opt,rng,torch.npu,protocol)
        save(ck,sig,actor,empty,opt,rng,torch.npu,state)
        write_json(OUT/"progress.json",state)
        print("PHASE2_RESTORED groups=16 updates=320",flush=True)
    if phase_two:
        need(16 <= state["groups"] <= 32 and state["decisions"] == 80*state["groups"],
             "invalid phase-two progress")
    elapsed = state["elapsed"]
    eos = net.generation_config.eos_token_id
    ends = set(eos if isinstance(eos,list) else [eos]) | {tok.eos_token_id}
    for group in (phase_one_groups(state["groups"]) if two_phase else range(state["groups"]+1,33)):
        if execution is not None:
            execution.reset_policy(str(state["updates"]))
        attempt = OUT/"attempts"/f"{group:03}-{uuid4().hex[:12]}"
        attempt.mkdir(parents=True)
        items, rewards, root_prompt = [],[],None
        curiosity_rows = []
        reward_details = []
        model.eval()
        for branch in range(4):
            seed = 54001+4*(group-1)+branch
            gen = torch.Generator(device="cpu").manual_seed(seed)
            branch_items = []
            @torch.no_grad()
            def decide(messages):
                text = tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                ids = tok.encode(text,add_special_tokens=False)
                if not 0 < len(ids) < 4096:
                    raise ValueError("prompt outside registered budget")
                generated, old = [],[]
                for _ in range(min(64,4096-len(ids))):
                    lp = distribution(net,ids+generated,"npu:0")
                    t = torch.multinomial(lp.exp().cpu(),1,generator=gen).item()
                    generated.append(t)
                    old.append(lp[t].item())
                    if t in ends:
                        break
                branch_items.append((ids,generated,old))
                return ids,generated,generated,tok.decode(generated,skip_special_tokens=True)
            trace = attempt/f"branch-{branch}.jsonl"
            print(f"GROUP {group}/32 branch={branch+1}/4 sampling_seed={seed}",flush=True)
            rollout(store,cfg,decide,trace,seed=54001+4*(group-1),purpose=f"grpo-{arm}-training",feedback=feedback,execution=execution)
            rows = [r for line in trace.read_bytes().splitlines() if (r:=json.loads(line))["kind"]=="step"]
            assert len(rows)==len(branch_items)==20
            if root_prompt is None:
                root_prompt = branch_items[0][0]
            assert root_prompt == branch_items[0][0]
            if arm == "curiosity":
                curiosity_rows.append([{k:r[k] for k in ("kind","step","outcome","evidence","action") if k in r} for r in rows])
            elif arm == "atena-style":
                branch_rewards, details = score(reward_root,rows)
                rewards.append(branch_rewards)
                reward_details.append(details)
            else:
                rewards.append([r["process_reward"] if feedback is not None else REWARDS[r["outcome"]] for r in rows])
            items.extend(branch_items)
        if arm == "curiosity":
            rewards,state["curiosity_counts"] = score_group(state["curiosity_counts"],curiosity_rows)
        adv = np.array(advantages(rewards))
        ties = int((adv==0).all(axis=0).sum())
        vals = adv.ravel().tolist()
        if arm == "atena-style":
            write_json(attempt/"reward-components.json",reward_details)
        write_json(attempt/"experience.json",dict(group=group,rewards=rewards,advantages=adv.tolist(),
                   tied_depths=ties,old_token_logp=[i[2] for i in items]))
        model.train()
        for i in items:
            backward(net,i,0.,"npu:0",check=True)
        print(f"RATIO_OK group={group} tied_depths={ties}/20",flush=True)
        order = list(range(80))
        rng.shuffle(order)
        for j in range(0,80,4):
            batch = order[j:j+4]
            if not any(vals[i] for i in batch):
                continue
            opt.zero_grad(set_to_none=True)
            for i in batch:
                if vals[i]:
                    backward(net,items[i],vals[i],"npu:0")
            torch.nn.utils.clip_grad_norm_(list(actor.values()),1.,foreach=False,error_if_nonfinite=True)
            opt.step()
            state["updates"] += 1
        opt.zero_grad(set_to_none=True)
        state.update(groups=group,decisions=80*group,update_slots=20*group,elapsed=elapsed+monotonic()-start,
                     tied_depths=state["tied_depths"]+ties)
        state["attempts"].append(str(attempt.relative_to(OUT)))
        if execution is not None:
            state["execution_since_process_start"]=execution.report()
        if group % 8 == 0:
            state["milestone_seconds"][str(group*100//32)] = state["elapsed"]
            if group<32:
                model.save_pretrained(OUT/f"dev-adapter-{group:03}",save_embedding_layers=False)
        save(ck,sig,actor,empty,opt,rng,torch.npu,state)
        write_json(OUT/"progress.json",state)
        print(f"COMMITTED {group}/32 decisions={80*group}/2560 optimizer_steps={state['updates']}",flush=True)
        if group == 16 and arm == "curiosity":
            print("CURIOSITY_MIDPOINT_OK groups=16 decisions=1280 refresh=0 external_calls=0",flush=True)
        if group == 16 and arm == "atena-style":
            print("ATENA_STYLE_MIDPOINT_OK groups=16 decisions=1280 refresh=0 external_calls=0",flush=True)
    if two_phase:
        equal_state({k:v.detach().cpu() for k,v in get_peft_model_state_dict(model,save_embedding_layers=False).items()},
                    load_file(str(OUT/"dev-adapter-016"/"adapter_model.safetensors")))
        seal(OUT,sig,state["groups"],state["updates"])
        print("PHASE1_OK groups=16 decisions=1280 awaiting_refresh=1",flush=True)
        return
    model.save_pretrained(OUT/"adapter",save_embedding_layers=False)
    equal_state({k:v.detach().cpu() for k,v in get_peft_model_state_dict(model,save_embedding_layers=False).items()},
                load_file(str(OUT/"adapter/adapter_model.safetensors")))
    write_json(OUT/"result.json",dict(**state,status="completed",arm=arm,sessions=128,wall_seconds=elapsed+monotonic()-start))
    print("GRPO_FORMAL_OK",arm,flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        write_json(OUT/"failure.json",dict(error=type(exc).__name__,detail=str(exc)))
        raise
