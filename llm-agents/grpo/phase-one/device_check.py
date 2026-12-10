import json
import random
from pathlib import Path

import torch
import torch_npu
import yaml
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

from boundary import initial, need
from feedback import provenance
from formal_state import restore, save, write_json
from grpo import distribution
from kreda.envs.aewo import Execution
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.data import trace_from_env
from kreda.rl.environment import EvidenceEnv
from kreda.rl.io import file_hash
from kreda.rl.learning import FrozenEvidenceModel, fit_potential, fit_reward
from probe import GalaxyStore, load_base


def main(out):
    source = Path("/feedback")
    initial(provenance(source))
    torch.manual_seed(7401)
    torch.npu.manual_seed_all(7401)
    cfg = yaml.safe_load(Path("/pilot/configs/kreda/galaxy.yaml").read_text())
    net = load_base()
    targets = [n for n,_ in net.named_modules() if ".language_model." in n and n.endswith((".self_attn.q_proj",".self_attn.v_proj"))]
    model = get_peft_model(net,LoraConfig(r=4,lora_alpha=8,target_modules=targets,bias="none",lora_dropout=0.))
    actor = {n:p for n,p in model.named_parameters() if p.requires_grad}
    need(sum(p.numel() for p in actor.values())==557056, "wrong rehearsal policy")
    opt = torch.optim.AdamW(actor.values(),lr=1e-5,weight_decay=0.,foreach=False)
    tok = AutoTokenizer.from_pretrained("/model",local_files_only=True)
    ids = tok.encode("Choose one numeric action ID: 3, 4, 5.",add_special_tokens=False)
    token = tok.encode("3",add_special_tokens=False)[-1]
    def update(weight):
        model.train()
        opt.zero_grad(set_to_none=True)
        (-weight*distribution(net,ids,"npu:0")[token]).backward()
        torch.nn.utils.clip_grad_norm_(list(actor.values()),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
    first = next(p for n,p in actor.items() if "lora_B" in n)
    before = first.detach().cpu().clone()
    update(1.)
    need(not torch.equal(before,first.detach().cpu()), "rehearsal adapter did not update")
    ck = out/"device-rehearsal.pt"
    rng = random.Random(7401)
    empty = torch.nn.Module()
    sig = "kreda-isolated-9b-refresh-v1"
    state = dict(groups=16,updates=1)
    save(ck,sig,actor,empty,opt,rng,torch.npu,state)
    model.eval()
    store = GalaxyStore.from_csv(Path("/galaxy/galaxies.csv"),n_bins=cfg["n_bins"])
    engine = Execution(store,"aewo",policy_version=file_hash(ck))
    traces,pairs,labels = [],[],[]
    for split,seed in (("train",940001),("validation",940002)):
        sides = []
        blocked = None
        for b in (0,1):
            sess = engine.session()
            env = EvidenceEnv(GalaxyEDAEnv(sess,max_steps=3,max_candidates=cfg["max_candidates"],allow_stop=False),
                              context=cfg["context"])
            env.reset(seed=seed)
            gen = torch.Generator().manual_seed(seed+10*b)
            for step in range(3):
                legal = env.action_masks().nonzero()[0].tolist()
                opts = [(i,tok.encode(str(i),add_special_tokens=False)) for i in legal]
                opts = [(i,ts[0]) for i,ts in opts if len(ts)==1 and not (b and step==0 and i==blocked)]
                need(opts,"no rehearsal action")
                prompt = tok.encode(f"Galaxy decision {step+1}. Legal IDs: {[i for i,_ in opts]}. Answer:",add_special_tokens=False)
                with torch.no_grad():
                    lp = distribution(net,prompt,"npu:0").cpu()
                chosen = torch.multinomial(lp[[t for _,t in opts]].softmax(0),1,generator=gen).item()
                action = opts[chosen][0]
                if step==0 and not b:
                    blocked=action
                sess.decision_made()
                env.step(action)
            t = trace_from_env(env,dataset_id="galaxy-rehearsal-only",seed=seed,lineage_id=str(seed),
                               split=split,policy_source="rehearsal-"+file_hash(ck))
            sides.append(t)
            env.close()
        need(sides[0].trace_id!=sides[1].trace_id,"fixture duplicate branches")
        traces.extend(sides)
        pairs.append(dict(pair_id=split,a=sides[0].trace_id,b=sides[1].trace_id,split=split,prefix_length=0))
        labels.append(dict(pair_id=split,target=float(split=="train")))
    write_json(out/"fixture-collection.json",dict(source=file_hash(ck),purpose="wiring-only",pairs=pairs,
               trace_ids=[t.trace_id for t in traces],labels="synthetic",external_calls=0))
    optargs=dict(epochs=1,seed=7401,threads=2,evaluate_test=False)
    r,p = out/"reward",out/"potential"
    fit_reward(traces,pairs,labels,r,**optargs)
    fit_potential(traces,r,p,**optargs)
    R = FrozenEvidenceModel.load(r)
    phi = FrozenEvidenceModel.load(p,reward_path=r)
    ctrl = torch.load(ck,map_location="cpu",weights_only=True)
    with torch.no_grad():
        first.zero_()
    opt.state.clear()
    need(restore(ck,sig,actor,empty,opt,rng,torch.npu)==state,"wrong rehearsal progress")
    for i,(n,v) in enumerate(actor.items()):
        need(torch.equal(v.detach().cpu(),ctrl["actor"][n]),"adapter restore mismatch")
        param_id=ctrl["optimizer"]["param_groups"][0]["params"][i]
        for k,tensor in ctrl["optimizer"]["state"][param_id].items():
            need(torch.equal(tensor,opt.state[v][k].cpu()),"Adam restore mismatch")
    t = traces[0]
    w = R.score(t.steps,t.root,t.context)-phi.score(t.steps[:-1],t.root,t.context)
    need(0 < abs(w) < float("inf"),"invalid rehearsal refresh reward")
    update(w)
    need(int(opt.state[first]["step"].item())==2 and not torch.equal(first.detach().cpu(),ctrl["actor"][next(n for n,v in actor.items() if v is first)]),
         "failed post-refresh rehearsal update")
    report=dict(status="passed",purpose="nonformal-boundary-only",code=file_hash(__file__),groups=16,
                resumed_updates=2,source_checkpoint=file_hash(ck),reward=R.artifact_hash,potential=phi.artifact_hash)
    write_json(out/"device-ok.json",report)
    print("NPU_9B_REFRESH_RESUME_OK external_calls=0",flush=True)


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
