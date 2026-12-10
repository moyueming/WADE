import argparse
import json
import random
import tempfile
from pathlib import Path

import torch

from boundary import need, phase_one_groups
from formal_state import restore, save, write_json
from kreda.rl.io import file_hash


def run(root,device):
    npu = None
    if device == "npu:0":
        import torch_npu
        npu = torch.npu
        need(npu.device_count()==1, "require one device")
    torch.manual_seed(141)
    if npu:
        npu.manual_seed_all(141)
    rng = random.Random(141)
    states = torch.tensor([[1.,0.],[0.,1.],[1.,1.],[-1.,1.]],device=device)
    empty = torch.nn.Module()
    def policy():
        actor = dict(lo=torch.nn.Parameter(torch.tensor([[.3],[-.2]],device=device)),
                     hi=torch.nn.Parameter(torch.zeros((1,2),device=device)))
        return actor, torch.optim.AdamW(actor.values(),lr=.02,foreach=False)
    def logits(actor):
        return states @ (torch.eye(2,device=device)+actor["lo"]@actor["hi"])
    def update(a,opt,weights):
        opt.zero_grad()
        (logits(a)*weights.to(device)).mean().backward()
        opt.step()
    a,opt = policy()
    update(a,opt,torch.tensor([[1.,-1.]]))
    need(torch.count_nonzero(a["hi"]).item()>0, "fixture adapter unchanged")
    sig = "isolated-only-v1"
    ck = root/"fixture.pt"
    save(ck,sig,a,empty,opt,rng,npu,dict(groups=16,updates=1))
    ckhash = file_hash(ck)
    generator = torch.Generator().manual_seed(908177)
    probs = logits(a).detach().cpu().softmax(-1)
    actions = torch.multinomial(probs,16,True,generator=generator)
    x = torch.cat([states.cpu().repeat_interleave(16,0),actions.reshape(-1,1).float()],1)
    terminal = x[:,0]*x[:,2]+x[:,1]*(1.-x[:,2])
    reward = torch.linalg.lstsq(x,terminal).solution
    potential = torch.linalg.lstsq(x[:,:2],x@reward).solution
    torch.save(dict(source=ckhash,actions=actions,reward=reward,potential=potential),root/"fixture-refresh.pt")
    refresh = torch.load(root/"fixture-refresh.pt",map_location="cpu",weights_only=True)
    need(refresh["source"]==file_hash(ck) and torch.isfinite(refresh["potential"]).all().item(), "wrong fixture feedback")
    def weights():
        marginal = x@refresh["reward"] - x[:,:2]@refresh["potential"]
        v = marginal.view(4,16).mean(1)
        return torch.stack((v,-v),1)
    need(list(phase_one_groups(15)) == [16] and not list(phase_one_groups(16)), "group fence failed")
    b,other = policy()
    loaded = restore(ck,sig,b,empty,other,rng,npu)
    need(loaded == dict(groups=16,updates=1), "lost progress")
    for k in a:
        need(torch.equal(a[k],b[k]) and torch.equal(opt.state[a[k]]["exp_avg"],other.state[b[k]]["exp_avg"]),
             "fixture restore differs")
    update(a,opt,weights())
    update(b,other,weights())
    need(all(torch.equal(a[k],b[k]) and int(other.state[b[k]]["step"].item())==2 for k in a),
         "next update differs after restore")
    return dict(schema="isolated-refresh-fixture-v1",status="passed",device=device,restored_update=2,
                code=file_hash(__file__),checkpoint=ckhash,refresh=file_hash(root/"fixture-refresh.pt"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("device",choices=["cpu","npu:0"])
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as d:
        result = run(Path(d),args.device)
    write_json(args.out/"passed.json",result)
    print("BOUNDARY_REHEARSAL_OK",json.dumps(result),flush=True)
