import math
import numpy as np
import torch


def advantages(rewards):
    r = np.array(rewards, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != 4 or not r.shape[1] or not np.isfinite(r).all():
        raise ValueError("expected four finite process-reward sequences")
    remaining = np.cumsum(r[:, ::-1], axis=1)[:, ::-1]
    return ((remaining - remaining.mean(axis=0)) / (remaining.std(axis=0) + 1e-8)).tolist()


def token_loss(lp, old, advantage, length):
    ratio = (lp-old).exp()
    return -torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage)/(4*length)


def distribution(net, ids, device):
    x = torch.tensor([ids], device=device)
    h = net.model(input_ids=x,use_cache=False,return_dict=True).last_hidden_state[0,-1:]
    return (net.lm_head(h)[0].float()/.7).log_softmax(-1)


def backward(net, item, advantage, device, check=False):
    p,a,old = item
    if not a or len(old) != len(a):
        raise ValueError("unpaired sampled tokens")
    with torch.enable_grad():
        for j,t in enumerate(a):
            lp = distribution(net,p+a[:j],device)[t]
            if check:
                error = abs(math.expm1(lp.item()-old[j]))
                if not math.isfinite(error) or error > .1:
                    raise RuntimeError(f"pre-update token ratio mismatch: {error}")
            elif advantage:
                loss = token_loss(lp,old[j],advantage,len(a))
                if not torch.isfinite(loss).item():
                    raise RuntimeError("nonfinite GRPO loss")
                loss.backward()
                del loss
            del lp
