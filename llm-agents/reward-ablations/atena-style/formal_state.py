import json
import os
import random

import numpy as np
import torch


def atomic(path, write):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def write_json(path, data):
    atomic(path, lambda f: f.write(json.dumps(data, indent=2, allow_nan=False).encode()))


def save(path, signature, actor, critic, opt, shuffle, npu, progress):
    np_state = np.random.get_state()
    optimizer = opt.state_dict()
    optimizer["state"] = {k:{n:v.detach().cpu() if isinstance(v, torch.Tensor) else v for n,v in st.items()}
                          for k,st in optimizer["state"].items()}
    obj = dict(signature=signature, actor={n:p.detach().cpu() for n,p in actor.items()},
               critic={n:p.detach().cpu() for n,p in critic.state_dict().items()},
               optimizer=optimizer, shuffle=shuffle.getstate(), python=random.getstate(),
               cpu=torch.get_rng_state(), device=npu.get_rng_state().cpu() if npu else None,
               numpy=(np_state[0], np_state[1].tolist(), *np_state[2:]), progress=progress)
    atomic(path, lambda f: torch.save(obj, f))


def restore(path, signature, actor, critic, opt, shuffle, npu):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["signature"] != signature or list(actor) != list(obj["actor"]):
        raise ValueError("checkpoint protocol or trainable parameters differ")
    with torch.no_grad():
        for n,p in actor.items():
            v = obj["actor"][n]
            if p.dtype != v.dtype or p.shape != v.shape:
                raise ValueError(f"checkpoint mismatch: {n}")
            p.copy_(v)
    critic.load_state_dict(obj["critic"])
    opt.load_state_dict(obj["optimizer"])
    shuffle.setstate(obj["shuffle"])
    random.setstate(obj["python"])
    np.random.set_state(tuple(obj["numpy"]))
    torch.set_rng_state(obj["cpu"])
    if npu:
        npu.set_rng_state(obj["device"])
    return obj["progress"]


def gate(actor_delta, critic_delta, session, updates, decisions):
    import math
    if (not all(math.isfinite(v) and v > 0 for v in (actor_delta, critic_delta))
            or updates != 5*session or decisions != 20*session):
        raise RuntimeError("formal training gate failed: parameter changes or counts")
