import json
import math
import sys
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch
import yaml

from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.envs.galaxy_store import GalaxyStore
from kreda.rl.evidence import EvidenceExtractor
from tools.kreda_llm_pilot.run import compact


OUT = Path("/out")
LIMIT = 4096
SEED = 41001


def select(records):
    return max((r for r in records if r["step"] > 1 and r["outcome"] == "valid"
                and r["action_ids"] and len(r["prompt_ids"]) + len(r["action_ids"]) <= LIMIT),
               key=lambda r: len(r["prompt_ids"]), default=None)


def labels(prompt, action):
    return [-100] * len(prompt) + action


def read_replay(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 22 or rows[0].get("kind") != "start" or rows[0].get("use") != "capacity-only" or rows[0].get("seed") != SEED:
        raise ValueError("wrong source: expected completed 20-decision capacity trace, seed 41001")
    steps = rows[1:-1]
    if any(r.get("kind") != "step" or r.get("step") != i for i, r in enumerate(steps, 1)):
        raise ValueError("invalid decision sequence")
    best = select(steps)
    if (rows[-1] != {"kind": "end", "selected_step": 8} or best is None or
        (best["step"], len(best["prompt_ids"]), len(best["action_ids"])) != (8, 2505, 2)):
        raise ValueError("source does not match original failed update")
    return best, sha256(raw).hexdigest()


def equal_state(left, right):
    if left.keys() != right.keys() or not left:
        raise ValueError("adapter keys differ or empty")
    for k, a in left.items():
        b = right[k].detach().cpu()
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            raise ValueError(f"adapter differs: {k} {a.dtype} vs {b.dtype}")


def rollout(store, config, decide, path, *, seed=SEED, purpose="capacity-only", feedback=None, execution=None):
    if execution is not None:
        if store is not execution.store:
            raise ValueError("rollout and execution need the same snapshot")
        store=execution.session()
        store.capture=True
    env = GalaxyEDAEnv(store, max_candidates=config["max_candidates"], max_steps=config["horizon"], allow_stop=False)
    env.reset(seed=seed)
    evidence = EvidenceExtractor(store)
    recent, candidates = [], []
    if feedback is not None:
        feedback.reset(evidence.region(store.root()), config["context"])
    with path.open("x", encoding="utf8") as f:
        def emit(r):
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
        emit(dict(kind="start", seed=seed, config=config, root_rows=store.root().row_count,
                  use=purpose, max_tokens=64, temperature=0.7, top_k=0, top_p=1.0))
        for step in range(1, min(20, config["horizon"]) + 1):
            legal = env.action_masks().nonzero()[0].tolist()
            menu = {}
            for i in legal:
                a = env.action_catalog.decode(i)
                label = f"{a.operator.value.capitalize()} population {a.candidate_index}"
                menu[str(i)] = f"{label} by {a.column}" if a.column else label
            obs = dict(step=step, populations=compact([evidence.region(c) for c in env.candidates]),
                       legal_ids=legal, recent=recent[-3:], available_actions=menu)
            msgs = [dict(role="system", content=config["context"] +
                         "\nChoose one action from available_actions. Reply only with its numeric ID."),
                    dict(role="user", content=json.dumps(obs, separators=(",", ":")))]
            if execution is not None:
                store.decision_ready()
            try:
                prefix, target, generated, raw = decide(msgs)
            finally:
                if execution is not None:
                    store.decision_made()
            try:
                idx = json.loads(raw)
            except ValueError:
                idx = None
            r = dict(kind="step", step=step, messages=msgs, prompt_ids=prefix, action_ids=target,
                     generated_ids=generated, raw=raw, evidence=[], outcome="invalid_output")
            source = action = None
            if len(prefix) >= LIMIT:
                r["outcome"] = "context_limit"
            elif type(idx) is int and idx in legal:
                if feedback is not None:
                    action = env.action_catalog.decode(idx)
                    source = env.candidates[action.candidate_index]
                _, _, _, _, info = env.step(idx)
                r.update(outcome=info["outcome"], action=info["action"],
                         evidence=[evidence.region(c).model_dump(mode="json") for c in env.candidates])
            if feedback is not None:
                r["process_reward"] = feedback.observe(step, step == config["horizon"], action, source,
                                                       env.candidates, evidence, r["outcome"])
            emit(r)
            recent.append(dict(action_id=idx if type(idx) is int else None, outcome=r["outcome"]))
            candidates.append(r)
            print(f"{step:02d} {r['outcome']} prompt={len(prefix)} generated={len(generated)}", flush=True)
        best = select(candidates)
        emit(dict(kind="end", selected_step=best["step"] if best else None))
        return best


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def load_base():
    from transformers import Qwen3_5ForConditionalGeneration
    return Qwen3_5ForConditionalGeneration.from_pretrained(
        "/model", local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).to("npu:0")


def train():
    from transformers import AutoTokenizer
    cfg = yaml.safe_load(Path("/pilot/configs/kreda/galaxy.yaml").read_text())
    store = GalaxyStore.from_csv(Path("/galaxy/galaxies.csv"), n_bins=cfg["n_bins"])
    tok = AutoTokenizer.from_pretrained("/model", local_files_only=True)
    base = load_base().eval()
    torch.manual_seed(SEED)
    torch.npu.manual_seed_all(SEED)
    def decide(msgs):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prefix = tok.encode(text, add_special_tokens=False)
        if len(prefix) >= LIMIT:
            return prefix, [], [], ""
        ids = torch.tensor([prefix], device="npu:0")
        with torch.no_grad():
            seq = base.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                temperature=0.7, top_k=0, top_p=1.0, use_cache=True,
                                max_new_tokens=min(64, LIMIT-len(prefix)), return_dict_in_generate=False)
        generated = seq[0, len(prefix):].tolist()
        target = [i for i in generated if i not in tok.all_special_ids]
        return prefix, target, generated, tok.decode(generated, skip_special_tokens=True)
    best = rollout(store, cfg, decide, OUT / "trace.jsonl")
    if best is None:
        raise RuntimeError("no eligible noninitial effective decision; no update")
    update(base, best)


def replay():
    best, digest = read_replay(Path("/prior/trace.jsonl"))
    print("REPLAY_OK step=8 input_tokens=2507 trace_sha256=" + digest, flush=True)
    update(load_base(), best, digest)


def update(base, best, digest=None):
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import load_file
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)
    targets = [n for n, _ in base.named_modules() if ".language_model." in n
               and n.endswith((".self_attn.q_proj", ".self_attn.v_proj"))]
    if not targets:
        raise ValueError("no language attention adapter targets")
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=targets, bias="none")).train()
    if digest is not None:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert base.is_gradient_checkpointing, "activation checkpointing not enabled"
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert params and all("lora_" in n for n in params)
    before = {n: p.detach().cpu().clone() for n, p in params.items()}
    prefix, action = best["prompt_ids"], best["action_ids"]
    report = dict(step=best["step"], prompt_tokens=len(prefix), target_tokens=len(action),
                  input_tokens=len(prefix)+len(action), trainable=sum(p.numel() for p in params.values()))
    if digest is not None:
        report.update(replay_sha256=digest, gradient_checkpointing="nonreentrant")
    opt = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=0, foreach=False)
    torch.npu.synchronize()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
    print("UPDATE_START", report, flush=True)
    t = monotonic()
    loss = model(input_ids=torch.tensor([prefix + action], device="npu:0"),
                 labels=torch.tensor([labels(prefix, action)], device="npu:0"), use_cache=False).loss
    assert math.isfinite(loss.item()), "nonfinite loss"
    print("FORWARD_OK", loss.item(), flush=True)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values()), "bad gradient"
    opt.step()
    torch.npu.synchronize()
    report.update(loss=loss.item(), update_seconds=monotonic()-t,
                  peak_allocated_GiB=torch.npu.max_memory_allocated()/2**30,
                  peak_reserved_GiB=torch.npu.max_memory_reserved()/2**30,
                  max_adapter_change=max((p.detach().cpu()-before[n]).abs().max().item() for n, p in params.items()))
    assert math.isfinite(report["max_adapter_change"]) and report["max_adapter_change"] > 0, "no finite update"
    dump("update.json", report)
    print("UPDATE_OK", report, flush=True)
    mem = {k: v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model, save_embedding_layers=False).items()}
    model.save_pretrained(OUT / "adapter", save_embedding_layers=False)
    equal_state(mem, load_file(str(OUT / "adapter/adapter_model.safetensors")))
    print("SAVE_EXACT_OK", len(mem), flush=True)


def reload():
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    model = PeftModel.from_pretrained(load_base(), str(OUT / "adapter"), is_trainable=False)
    disk = load_file(str(OUT / "adapter/adapter_model.safetensors"))
    equal_state(disk, get_peft_model_state_dict(model, save_embedding_layers=False))
    report = json.loads((OUT / "update.json").read_text())
    report.update(status="passed", exact_reload_tensors=len(disk))
    dump("result.json", report)
    print("REAL_STEP_OK", json.dumps(report), flush=True)


if __name__ == "__main__":
    import torch_npu
    try:
        assert torch.npu.device_count() == 1
        {"train": train, "replay": replay, "reload": reload}[sys.argv[1]]()
    except Exception as exc:
        dump("failure.json", dict(phase=sys.argv[1], error=type(exc).__name__, detail=str(exc)))
        raise
