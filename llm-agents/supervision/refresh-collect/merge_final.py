import hashlib
import json
from pathlib import Path
import shutil

import torch


def compare(a, b):
    a, b = a.float(), b.float()
    if a.shape != b.shape or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("invalid logits")
    delta = (a-b).abs()
    stats = dict(max_abs=float(delta.max()), rms=float(delta.square().mean().sqrt()))
    if stats["max_abs"] > .5 or stats["rms"] > .1 or not torch.equal(a.argmax(-1), b.argmax(-1)):
        raise ValueError(f"merge probe mismatch: {stats}")
    return stats


def main(expected_adapter="31a0c8fb646d1a95e1c55eec8aba9343687901eea115e982525598013642105d"):
    import ctypes
    ctypes.CDLL("libascend_hal.so")
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    torch.set_default_device("cpu")
    print("CPU_MERGE_IMPORT_OK", flush=True)

    base, out = Path("/model"), Path("/merged")
    if any(out.iterdir()):
        raise ValueError("expected fresh empty output")
    sha = hashlib.sha256(Path("/adapter/adapter_model.safetensors").read_bytes()).hexdigest()
    if sha != expected_adapter:
        raise ValueError("wrong final adapter")
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager")
    net = Qwen3_5ForConditionalGeneration.from_pretrained(base, **kwargs)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    ids = tok("Reply with one number: two plus three equals", return_tensors="pt").input_ids
    def logits(model):
        with torch.inference_mode():
            return model.eval()(input_ids=ids,use_cache=False).logits[:, -1].float().clone()
    net = PeftModel.from_pretrained(net, "/adapter", is_trainable=False)
    disk = load_file("/adapter/adapter_model.safetensors")
    live = get_peft_model_state_dict(net, save_embedding_layers=False)
    if len(disk) != 32 or disk.keys()!=live.keys() or not all(torch.equal(a,live[k]) for k,a in disk.items()):
        raise ValueError("adapter reload mismatch")
    with net.disable_adapter():
        baseline = logits(net)
    ref = logits(net)
    if torch.equal(baseline, ref):
        raise ValueError("probe did not detect the adapter")
    merged = net.merge_and_unload(safe_merge=True)
    stats = compare(ref, logits(merged))
    merged.save_pretrained(out, max_shard_size="4GB")
    for p in base.iterdir():
        if p.is_file() and p.suffix in (".jinja",".json",".model",".txt") and not (out/p.name).exists() and not p.name.endswith(".index.json"):
            shutil.copyfile(p,out/p.name)
    del live, net, merged
    import gc
    gc.collect()
    reloaded = Qwen3_5ForConditionalGeneration.from_pretrained(out, **kwargs)
    after = logits(reloaded)
    compare(ref, after)
    if torch.equal(after, baseline):
        raise ValueError("reloaded probe indistinguishable from base")
    receipt = dict(adapter=sha, tensors=len(disk), probe=stats, reload=compare(ref,after))
    (out/"merge-receipt.json").write_text(json.dumps(receipt))
    print("MERGE_RELOAD_OK", receipt, flush=True)


if __name__=="__main__":
    main()
