import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2] / "weights/WADE-LLM-EDA-GRPO-LoRA-weights-only.tar.gz"
BASE_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
ARCHIVE_SHA = "54630714ee3329a349d73d2c33936bd2d85fc931a5131c95608ac5b0e28b7123"
ADAPTER_SHA = "9c7db2a0908662b2d32beb407a56fce496ec9593c8e97b259eec79f391dfbb1e"
CONFIG_SHA = "c65394bd7295358e35c26831dabfc1ccd1b9ce4b8692fd09d4de9f4a76f63e9d"


def unpack_release(archive, dest):
    raw = archive.read_bytes()
    checksum = archive.with_name(archive.name + ".sha256").read_text().split()
    if checksum != [ARCHIVE_SHA, archive.name] or hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("WADE archive checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for name, expected in (("adapter_config.json", CONFIG_SHA),
                               ("adapter_model.safetensors", ADAPTER_SHA)):
            data = tar.extractfile("adapter/" + name).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"WADE adapter mismatch: {name}")
            (dest / name).write_bytes(data)
    print(f"WADE_ADAPTER_OK archive={ARCHIVE_SHA} adapter={ADAPTER_SHA}", flush=True)


def check_base(base):
    if (base / "model.safetensors").exists() or (base / "adapter_config.json").exists():
        raise ValueError("expected the unmodified sharded Qwen3.5-9B base model")
    for line in (HERE / "base.sha256").read_text().splitlines():
        expected, name = line.split()
        with (base / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"wrong Qwen3.5-9B revision: {name}")


def compare(a, b):
    import torch

    a, b = a.float(), b.float()
    if a.shape != b.shape or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("invalid logits")
    delta = (a-b).abs()
    stats = dict(max_abs=float(delta.max()), rms=float(delta.square().mean().sqrt()))
    if stats["max_abs"] > .5 or stats["rms"] > .1 or not torch.equal(a.argmax(-1), b.argmax(-1)):
        raise ValueError(f"merge probe mismatch: {stats}")
    return stats


def merge(base, adapter, out):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    torch.set_default_device("cpu")
    print("CPU_MERGE_IMPORT_OK", flush=True)

    out.mkdir(parents=True, exist_ok=False)
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager")
    net = Qwen3_5ForConditionalGeneration.from_pretrained(base, **kwargs)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    ids = tok("Reply with one number: two plus three equals", return_tensors="pt").input_ids
    def logits(model):
        with torch.inference_mode():
            return model.eval()(input_ids=ids,use_cache=False).logits[:, -1].float().clone()
    net = PeftModel.from_pretrained(net, str(adapter), is_trainable=False, local_files_only=True)
    disk = load_file(str(adapter / "adapter_model.safetensors"))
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
    reload_stats = compare(ref, after)
    if torch.equal(after, baseline):
        raise ValueError("reloaded probe indistinguishable from base")
    receipt = dict(method="WADE", arm="full", base_revision=BASE_REVISION,
                   archive=ARCHIVE_SHA, adapter=ADAPTER_SHA, adapter_config=CONFIG_SHA,
                   tensors=len(disk), probe=stats, reload=reload_stats)
    (out/"merge-receipt.json").write_text(json.dumps(receipt))
    print("MERGE_RELOAD_OK", receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Verify and merge the released WADE LoRA adapter")
    parser.add_argument("--check-only", action="store_true", help="verify the release without loading the base model")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.check_only and (not args.base or not args.out):
        parser.error("merging requires --base and --out")
    with TemporaryDirectory(prefix="wade-adapter-") as tmp:
        adapter = Path(tmp)
        unpack_release(ARCHIVE, adapter)
        if not args.check_only:
            check_base(args.base)
            merge(args.base, adapter, args.out)


if __name__ == "__main__":
    main()
