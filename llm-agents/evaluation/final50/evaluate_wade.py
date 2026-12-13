import hashlib
import json
import sys
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from merge_final import ADAPTER_SHA, ARCHIVE_SHA, BASE_REVISION, CONFIG_SHA

MODEL = "qwen35-9b-grpo-wade-final"


def verify_merge(out):
    receipt = json.loads((out / "merged-model/merge-receipt.json").read_bytes())
    expected = dict(method="WADE", arm="full", base_revision=BASE_REVISION,
                    archive=ARCHIVE_SHA, adapter=ADAPTER_SHA, adapter_config=CONFIG_SHA, tensors=32)
    if not all(receipt.get(k) == v for k, v in expected.items()):
        raise ValueError("expected the released WADE adapter merged with the pinned base model")
    return receipt


def verify_traces(out, endpoint):
    files = {}
    for i in range(1, 51):
        path = out / f"trace-{i:03}.jsonl"
        raw = path.read_bytes()
        start, *steps, end = map(json.loads, raw.splitlines())
        seed = 31000 + i
        if ((start["kind"], start["seed"], start["model"], start["protocol"], start["endpoint"])
                != ("start", seed, MODEL, "decision20-sample-v1", endpoint)
                or (end["kind"], end["decisions"], len(steps)) != ("end", 20, 20)):
            raise ValueError(f"bad trace: {i}")
        for j, row in enumerate(steps, 1):
            q = row["request"]
            if ((row["kind"], row["step"], q["seed"], q["model"], q["temperature"],
                 q["max_tokens"], q["top_k"], q["top_p"], q["chat_template_kwargs"]["enable_thinking"])
                    != ("step", j, seed * 100 + j, MODEL, .7, 64, -1, 1, False)):
                raise ValueError(f"bad decision: {i}/{j}")
        files[path.name] = hashlib.sha256(raw).hexdigest()
    return files


def main(csv, out, endpoint):
    from tools.kreda_llm_pilot.batch import batch

    receipt = verify_merge(out)
    if any(out.glob("trace-*.jsonl")) or (out / "final50.json").exists():
        raise ValueError("refusing to mix evaluation runs")
    body = dict(model=MODEL, messages=[dict(role="user", content="Reply with 5.")],
                temperature=0, max_tokens=8, chat_template_kwargs=dict(enable_thinking=False))
    request = Request(endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=180) as response:
        probe = json.load(response)
    if probe.get("model") != MODEL or not probe.get("choices"):
        raise ValueError("WADE service probe failed")
    (out / "adapter-probe.json").write_text(json.dumps(probe))
    batch(csv, out, endpoint, MODEL, count=50)
    files = verify_traces(out, endpoint)
    manifest = dict(model=MODEL, method="WADE", arm="full", sessions=50, decisions=1000,
                    merge=receipt, files=files)
    (out / "final50.json").write_text(json.dumps(manifest, indent=2))
    print("FINAL50_OK method=WADE sessions=50 decisions=1000")


if __name__ == "__main__":
    if sys.argv[1:] == ["--model-name"]:
        print(MODEL)
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
