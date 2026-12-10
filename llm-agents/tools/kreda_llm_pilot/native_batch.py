import os
import tempfile
from pathlib import Path

from native_probe import main as run


def collect(root, runner=run, count=50):
    root.mkdir(parents=True, exist_ok=True)
    for i in range(1, count + 1):
        final = root / f"trace-{i:03d}.jsonl"
        if final.exists():
            continue
        work = Path(tempfile.mkdtemp(prefix=f"attempt-{i:03d}-", dir=root))
        status = runner(work, 31000 + i)
        if status not in {"answer", "truncated", "invalid_response", "context_limit", "invalid_code", "round_limit"}:
            raise RuntimeError(f"service failure: {work}")
        os.link(work / "trace.jsonl", final)
        print(f"COMPLETE deepanalyze-8b {i}/{count} status={status}", flush=True)


if __name__ == "__main__":
    collect(Path("/root/.cache/modelscope/wade/deepanalyze-native8192-v1"))
