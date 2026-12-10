import os
from pathlib import Path
from uuid import uuid4

from tools.kreda_llm_pilot.run import run
from kreda.envs.galaxy_store import GalaxyStore


def batch(csv_path, out, endpoint, model, count=50):
    out.mkdir(parents=True, exist_ok=True)
    store = GalaxyStore.from_csv(csv_path, n_bins=10)
    for i in range(1, count + 1):
        final = out / f"trace-{i:03}.jsonl"
        if final.is_file():
            continue
        attempt = out / f"attempt-{i:03}-{uuid4().hex}.partial"
        run(csv_path, out, endpoint, model, store=store, seed=31000+i,
            path=attempt, sampling=True)
        attempt.rename(final)
        print(f"COMPLETE {model} {i}/{count}", flush=True)


if __name__ == "__main__":
    batch(Path("/galaxy/galaxies.csv"), Path("/out"), os.environ["BATCH_ENDPOINT"],
          os.environ["BATCH_MODEL"])
