import json
import os
from pathlib import Path

import numpy as np
import yaml

from curiosity import score_group
from formal_state import write_json
from grpo import advantages
from kreda.rl.io import file_hash


def check():
    ref = Path("/reference")
    for name,expected in (("setup.json","a3003a33c4d91742619c5b2dc8e8ec922c91ec0d4c09b9f038b3c1446a69305e"),
                          ("result.json","350030341414f30e8782664f42a841aa60a29c7af27956bd84ac6bc9efb2c1d5")):
        if file_hash(ref/name) != expected:
            raise ValueError(f"reference mismatch: {name}")
    setup = json.loads((ref/"setup.json").read_bytes())
    if (setup["image"] != os.environ["GRPO_IMAGE"] or
        setup["config"] != yaml.safe_load(Path("/pilot/configs/kreda/galaxy.yaml").read_text()) or
        setup["csv"] != file_hash("/galaxy/galaxies.csv")):
        raise ValueError("training image, task or Galaxy snapshot differs from the execution arm")
    for p in ["/model/config.json","/model/tokenizer.json","/pilot/tools/kreda_llm_pilot/run.py"]:
        if setup["files"][p] != file_hash(p):
            raise ValueError(f"input differs from execution arm: {p}")
    attempt = ref/json.loads((ref/"result.json").read_bytes())["attempts"][0]
    branches = []
    for i in range(4):
        rows = [json.loads(l) for l in (attempt/f"branch-{i}.jsonl").read_bytes().splitlines()]
        if (len(rows) != 22 or rows[0].get("use") != "grpo-execution-training" or
            rows[0].get("seed") != 54001 or rows[-1]["kind"] != "end"):
            raise ValueError("not the committed first training group")
        branches.append(rows[1:-1])
    rs,counts = score_group({},branches)
    flipped,rev = score_group({},branches[::-1])
    if flipped != rs[::-1] or counts != rev:
        raise ValueError("branch order affected bonuses")
    receipt = dict(training_attempt=attempt.name,unique_queries=len(counts),
                   tied_depths=int((np.array(advantages(rs))==0).all(axis=0).sum()),
                   external_calls=0, use_counts_for_training=False)
    write_json(Path("/out/offline-replay.json"),receipt)
    print("CURIOSITY_REPLAY_OK",receipt,flush=True)


if __name__ == "__main__":
    check()
