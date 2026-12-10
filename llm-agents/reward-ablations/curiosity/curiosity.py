import hashlib
import json
import math
from collections import Counter


ROOT_ID = hashlib.sha256(b"[]").hexdigest()
RULE = dict(version="query-count-v1", key=["source_region_id","operator","column"],
            valid="1/sqrt(1+prior_successes)", other=0, branch_counts="snapshot-plus-private",
            merge="after-four-branches", midpoint="carry", external_calls=0)


def score_group(counts, branches):
    if len(branches) != 4:
        raise ValueError("expected four branches")
    merged = Counter(counts)
    rewards = []
    for rows in branches:
        local = Counter()
        regions = [ROOT_ID]
        scores = []
        for t,row in enumerate(rows,1):
            if row["kind"] != "step" or row["step"] != t:
                raise ValueError("invalid step sequence")
            score = 0.
            if row["outcome"] == "valid":
                a = row["action"]
                i = a["candidate_index"]
                if type(i) is not int or not 0 <= i < len(regions) or not row["evidence"]:
                    raise ValueError("missing source or post-action evidence")
                key = json.dumps([regions[i],a["operator"],a.get("column")],separators=(",",":"))
                score = 1/math.sqrt(1+counts.get(key,0)+local[key])
                local[key] += 1
            if row["evidence"]:
                regions = [r["region_id"] for r in row["evidence"]]
            scores.append(score)
        merged.update(local)
        rewards.append(scores)
    return rewards,dict(merged)
