import math

import numpy as np


COLS = ("u","g","r","i","z","petroRad_r","redshift")
RULE = dict(version="galaxy-atena-style-tv-v1",interest="source mean TV",
            diversity="nearest previous result mean TV, including root, branch-local",
            mask="source predicates, result predicates and action column",
            bins="Galaxy bins plus missing", mix="row-weighted geometric mean",
            other=0,external_calls=0)


def profile(region):
    n = region["row_count"]
    hist = []
    for col in COLS:
        s = region["statistics"][col]
        v = np.array([*s["bin_counts"],s["missing_count"]],dtype=float)
        if n <= 0 or not np.isfinite(v).all() or (v < 0).any() or v.sum() != n:
            raise ValueError("invalid result histogram")
        hist.append(v/n)
    return np.stack(hist) if len({len(v) for v in hist}) == 1 else hist


def score(root, rows):
    profiles = {}
    def display(reg):
        key = reg["region_id"]
        if key not in profiles:
            profiles[key] = profile(reg)
        return profiles[key]
    seen = {root["region_id"]:display(root)}
    menu = [root]
    rewards,components = [],[]
    for t,row in enumerate(rows,1):
        if row["step"] != t or row["kind"] != "step":
            raise ValueError("invalid rollout sequence")
        results = row["evidence"]
        reward = interest = diversity = 0.
        if row["outcome"] == "valid":
            a = row["action"]
            idx = a["candidate_index"]
            if type(idx) is not int or not 0 <= idx < len(menu) or not results:
                raise ValueError("invalid reward source")
            source = menu[idx]
            fixed = {c for c,_ in source["predicates"]} | {a.get("column")}
            total = sum(r["row_count"] for r in results)
            for r in results:
                x = display(r)
                mask = [k for k,c in enumerate(COLS) if c not in fixed and c not in dict(r["predicates"])]
                if not mask:
                    continue
                def distance(y):
                    return sum(float(np.abs(x[k]-y[k]).sum()) for k in mask)/(2*len(mask))
                i = distance(display(source))
                d = min(distance(y) for y in seen.values())
                weight = r["row_count"]/total
                reward += weight*math.sqrt(i*d)
                interest += weight*i
                diversity += weight*d
            seen.update((r["region_id"],display(r)) for r in results)
        if results:
            menu = results
        rewards.append(reward)
        components.append(dict(interest=interest,diversity=diversity))
    return rewards,components


def root_evidence(store):
    from kreda.rl.evidence import EvidenceExtractor
    return EvidenceExtractor(store).region(store.root()).model_dump(mode="json")
