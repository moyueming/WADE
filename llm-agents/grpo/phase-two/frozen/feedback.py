import json
import math
from pathlib import Path

from kreda.rl.io import file_hash, verify_publication


def provenance(root):
    m = json.loads((root/"provenance.json").read_text())
    seeds = m["supervision_seeds"]
    if (m["schema"] != "kreda-llm-feedback-v1" or m["base_model"] != "Qwen3.5-9B"
        or m["split"] != "training-only" or not seeds or
        any(type(s) != int or 31001 <= s <= 31050 for s in seeds)):
        raise ValueError("ineligible LLM supervision")
    for kind in ("reward","potential"):
        p = root/kind
        verify_publication(p)
        files = json.loads((p/"files.json").read_text())
        if not {"metadata.json","model.pt","encoder.json"} <= files.keys() or file_hash(p/"files.json") != m[kind+"_sha256"]:
            raise ValueError("feedback manifest mismatch")
        meta = json.loads((p/"metadata.json").read_text())
        if meta["kind"] != kind or meta["version"] != "grade-model-v1":
            raise ValueError("wrong scorer format")
        if kind == "potential" and meta["reward_sha256"] != m["reward_sha256"]:
            raise ValueError("potential and terminal reward do not match")
    return m


class FullFeedback:
    def __init__(self, root):
        import torch
        from features import EvidenceEncoder
        from model import GRUSessionScorer
        self.models = {}
        for kind in ("potential","reward"):
            p = root/kind
            enc = EvidenceEncoder.from_dict(json.loads((p/"encoder.json").read_text()))
            ck = torch.load(p/"model.pt",map_location="cpu",weights_only=True)
            model = GRUSessionScorer(ck["input_dim"],ck["hidden_dim"]).eval().requires_grad_(False)
            model.load_state_dict(ck["state_dict"])
            if ck["input_dim"] != enc.dimension:
                raise ValueError("reward input dimensions differ")
            self.models[kind] = enc,model

    def score(self, kind):
        import torch
        enc,model = self.models[kind]
        x = torch.from_numpy(enc.encode(self.steps,self.root,self.context)).unsqueeze(0)
        with torch.inference_mode():
            return model(x,torch.tensor([x.shape[1]])).item()

    def reset(self, root, context):
        self.steps,self.root,self.context,self.seen = [],root,context,{root.region_id}
        self.previous = self.score("potential")

    def observe(self, step, done, action, source, candidates, evidence, outcome):
        from kreda.rl.schema import EvidenceStep
        if action is not None:
            results = [evidence.relative_region(c,source,self.seen) for c in candidates]
            self.steps.append(EvidenceStep(step_index=step-1,action=action,outcome=outcome,
                                           source=evidence.region(source),results=results))
            self.seen.update(r.region_id for r in results)
        current = self.score("reward") if done else self.score("potential") if action is not None else self.previous
        delta,self.previous = current-self.previous,current
        if not math.isfinite(delta):
            raise ValueError("nonfinite shaped reward")
        return delta
