import json
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener

import yaml

from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.envs.galaxy_store import GalaxyStore
try:
    from kreda.rl.environment import EvidenceEnv
except ModuleNotFoundError as exc:
    if exc.name != "kreda.rl.environment":
        raise
    from environment import EvidenceEnv
from kreda.rl.io import digest, file_hash
from tools.kreda_llm_pilot.run import compact


def pair(store, cfg, choose, index, prefix, index_limit=1000):
    if not 0 <= index < index_limit or prefix not in (5, 10) or cfg["horizon"] != 20:
        raise ValueError("invalid pair protocol")
    seed = 8100000 + 100 * index
    branches = []
    for branch in range(2):
        raw = GalaxyEDAEnv(store, max_steps=20, max_candidates=cfg["max_candidates"], allow_stop=False)
        env = EvidenceEnv(raw, context=cfg["context"])
        env.reset(seed=seed)
        rows, recent = [], []
        for step in range(1, 21):
            ids = env.action_masks().nonzero()[0].tolist()
            menu = {}
            for i in ids:
                a = raw.action_catalog.decode(i)
                label = f"{a.operator.value.capitalize()} population {a.candidate_index}"
                menu[str(i)] = f"{label} by {a.column}" if a.column else label
            obs = dict(step=step, populations=compact([env.extractor.region(c) for c in raw.candidates]),
                       legal_ids=ids, recent=recent[-3:], available_actions=menu)
            msgs = [dict(role="system", content=cfg["context"] +
                         "\nChoose one action from available_actions. Reply only with its numeric ID."),
                    dict(role="user", content=json.dumps(obs, separators=(",", ":")))]
            sampler = seed + step + (40 * branch if step > prefix else 0)
            replay = branch and step <= prefix
            if replay:
                original = branches[0][step-1]
                reply, usage = original["raw"], original["usage"]
            else:
                reply, usage = choose(msgs, sampler)
            try:
                action = json.loads(reply)
            except (TypeError, ValueError):
                action = None
            evidence, outcome = None, "invalid_output"
            if type(action) is int and action in ids:
                *_, info = env.step(action)
                evidence, outcome = info["evidence"].model_dump(mode="json"), info["outcome"]
            record = dict(step=step, sampling_seed=sampler, messages=msgs, raw=reply, usage=usage,
                          evidence=evidence, outcome=outcome)
            if replay and record != original:
                raise ValueError("replayed prefix changed")
            recent.append(dict(action_id=action if type(action) is int else None, outcome=outcome))
            rows.append(record)
        branches.append(rows)
        env.close()
    suffixes = [[r["evidence"] for r in b[prefix:] if r["evidence"] is not None] for b in branches]
    return dict(root=env.root.model_dump(mode="json"), context=cfg["context"], lineage_seed=seed,
                prefix_length=prefix, branches=branches, divergent_evidence=suffixes[0] != suffixes[1])


def main():
    model = "qwen35-9b"
    base = "http://127.0.0.1:8103/v1"
    http = build_opener(ProxyHandler({}))
    with http.open(base + "/models", timeout=10) as resp:
        if model not in [r["id"] for r in json.load(resp)["data"]]:
            raise ValueError("frozen 9B service unavailable")
    n = 0

    def choose(messages, seed):
        nonlocal n
        req = Request(base + "/chat/completions", data=json.dumps(dict(
            model=model, messages=messages, temperature=.7, top_p=1., top_k=-1,
            seed=seed, max_tokens=64, chat_template_kwargs={"enable_thinking": False}
        )).encode(), headers={"Content-Type": "application/json"})
        with http.open(req, timeout=180) as resp:
            answer = json.load(resp)
        if answer.get("model") != model:
            raise ValueError("wrong response model")
        n += 1
        print("LOCAL_DECISION", n, flush=True)
        return answer["choices"][0]["message"]["content"], answer.get("usage")

    cfg = yaml.safe_load(Path("/pilot/configs/kreda/galaxy.yaml").read_text())
    csv = Path("/galaxy/galaxies.csv")
    start = monotonic()
    store = GalaxyStore.from_csv(csv, n_bins=cfg["n_bins"])
    snapshot = file_hash(csv)
    for i, prefix in enumerate((5, 10)):
        record = pair(store, cfg, choose, i, prefix)
        record.update(purpose="rehearsal-only", model=model, dataset_sha256=snapshot,
                      external_calls=0, elapsed_seconds=monotonic()-start)
        out = Path("/out") / f"pair-{i}.json"
        with out.open("x", encoding="utf8") as f:
            json.dump(record, f, allow_nan=False)
        print("PAIR_OK", i, "divergent=", record["divergent_evidence"], digest(record), flush=True)
    print("PAIR_REHEARSAL_OK local_calls=65 external_calls=0", flush=True)


if __name__ == "__main__":
    main()
