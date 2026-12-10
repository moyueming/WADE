import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener

import yaml

from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.envs.galaxy_store import GalaxyStore
from kreda.rl.evidence import EvidenceExtractor


def compact(regions):
    return [
        {
            "population": i,
            "filters": r.intervals,
            "rows": r.row_count,
            "means": {
                col: round(r.statistics[col].mean, 4)
                if r.statistics[col].mean is not None else None
                for col in ("redshift", "r")
            },
        }
        for i, r in enumerate(regions)
    ]


def run(csv_path, out, endpoint, model, *, store=None, seed=42, path=None, sampling=False, execution=None):
    config = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/kreda/galaxy.yaml").read_text(encoding="utf8"))
    if store is None:
        store = GalaxyStore.from_csv(csv_path, n_bins=config["n_bins"])
    if execution is None and os.environ.get("WADE_EXECUTION"):
        from kreda.envs.aewo import Execution
        execution=Execution(store,mode=os.environ["WADE_EXECUTION"],policy_version=model)
    if execution is not None:
        if execution.store is not store:
            raise ValueError("tool runtime and pilot must use the same snapshot")
        store=execution.session()
        store.capture=True
    env = GalaxyEDAEnv(store, max_candidates=config["max_candidates"], max_steps=config["horizon"], allow_stop=False)
    env.reset(seed=seed)
    evidence = EvidenceExtractor(store)
    http = build_opener(ProxyHandler({}))
    last = []
    calls = effective = 0
    out.mkdir(parents=True, exist_ok=True)
    path = path or out / f"pilot-menu-v2-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.jsonl"
    print(path, flush=True)
    with path.open("x", encoding="utf8") as stream:
        def emit(record):
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()

        emit(dict(kind="start", protocol="decision20-sample-v1" if sampling else "menu-v2",
                  model=model, endpoint=endpoint, config=config, seed=seed,
                  source=str(csv_path), root_rows=store.root().row_count, python=platform.python_version()))
        for step in range(1, config["horizon"] + 1):
            mask = env.action_masks()
            state = compact([evidence.region(c) for c in env.candidates])
            rules = "Choose one action from available_actions. Reply only with its numeric ID."
            obs = dict(step=step, populations=state, legal_ids=mask.nonzero()[0].tolist(), recent=last[-3:])
            menu = {}
            for idx in obs["legal_ids"]:
                choice = env.action_catalog.decode(idx)
                label = f"{choice.operator.value.capitalize()} population {choice.candidate_index}"
                menu[str(idx)] = f"{label} by {choice.column}" if choice.column else label
            obs["available_actions"] = menu
            body = dict(model=model, messages=[dict(role="system", content=config["context"] + "\n" + rules),
                        dict(role="user", content=json.dumps(obs, separators=(",", ":")))],
                        temperature=0, max_tokens=64, chat_template_kwargs=dict(enable_thinking=False))
            if sampling:
                body.update(temperature=0.7, top_p=1.0, top_k=-1, seed=seed * 100 + step)
            start = monotonic()
            if execution is not None:
                store.decision_ready()
            try:
                request = Request(endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                with http.open(request, timeout=180) as response:
                    answer = json.load(response)
                if sampling and answer.get("model") != model:
                    raise ValueError(f"unexpected response model: {answer.get('model')}")
                raw = answer["choices"][0]["message"]["content"]
            except Exception as exc:
                emit(dict(kind="error", step=step, error=str(exc), request=body))
                raise
            finally:
                if execution is not None:
                    store.decision_made()
            inference = monotonic() - start
            try:
                action = json.loads(raw)
            except (TypeError, ValueError):
                action = None
            result = "invalid_output"
            record = dict(kind="step", step=step, request=body, raw=raw, usage=answer.get("usage"),
                          inference_s=inference, tool_s=0, evidence=[])
            if type(action) is int and 0 <= action < len(mask) and mask[action]:
                start = monotonic()
                _, _, _, _, info = env.step(action)
                record["tool_s"] = monotonic() - start
                calls += 1
                result = info["outcome"]
                effective += int(result == "valid")
                record.update(action=info["action"], evidence=[evidence.region(c).model_dump(mode="json") for c in env.candidates])
            record["outcome"] = result
            emit(record)
            last.append(dict(action_id=action if type(action) is int else None, outcome=result))
            print(f"{step:02d}/{config['horizon']} {result}", flush=True)
        emit(dict(kind="end", decisions=config["horizon"], tool_calls=calls, effective=effective,
                  physical_execution=execution.report() if execution is not None else None))
        print(f"decisions={config['horizon']} tool_calls={calls} effective={effective}", flush=True)


if __name__ == "__main__":
    run(Path(os.getenv("GALAXY_CSV", "/galaxy/galaxies.csv")), Path(os.getenv("PILOT_OUT", "/out")),
        os.getenv("PILOT_ENDPOINT", "http://127.0.0.1:8100/v1/chat/completions"),
        os.getenv("PILOT_MODEL", "qwen35-08b"))
