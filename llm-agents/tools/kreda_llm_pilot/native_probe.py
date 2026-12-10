import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


def classify(text, reason):
    if reason == "length":
        return "truncated", text
    if not text.strip() or reason != "stop":
        return "invalid_response", text
    if "</Answer>" in text or "<Code>" not in text:
        return "answer", text
    return "code", text if "</Code>" in text else text + "</Code>"


def completion_budget(count, limit):
    return max(0, min(1024, limit - count))


def main(work=None, seed=None):
    base = Path("/root/.cache/modelscope/wade")
    revision = "afc697a11675c59683b9f6596c3ab3b3d661182a"
    sys.path.insert(0, str(base / "deepanalyze-native" / f"DeepAnalyze-{revision}" / "API"))
    from config import STOP_TOKEN_IDS
    from utils import extract_code_from_segment, prepare_vllm_messages

    csv = base / "datasets/data/galaxy/galaxies.csv"
    config = Path(__file__).resolve().parents[2] / "configs/kreda/galaxy.yaml"
    import yaml
    task = yaml.safe_load(config.read_text())["context"]
    root = base / "deepanalyze-native"
    work = work or Path(tempfile.mkdtemp(prefix="galaxy-pilot-", dir=root))
    (work / "galaxies.csv").symlink_to(csv.resolve(strict=True))
    messages = prepare_vllm_messages([{"role": "user", "content": task}], str(work))
    url = "http://127.0.0.1:8104/v1/chat/completions"
    http = build_opener(ProxyHandler({}))
    server = "wade-deepanalyze-8b-8192" if seed is not None else "wade-deepanalyze-8b-test"
    image = subprocess.check_output(["docker", "inspect", "-f", "{{.Image}}", server], text=True).strip()
    box = "deep-probe-" + uuid4().hex[:12]
    python = "/deps/bin/python"
    deps = base / "deepanalyze-native/exec-env-v2"
    if not (deps / "bin/python").is_symlink() and not (deps / "bin/python").is_file():
        raise RuntimeError("prepare exec-env-v2 first")
    print("Trace:", work, flush=True)
    subprocess.run(["docker", "run", "-d", "--pull=never", "--name", box, "--network=none", "--read-only",
                    "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                    "--memory=3g", "--cpus=2", "--pids-limit=64", "--log-driver=none",
                    "--tmpfs=/tmp:rw,nosuid,nodev,size=128m", "-w", "/tmp", "-e", "HOME=/tmp",
                    "-e", "OPENBLAS_NUM_THREADS=1", "-e", "MPLBACKEND=Agg", "-v", f"{deps}:/deps:ro", "-v", f"{csv}:/tmp/galaxies.csv:ro",
                    "--entrypoint=/bin/sleep", image, "infinity"], check=True, stdout=subprocess.DEVNULL)
    status = "round_limit"
    calls = 0
    try:
        with (work / "trace.jsonl").open("x") as f:
            def log(**row):
                f.write(json.dumps(row) + "\n")
                f.flush()
            if seed is not None:
                log(kind="start", protocol="deepanalyze-native8192-v1", seed=seed, image=image,
                    revision=revision, task=task, model="deepanalyze-8b")
            for step in range(1, 21):
                tok = dict(model="deepanalyze-8b", messages=messages, add_generation_prompt=False)
                req = Request("http://127.0.0.1:8104/tokenize", data=json.dumps(tok).encode(),
                              headers={"Content-Type": "application/json"})
                with http.open(req, timeout=60) as r:
                    measured = json.load(r)
                if seed is not None and measured["max_model_len"] != 8192:
                    raise ValueError("expected an 8192-token server")
                budget = completion_budget(measured["count"], measured["max_model_len"])
                log(step=step, prompt_tokens=measured["count"], context_limit=measured["max_model_len"], output_budget=budget)
                if not budget:
                    status = "context_limit"
                    break
                body = dict(model="deepanalyze-8b", messages=messages, temperature=0,
                            max_tokens=budget, stop_token_ids=STOP_TOKEN_IDS, add_generation_prompt=False)
                if seed is not None:
                    body.update(temperature=0.7, top_p=1.0, top_k=-1, seed=seed * 100 + step)
                log(step=step, request=body)
                req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                try:
                    with http.open(req, timeout=300) as r:
                        result = json.load(r)
                except HTTPError as exc:
                    status = "http_error"
                    log(status=status, code=exc.code, detail=exc.read(4000).decode(errors="replace"))
                    break
                if result["model"] != body["model"]:
                    raise ValueError("unexpected model")
                choice = result["choices"][0]
                kind, text = classify(choice["message"]["content"] or "", choice["finish_reason"])
                log(step=step, response=result, kind=kind)
                print(f"{step:02d} {kind}", flush=True)
                if kind != "code":
                    status = kind
                    break
                code = extract_code_from_segment(text)
                try:
                    if not code:
                        raise SyntaxError("empty code")
                    ast.parse(code)
                except SyntaxError as exc:
                    log(detail=str(exc))
                    status = "invalid_code"
                    break
                proc = subprocess.run(["docker", "exec", "-i", box, "/bin/bash", "-c",
                    'ulimit -f 128; timeout -k 2 75 "$1" -I - > /tmp/.step-output 2>&1; rc=$?; head -c 8192 /tmp/.step-output; exit "$rc"', "_", python],
                    input=code.encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
                output = proc.stdout.decode(errors="replace")
                calls += 1
                log(step=step, code=code, returncode=proc.returncode, execution=output)
                messages.extend([dict(role="assistant", content=text), dict(role="execute", content=output)])
            log(kind="end", status=status, tool_calls=calls)
    finally:
        subprocess.run(["docker", "rm", "-f", box], stdout=subprocess.DEVNULL, check=False)
    print(f"status={status} tool_calls={calls} trace={work}/trace.jsonl", flush=True)
    return status


if __name__ == "__main__":
    main()
