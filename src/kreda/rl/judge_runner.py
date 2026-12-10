from __future__ import annotations

import json
import os
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from threading import Lock

from kreda.rl.io import (
    canonical,
    digest,
    file_hash,
    read_jsonl,
    verify_publication,
    write_json,
)
from kreda.rl.judge_encoding import task_content
from kreda.rl.judge_result import normalize_labels, validate_result
from kreda.rl.release_protocol import BLIND_MODEL, TRAINING_EXPERT


def _generation_options(model, base_url):
    from urllib.parse import urlsplit

    if urlsplit(base_url).hostname == "api.deepseek.com" and model in {
        "deepseek-v4-pro",
        "deepseek-flash",
    }:
        return {
            "thinking": {"type": "enabled"},
            "reasoning_effort": "high",
            "max_tokens": 16384,
        }
    if model in {BLIND_MODEL, TRAINING_EXPERT}:
        return {"max_tokens": 16384}
    return {"temperature": 0, "max_tokens": 1024}


def _http_error_details(error, api_key):
    from urllib.error import HTTPError

    if not isinstance(error, HTTPError):
        return {}
    try:
        detail = error.read(8192).decode("utf-8", errors="replace")
    except (OSError, HTTPException):
        detail = "Unable to read HTTP error body"
    if api_key:
        detail = detail.replace(api_key, "[REDACTED]")
    return {"http_status": error.code, "http_error": detail[:2000]}


def _append(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_judge(
    judge_path,
    output,
    *,
    model,
    base_url,
    max_calls,
    api_key=None,
    timeout=120,
    max_tokens=None,
    thinking=None,
    reasoning_effort=None,
    workers=1,
    transport=None,
):
    
    judge_path, output = Path(judge_path), Path(output)
    verify_publication(judge_path)
    if max_calls < 1:
        raise ValueError("max_calls must be positive")
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 32:
        raise ValueError("workers must be an integer between 1 and 32")
    generation_options = _generation_options(model, base_url)
    if thinking is not None:
        if thinking not in {"enabled", "disabled"}:
            raise ValueError("thinking must be enabled or disabled")
        if "thinking" not in generation_options:
            raise ValueError(
                "explicit thinking control is supported only for official DeepSeek models"
            )
        generation_options["thinking"] = {"type": thinking}
        if thinking == "disabled":
            generation_options.pop("reasoning_effort", None)
    if reasoning_effort is not None:
        if reasoning_effort not in {"low", "medium", "high", "max"}:
            raise ValueError("unsupported reasoning effort")
        if "thinking" in generation_options and generation_options["thinking"] != {"type": "enabled"}:
            raise ValueError("reasoning_effort requires enabled thinking on official DeepSeek")
        generation_options["reasoning_effort"] = reasoning_effort
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        generation_options["max_tokens"] = max_tokens
    protocol = {
        "judge_sha256": file_hash(judge_path / "files.json"),
        "model": model,
        "base_url": base_url.rstrip("/"),
        **generation_options,
    }
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "RUNNING.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    try:
        protocol_path = output / "protocol.json"
        if protocol_path.exists():
            if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
                raise ValueError("judge protocol changed; use a new output directory")
        else:
            write_json(protocol_path, protocol)
        attempts_path, response_path = output / "attempts.jsonl", output / "responses.jsonl"
        attempts = read_jsonl(attempts_path) if attempts_path.exists() else []
        responses = read_jsonl(response_path) if response_path.exists() else []
        done = {(r["pair_id"], r["orientation"]) for r in responses}
        if len(done) != len(responses):
            raise ValueError("duplicate saved judge responses")
        tasks = read_jsonl(judge_path / "tasks.jsonl")
        expected = {(r["pair_id"], r["orientation"]) for r in tasks}
        if len(expected) != len(tasks) or not done <= expected:
            raise ValueError("duplicate tasks or unknown saved responses")
        prompt = (judge_path / "system_prompt.txt").read_text(encoding="utf-8")
        if transport is None and not api_key:
            raise ValueError("set GRADE_JUDGE_API_KEY for the explicit judge stage")
        journal_lock = Lock()

        def journal(path, value):
            with journal_lock:
                _append(path, value)

        def execute(payload, attempt):
            started = time.monotonic()
            diagnostics = {"parsing_stage": "transport"}
            try:
                if transport is None:
                    request = urllib.request.Request(
                        base_url.rstrip("/") + "/chat/completions",
                        data=canonical(payload).encode(),
                        headers={
                            "Authorization": "Bearer " + api_key,
                            "Content-Type": "application/json",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        body = response.read().decode("utf-8")
                    journal(
                        output / "raw_responses.jsonl",
                        {
                            **attempt,
                            "body": body.replace(api_key, "[REDACTED]"),
                            "latency_seconds": time.monotonic() - started,
                        },
                    )
                    diagnostics["parsing_stage"] = "response_json"
                    raw = json.loads(body)
                    diagnostics["parsing_stage"] = "response_structure"
                    if not isinstance(raw, dict):
                        raise TypeError("API response must be a JSON object")
                    usage = raw.get("usage") or {}
                    journal(
                        output / "usage.jsonl",
                        {**attempt, "usage": usage, "latency_seconds": time.monotonic() - started},
                    )
                    choice = raw["choices"][0]
                    content = choice["message"]["content"]
                    reasoning = choice["message"].get("reasoning_content")
                    finish = choice.get("finish_reason")
                    diagnostics.update(
                        finish_reason=finish,
                        content_characters=len(content) if isinstance(content, str) else None,
                        reasoning_characters=len(reasoning) if isinstance(reasoning, str) else None,
                    )
                    diagnostics["parsing_stage"] = "finish_reason"
                    if finish is not None and finish != "stop":
                        raise ValueError(f"judge response did not finish normally: {finish}")
                    diagnostics["parsing_stage"] = "content_json"
                    if isinstance(content, str) and content.startswith("```"):
                        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
                    result = json.loads(content)
                else:
                    result, usage = transport(payload)
                    journal(
                        output / "usage.jsonl",
                        {**attempt, "usage": usage, "latency_seconds": time.monotonic() - started},
                    )
                diagnostics["parsing_stage"] = "result_validation"
                original_result = result
                result, normalizations = normalize_labels(result)
                validate_result(result)
                if normalizations:
                    journal(
                        output / "normalizations.jsonl",
                        {
                            **attempt,
                            "original": original_result,
                            "normalized": result,
                            "transformations": normalizations,
                            "policy": "format-only-v2",
                        },
                    )
                journal(
                    response_path,
                    {
                        "pair_id": attempt["pair_id"],
                        "orientation": attempt["orientation"],
                        **result,
                    },
                )
                return True
            except (OSError, HTTPException, ValueError, KeyError, TypeError, IndexError) as error:
                journal(
                    output / "failures.jsonl",
                    {
                        **attempt,
                        "error_type": type(error).__name__,
                        "error_message": (
                            str(error).replace(api_key, "[REDACTED]") if api_key else str(error)
                        )[:1000],
                        **diagnostics,
                        **_http_error_details(error, api_key),
                        "latency_seconds": time.monotonic() - started,
                    },
                )
                return False

        pending = [t for t in tasks if (t["pair_id"], t["orientation"]) not in done]
        pending = pending[: max(0, max_calls - len(attempts))]
        
        
        running, active_pairs = {}, set()
        run_started = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            while pending or running:
                while len(running) < workers and len(attempts) < max_calls:
                    position = next(
                        (i for i, t in enumerate(pending) if t["pair_id"] not in active_pairs), None
                    )
                    if position is None:
                        break
                    task = pending.pop(position)
                    payload = {
                        "model": model,
                        **generation_options,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": task_content(task)},
                        ],
                    }
                    attempt = {
                        "attempt": len(attempts) + 1,
                        "pair_id": task["pair_id"],
                        "orientation": task["orientation"],
                        "request_sha256": digest(payload),
                        "timestamp": datetime.now(UTC).isoformat(),
                    }
                    
                    journal(attempts_path, attempt)
                    attempts.append(attempt)
                    key = (task["pair_id"], task["orientation"])
                    active_pairs.add(key[0])
                    running[executor.submit(execute, payload, attempt)] = key
                if not running:
                    break
                completed, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in completed:
                    key = running.pop(future)
                    active_pairs.remove(key[0])
                    if future.result():
                        done.add(key)
                    print(
                        f"judge attempts={len(attempts)}/{max_calls} "
                        f"completed={len(done)}/{len(tasks)} in_flight={len(running)}",
                        flush=True,
                    )
        report = {
            "attempts": len(attempts),
            "max_calls": max_calls,
            "completed": len(done),
            "missing": len(expected - done),
            "model": model,
            "workers": workers,
            "run_wall_time_seconds": time.monotonic() - run_started,
        }
        write_json(output / "summary.json", report)
        return report
    finally:
        lock.unlink()
