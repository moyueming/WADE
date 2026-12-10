from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path


def canonical(value) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_jsonl(path, values):
    with Path(path).open("w", encoding="utf-8") as stream:
        stream.writelines(canonical(value) + "\n" for value in values)


@contextmanager
def publication(path):
    
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    marker = path / "INCOMPLETE"
    marker.write_text("Stage not completed. Use a new output path after diagnosing failure.\n")
    yield path
    files = {
        p.name: file_hash(p)
        for p in path.iterdir()
        if p.is_file() and p.name not in {"INCOMPLETE", "files.json"}
    }
    write_json(path / "files.json", files)
    marker.unlink()


def verify_publication(path):
    path = Path(path)
    if (path / "INCOMPLETE").exists():
        raise ValueError(f"incomplete artifact: {path}")
    hashes = json.loads((path / "files.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        if Path(name).name != name or file_hash(path / name) != expected:
            raise ValueError(f"artifact hash mismatch: {name}")
