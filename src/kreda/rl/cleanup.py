

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from kreda.rl.io import digest, file_hash, read_jsonl, verify_publication, write_json
from kreda.rl.judge_result import validate_result

OLD_RESPONSES = (
    "judge-responses-ds-pro",
    "judge-responses-ds-flash",
    "judge-responses-ds-flash-packed-v2",
    "judge-responses-ds-flash-packed-v2-32k",
    "judge-responses-ds-flash-packed-v2-nothink",
    "judge-responses-ds-flash-cards-v3-low",
)
OLD_UPLOADS = (
    "GRADE-reuse-update.zip",
    "GRADE-judge-efficient-update.zip",
    "GRADE-judge-diagnostics-update.zip",
    "GRADE-judge-output-limit-update.zip",
    "GRADE-judge-thinking-update.zip",
    "GRADE-judge-fast-update.zip",
    "GRADE-judge-recovery-update.zip",
    "GRADE-judge-recovery-v2-update.zip",
)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _safe(path, boundary):
    if not path.absolute().is_relative_to(boundary.absolute()) or path == boundary:
        raise ValueError(f"outside cleanup boundary: {path}")
    for item in (path, *path.parents):
        if item.is_symlink() or (hasattr(item, "is_junction") and item.is_junction()):
            raise ValueError(f"linked path is not allowed: {item}")
    if not path.resolve().is_relative_to(boundary.resolve()):
        raise ValueError(f"resolved path escapes boundary: {path}")


def _scan(path, boundary):
    _safe(path, boundary)
    if path.is_file():
        return [path]
    files = []
    for current, dirs, names in os.walk(path, followlinks=False):
        for name in dirs + names:
            child = Path(current) / name
            _safe(child, boundary)
            if name == "RUNNING.lock":
                raise ValueError(f"active or stale lock; stop and inspect it first: {child}")
        files.extend(Path(current) / name for name in names)
    return files


def _verify(run):
    pool, judge, source = run / "completed/pool", run / "judge-cards-v3", run / "judge"
    for path in (pool, judge, source):
        verify_publication(path)
        hashes = _json(path / "files.json")
        if not {"pairs.jsonl", "traces.jsonl", "manifest.json"} <= hashes.keys():
            raise ValueError("publication is missing required evidence hashes")
    manifest = _json(pool / "manifest.json")
    protocol = _json(run / "completed/protocol.json")
    if (
        manifest.get("kind") != "grade-pool-v1"
        or manifest.get("pairs") != 1000
        or manifest.get("dataset_id") != protocol.get("dataset_id")
        or manifest.get("protocol_sha256") != digest(protocol)
    ):
        raise ValueError("completed pool does not match the expected 1000-pair protocol")
    pairs = read_jsonl(pool / "pairs.jsonl")
    pair_ids = {p["pair_id"] for p in pairs}
    if len(pairs) != 1000 or len(pair_ids) != 1000:
        raise ValueError("wrong or duplicate pool pairs")
    for path in (judge, source):
        for name in ("pairs.jsonl", "traces.jsonl"):
            if file_hash(pool / name) != file_hash(path / name):
                raise ValueError(f"current judge evidence differs from final pool: {name}")
    resp = run / "judge-responses-ds-flash-cards-v3-high-32k"
    if _json(resp / "protocol.json")["judge_sha256"] != file_hash(judge / "files.json"):
        raise ValueError("current responses belong to another judge artifact")
    hashes = _json(judge / "files.json")
    if "tasks.jsonl" not in hashes:
        raise ValueError("task file is not covered by publication hashes")
    tasks = read_jsonl(judge / "tasks.jsonl")
    expected = {(p, o) for p in pair_ids for o in ("ab", "ba")}
    if len(tasks) != 2000 or {(t["pair_id"], t["orientation"]) for t in tasks} != expected:
        raise ValueError("judge tasks do not match the final pool")
    rows = read_jsonl(resp / "responses.jsonl")
    seen = set()
    for row in rows:
        key = row["pair_id"], row["orientation"]
        if key not in expected or key in seen:
            raise ValueError("duplicate or foreign saved judgment")
        validate_result({k: row[k] for k in ("winner", "confidence", "reason")})
        seen.add(key)
    if not seen:
        raise ValueError("no current saved judgments; inspect paths before cleanup")
    return len(seen)


def _archive_paid_records(run, files):
    if not files:
        return
    audit = run / "cleanup-audit"
    audit.mkdir(exist_ok=True)
    target = audit / "retired-judge-records.zip"
    entries = {}
    if target.exists():
        with ZipFile(target) as old:
            entries = {n: old.read(n) for n in old.namelist()}
    for path in files:
        name, data = path.relative_to(run).as_posix(), path.read_bytes()
        if name in entries and entries[name] != data:
            raise ValueError(f"retired log changed after archival: {name}")
        entries[name] = data
    temp = audit / "retired-judge-records.zip.tmp"
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(name, data)
    with ZipFile(temp) as archive:
        if archive.testzip() is not None or any(archive.read(n) != d for n, d in entries.items()):
            raise ValueError("retired log archive verification failed")
    temp.replace(target)


def clean_obsolete(project_root, *, apply=False):
    root = Path(project_root).absolute()
    run = root / "artifacts/grade/round1-reuse"
    _scan(run, root)
    candidates = [run / "completed/groups", run / "judge-packed-v2", root / "artifacts/grade/pilot"]
    candidates += [run / name for name in OLD_RESPONSES]
    candidates += [root.parent / name for name in OLD_UPLOADS]
    targets, paid_files = [], []
    for path in candidates:
        boundary = root.parent if path.name in OLD_UPLOADS else root
        files = _scan(path, boundary)
        if path.exists():
            targets.append((path, sum(p.stat().st_size for p in files)))
            if path.name in OLD_RESPONSES:
                paid_files.extend(files)
    resp = run / "judge-responses-ds-flash-cards-v3-high-32k"
    lock = resp / "RUNNING.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        saved = _verify(run)
        report = {
            "applied": apply,
            "saved_judgments": saved,
            "candidate_bytes": sum(size for _, size in targets),
            "candidates": [str(p) for p, _ in targets],
            "removed": [],
        }
        if apply and targets:
            _archive_paid_records(run, paid_files)
            audit = run / "cleanup-audit"
            audit.mkdir(exist_ok=True)
            write_json(audit / "latest-cleanup.json", report)
            for path, _ in targets:
                _scan(path, root.parent if path.name in OLD_UPLOADS else root)
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                report["removed"].append(str(path))
                write_json(audit / "latest-cleanup.json", report)
        return report
    finally:
        lock.unlink()
