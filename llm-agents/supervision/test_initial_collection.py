import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "initial-collect"))
import initial_batch as batch


def test_schedule_matches_released_comparisons():
    slots = batch.schedule()
    assert Counter(s["split"] for s in slots) == {"train": 750, "validation": 125, "test": 125}
    assert len({i for s in slots for i in s["sources"]}) == 1165
    archive = HERE.parent / "main-method-expert-trajectories/initial/trajectories.zip"
    with ZipFile(archive) as z, z.open("pairs.jsonl") as stream:
        for n, (slot, row) in enumerate(zip(slots, map(json.loads, stream), strict=True)):
            assert slot["slot"] == n
            assert slot["split"] == row["split"]
            first, second = slot["branches"]
            assert row["pair_id"] == f"initial-{8100000 + 100 * first[0]}"
            comparison = row["comparison"]
            if "prefix" in comparison:
                assert first[0] == second[0]
                assert len(comparison["prefix"]) == slot["depth"]
            else:
                assert first[0] != second[0]
                assert len(comparison["prefix_A"]) == len(comparison["prefix_B"]) == slot["depth"]


def test_pilot_reuse_requires_verified_files(tmp_path):
    pilot, out = tmp_path / "pilot", tmp_path / "out"
    pilot.mkdir()
    out.mkdir()
    slots = batch.schedule()
    hashes = {}
    for slot in slots[:96]:
        i = slot["slot"]
        raw = gzip.compress(batch.encode({"selection": slot}))
        (pilot / f"pair-{i:03d}.json.gz").write_bytes(raw)
        hashes[i] = hashlib.sha256(raw).hexdigest()
        if i:
            (pilot / f"pair-{i:03d}.sha256").write_text(hashes[i])
    meta = dict(canary=hashes[0], policy="p", dataset="d", config="c", slots=slots)
    schedule = batch.encode(dict(meta, slots=slots[:96]))
    (pilot / "schedule.json").write_bytes(schedule)
    (pilot / "complete.json").write_bytes(batch.encode(dict(
        schedule=hashlib.sha256(schedule).hexdigest(), hashes=hashes)))

    batch.import_pilot(pilot, out, meta)
    assert len(list(out.glob("*.json.gz"))) == 96
    assert (out / "pair-095.json.gz").read_bytes() == (pilot / "pair-095.json.gz").read_bytes()
    with pytest.raises(ValueError, match="incomplete"):
        batch.export_batch(out, hashes)
    with pytest.raises(ValueError, match="incompatible"):
        batch.import_pilot(pilot, out, dict(meta, policy="other"))
    (pilot / "pair-095.json.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        batch.import_pilot(pilot, out, meta)
