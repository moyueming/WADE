import json
from pathlib import Path

from kreda.rl.io import digest, file_hash


HERE = Path(__file__).resolve().parent
ARCHIVE = "09d32aaa675f376d03722cae31109d427967126e0b31c35edae9f035bcd6c1d5"
LABELS = "5e545ea8b9811e46d059e3b24191acc09d48df5fe3b26628d99f7d4d03f2aca9"
PARENT = "5cdeaaca73f0d523e405616944a4d9f8c15201356e7c78beaa4fbcf706be85fe"
CK = "11ab5de524bf8e1ebcbd26597ec82f46a16ab7abbbfe16e4463f9469812c237c"
ADAPTER = "68bcd2f721072216ae5261529919dc36e221d277770db920192a900ac917c130"
CONFIG = "c22a630bc0d90bde9dcce2141bfbc668a6a0c8e1f6fc3a034d36b995eb81c535"
EXCLUSIONS = {"train": [154, 290, 542, 730], "validation": [868], "test": []}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_bytes())


def selected(row):
    slot = row["slot"]
    return (slot["split"] in ("train", "validation") and row["accepted_side"] in ("a", "b")
            and slot["slot"] not in EXCLUSIONS[slot["split"]])


def binding():
    path = HERE / "fit-exclusions.json"
    receipt = read(path)
    need(all(receipt[k] == v for k, v in EXCLUSIONS.items()), "wrong exclusions")
    return dict(stage="refresh-016", checkpoint_sha256=CK, labels_sha256=LABELS, archive_sha256=ARCHIVE,
                exclusions_sha256=file_hash(path), fit_pairs=690, validation_pairs=118, test_used=0,
                requested_model="gpt-6.2-sol", requested_effort="medium", verified_model=None,
                verified_effort=None, external_calls=0)


def checked_parent(phase):
    old, seal = read(phase/"setup.json"), read(phase/"refresh-required.json")
    need(digest(old) == seal["protocol"] == PARENT and seal["status"] == "awaiting_refresh" and
         (seal["groups"], seal["updates"]) == (16, 320), "wrong phase-one seal")
    for name, key, h in [("group-016.resume.pt", "checkpoint_sha256", CK),
                         ("dev-adapter-016/adapter_model.safetensors", "adapter_sha256", ADAPTER),
                         ("dev-adapter-016/adapter_config.json", "adapter_config_sha256", CONFIG)]:
        need(file_hash(phase/name) == seal[key] == h, f"sealed file changed: {name}")
    return old


def child_protocol(old, live, code):
    expected = dict(old)
    need(expected.pop("refresh_after") == 16 and expected["version"] == "kreda-grpo-16plus16-v1",
         "wrong source protocol")
    expected.update(version="kreda-grpo-v1", feedback=live["feedback"])
    need(live == expected and live["arm"] == "full" and live["physical_execution"] == "aewo",
         "phase-two runtime differs from phase one")
    return dict(live, version="wade-grpo-16plus16-phase2-v1", parent_protocol=digest(old),
                checkpoint_sha256=CK, refresh_after=16, transition_code=code)


def transition_protocol(live):
    from boundary import require_rehearsal
    phase = Path("/phase")
    old = checked_parent(phase)
    require_rehearsal(phase/"rehearsal/passed.json")
    need(all(k in live["feedback"] and live["feedback"][k] == v for k,v in binding().items()),
         "refresh provenance mismatch")
    need(live["feedback"]["image"] == live["image"], "refresh image mismatch")
    code = {k:file_hash(HERE/k) for k in ("runner.py","transition.py","fit.py","inside.sh","launch.sh")}
    return child_protocol(old, live, code)


def first_restore(out, actor, empty, opt, rng, npu, *, phase=Path("/phase")):
    import shutil
    from formal_state import restore
    state = restore(phase/"group-016.resume.pt", PARENT, actor, empty, opt, rng, npu)
    need(state == read(phase/"progress.json") and
         (state["groups"],state["decisions"],state["updates"]) == (16,1280,320), "wrong midpoint state")
    need(len(set(state["attempts"])) == len(state["attempts"]) == 16, "incomplete phase-one ledger")
    for entry in state["attempts"]:
        src = phase/entry
        need(src.resolve().parent == phase/"attempts", "invalid attempt path")
        shutil.copytree(src, out/entry, dirs_exist_ok=True)
    return state
