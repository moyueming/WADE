import json
import os
from pathlib import Path

from kreda.rl.io import file_hash


INITIAL = ("97766d629da7a6687ea65ca8a3f7edcd7827aed219ff3d978e1c9c150b509118",
           "9fbf132549bd1f17cded6b1939958a240f3abb1d55cb8571b238933bcf737fa9")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def initial(meta):
    need(meta.get("stage") == "initial" and meta.get("test_used") == 0 and
         (meta.get("fit_pairs"), meta.get("validation_pairs")) == (607, 100) and
         meta.get("archive_sha256") == "0eb042c279c17ad38537f81183bc57164e90643b62819174d23db9a0f7e2cef8" and
         meta.get("labels_sha256") == "197c47dcb9af193fc2ff8c93bd0bc08fd2143d469e9d2d8e44e99a6a4475e941" and
         tuple(meta.get(k+"_sha256") for k in ("reward","potential")) == INITIAL,
         "initial formal scorers do not match the audited ones")


def phase_one_groups(committed):
    need(type(committed) is int and 0 <= committed <= 16, "outside first phase")
    return range(committed+1,17)


def seal(out, protocol, groups, updates):
    from formal_state import write_json
    need(groups == 16 and updates > 0, "not a committed group-16 update")
    ck = out/"resume.pt"
    frozen = out/"group-016.resume.pt"
    if not frozen.exists():
        os.link(ck, frozen)
    need(file_hash(ck) == file_hash(frozen), "boundary checkpoint changed")
    adapter = out/"dev-adapter-016"
    row = dict(status="awaiting_refresh",groups=groups,updates=updates,protocol=protocol,
               checkpoint_sha256=file_hash(frozen),adapter_sha256=file_hash(adapter/"adapter_model.safetensors"),
               adapter_config_sha256=file_hash(adapter/"adapter_config.json"),
               initial_reward=INITIAL[0],initial_potential=INITIAL[1])
    dest = out/"refresh-required.json"
    if dest.exists():
        need(json.loads(dest.read_bytes()) == row, "boundary receipt changed")
    else:
        write_json(dest,row)
    return row


def require_rehearsal(path):
    r = json.loads(Path(path).read_bytes())
    need(r.get("schema") == "isolated-refresh-fixture-v1" and r.get("status") == "passed"
         and r.get("code") == file_hash(Path(__file__).with_name("rehearse.py"))
         and r.get("device") == "npu:0" and r.get("restored_update") == 2,
         "missing isolated device rehearsal")
    device = json.loads(Path(path).with_name("device-ok.json").read_bytes())
    need(device["code"] == file_hash(Path(__file__).with_name("device_check.py"))
         and device["status"]=="passed" and device["resumed_updates"]==2, "missing real-adapter rehearsal")
