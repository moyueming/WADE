
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def source_lock(name):
    return json.loads(Path(__file__).with_name("sources.lock.json").read_text())[name]


def verify_file(path, blob_hash):
    data = Path(path).read_bytes()
    actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if actual != blob_hash:
        raise ValueError(f"official source hash mismatch: {path}")


def local_source_path(root, relative):
    
    portable = "".join(f"%{ord(c):02X}" if c in '%<>:"|?*\\' else c for c in relative)
    return Path(root) / portable


def prepare_sources(name, destination):
    lock = source_lock(name)
    root = Path(destination).resolve()

    def fetch(item):
        relative, expected = item
        path = local_source_path(root, relative)
        if not path.is_file():
            url = (f"https://raw.githubusercontent.com/{lock['repository']}/"
                   f"{lock['revision']}/{urllib.parse.quote(relative, safe='/')}")
            data = urllib.request.urlopen(url, timeout=60).read()
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if actual != expected:
                raise ValueError(f"official source hash mismatch: {relative}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        verify_file(path, expected)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(fetch, lock["files"].items()))
    return root


def verify_sources(name, root):
    lock = source_lock(name)
    for path, expected in lock["files"].items():
        verify_file(local_source_path(root, path), expected)
    return lock
