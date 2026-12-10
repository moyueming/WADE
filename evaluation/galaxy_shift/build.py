import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "galaxy" / "galaxies.csv"
EXPECTED = "4a8af7c032745039e43fd7dd3abf2720da84a021e3f81c6e67f2e0d970f2e072"
SEED = 20261126


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if digest(SOURCE) != EXPECTED:
        raise ValueError("Galaxy source hash changed")
    r = pd.read_csv(SOURCE, usecols=["r"])["r"].to_numpy()
    valid = np.isfinite(r) & (r != -9999)
    median = float(np.median(r[valid]))
    masks = {"bright": valid & (r <= median), "faint": valid & (r > median), "missing": ~valid}
    target = round(len(r) / 5)
    missing = round(target * int((~valid).sum()) / len(r))
    bright = round((target - missing) * 0.75)
    quotas = {"bright": bright, "faint": target - missing - bright, "missing": missing}
    rng = np.random.Generator(np.random.PCG64(SEED))
    selected = np.zeros(len(r), dtype=bool)
    for name, mask in masks.items():
        selected[rng.choice(np.flatnonzero(mask), size=quotas[name], replace=False)] = True
    with TemporaryDirectory(dir=ROOT) as temp:
        csv = Path(temp) / "galaxies.csv"
        with SOURCE.open("rb") as src, csv.open("wb") as dst:
            dst.write(next(src))
            for keep, row in zip(selected, src, strict=True):
                if keep:
                    dst.write(row)
        verify = pd.read_csv(csv, usecols=["r"])["r"].to_numpy()
        if len(verify) != target or not np.array_equal(verify, r[selected], equal_nan=True):
            raise ValueError("Output failed readback")
        manifest = Path(temp) / "manifest.json"
        manifest.write_text(json.dumps({
            "protocol": "galaxy-brightness-mixture-v1",
            "source": "../galaxy/galaxies.csv", "source_sha256": EXPECTED,
            "source_rows": len(r), "output_rows": target, "output_sha256": digest(csv),
            "r_median": median, "bright_rule": "finite r != -9999 and r <= source valid median",
            "source_counts": {k: int(v.sum()) for k, v in masks.items()},
            "output_counts": quotas, "sampling_unit": "source row without replacement",
            "seed": SEED, "generator": "PCG64", "numpy": np.__version__,
            "training_table_overlap": "all output rows come from the source table",
            "selection_inputs": ["source row positions", "r"],
        }, indent=2) + "\n", encoding="utf-8")
        for path in (csv, manifest):
            dest = ROOT / path.name
            if dest.exists() and digest(dest) != digest(path):
                raise FileExistsError(f"Conflicting artifact: {dest}")
        for path in (csv, manifest):
            if not (ROOT / path.name).exists():
                path.rename(ROOT / path.name)
    print(target, quotas, median, digest(ROOT / "galaxies.csv"))


if __name__ == "__main__":
    main()
