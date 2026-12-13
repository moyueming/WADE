import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PARTS = HERE.parents[1] / "main-method-expert-trajectories" / "midpoint"
NAME = "refresh-016-1000-v1.tar"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def assemble(path):
    expected = json.loads((HERE / "label-audit-manifest.json").read_bytes())["archive_sha256"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / NAME
            with staged.open("wb") as out:
                for suffix in ("aa", "ab"):
                    with (PARTS / f"{NAME}.{suffix}").open("rb") as part:
                        shutil.copyfileobj(part, out)
            verify(staged, expected)
            staged.rename(path)
    else:
        verify(path, expected)
    print(f"Archive verified: {path}", flush=True)


def load_frozen_code(tmp):
    pkg = tmp / "kreda"
    shutil.copytree(HERE.parents[2] / "src" / "kreda", pkg, ignore=shutil.ignore_patterns("__pycache__"))
    for folder, modules in {
        "envs": "aewo galaxy_store galaxy_env observation",
        "rl": "learning features io schema collection data environment evidence",
        "scorer": "model",
    }.items():
        for module in modules.split():
            shutil.copyfile(HERE / "frozen" / f"{module}.py", pkg / folder / f"{module}.py")
    sys.path.insert(0, str(tmp))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="Keep or verify the TAR at this file path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--assemble-only", action="store_true", help="Verify files and TAR without PyTorch")
    mode.add_argument("--fit", type=Path, help="Refit both scorers into a new output directory")
    args = parser.parse_args()
    if args.assemble_only and not args.archive:
        parser.error("--assemble-only requires --archive")
    if args.fit and args.fit.exists():
        parser.error("--fit requires a new output directory")
    for line in (HERE / "files.sha256").read_text(encoding="ascii").splitlines():
        expected, name = line.split()
        verify(HERE / name, expected)

    with TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        archive = args.archive or tmp / NAME
        assemble(archive)
        if args.assemble_only:
            return
        load_frozen_code(tmp)
        import fit
        import transition

        transition.binding()
        verify(HERE / "cross-split-audit.json", transition.read(HERE / "fit-exclusions.json")["audit_sha256"])
        traces, pairs, targets = fit.corpus(archive, HERE / "refresh-labels-016-1000-v1.json")
        counts = Counter(p["split"] for p in pairs)
        print(f"FIT_INPUT_OK train={counts['train']} validation={counts['validation']} "
              f"test_used={counts['test']} traces={len(traces)}", flush=True)
        if args.fit:
            out = args.fit
            out.mkdir(parents=True)
            opts = dict(epochs=100, seed=0, threads=2, progress=True, evaluate_test=False,
                        corpus_validator=fit.validate)
            fit.fit_reward(traces, pairs, targets, out / "reward", **opts)
            fit.fit_potential(traces, out / "reward", out / "potential", **opts)
            fit.FrozenEvidenceModel.load(out / "potential", reward_path=out / "reward")
            print(f"Standalone feedback fit verified: {out}")


if __name__ == "__main__":
    main()
