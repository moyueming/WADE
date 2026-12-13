import argparse
import json
import shutil
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "main-method-expert-trajectories" / "initial"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", type=Path, help="Fit both scorers under a new directory")
    args = parser.parse_args()
    if args.fit and args.fit.exists():
        parser.error("--fit requires a new output directory")
    with TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        pkg = tmp / "kreda"
        shutil.copytree(HERE.parents[2] / "src" / "kreda", pkg,
                        ignore=shutil.ignore_patterns("__pycache__"))
        for name in "learning features io schema collection data environment evidence".split():
            shutil.copyfile(HERE / f"{name}.py", pkg / "rl" / f"{name}.py")
        shutil.copyfile(HERE / "model.py", pkg / "scorer" / "model.py")
        sys.path[:0] = [str(tmp), str(HERE.parent / "initial-collect")]
        import run

        archive = tmp / "initial-1000-v1.tar"
        labels = DATA / "initial-labels-1000-v1.json"
        with archive.open("wb") as out:
            for suffix in ("aa", "ab"):
                with (DATA / f"{archive.name}.{suffix}").open("rb") as part:
                    shutil.copyfileobj(part, out)
        with tarfile.open(archive) as tar:
            counts = run.check_collection(tar, json.loads(labels.read_bytes()))
        if args.fit:
            run.main(["--expanded", str(archive), str(labels), str(args.fit)])
        else:
            traces, pairs, _ = run.corpus(archive, labels, expanded=True)
            print(f"FIT_INPUT_OK pairs={len(pairs)} train={counts['train']} "
                  f"validation={counts['validation']} test_used=0 traces={len(traces)}")


if __name__ == "__main__":
    main()
