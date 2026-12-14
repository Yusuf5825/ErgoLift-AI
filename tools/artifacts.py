"""Verify or restore approved local research files. Never fetch or overwrite."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "config/artifacts.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, help="Trusted local ErgoLift directory")
    parser.add_argument("--group", choices=["app", "benchmark", "research", "all"], default="all")
    args = parser.parse_args()
    pending = []
    for name, item in json.loads(MANIFEST.read_text(encoding="utf8")).items():
        if args.group not in ("all", item["group"]):
            continue
        dest = (ROOT / name).resolve()
        if not dest.is_relative_to(ROOT):
            raise ValueError(name)
        expected = item["sha256"]
        if dest.exists():
            if digest(dest) != expected:
                raise SystemExit(f"Conflict. File left untouched: {name}")
        elif args.from_dir:
            src = (args.from_dir / name).resolve()
            if not src.is_relative_to(args.from_dir.resolve()) or digest(src) != expected:
                raise SystemExit(f"Invalid source: {name}")
            pending.append((src, dest, expected))
        else:
            raise SystemExit(f"Missing: {name}")
    for src, dest, expected in pending:
        dest.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            copy = Path(tmp) / dest.name
            shutil.copyfile(src, copy)
            if digest(copy) != expected:
                raise ValueError(dest.name)
            # Windows rename refuses existing targets, including concurrent writes.
            if os.name == "nt":
                copy.rename(dest)
            else:
                dest.hardlink_to(copy)
    print(f"Verified {args.group}. Restored {len(pending)} files.")


if __name__ == "__main__":
    main()
