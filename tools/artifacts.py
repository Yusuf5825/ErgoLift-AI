"""Verify assets, retrieve published files, or import an authorized local bundle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "config/artifacts.json"


def verify(path, size, sha):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing or unexpected size: {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"SHA-256 mismatch: {path.name}")


def fetch(url, dest, size, sha):
    if not url.startswith(("https://github.com/ultralytics/assets/releases/download/",
                           "https://github.com/Yusuf5825/ErgoLift-AI/releases/download/",
                           "https://openaipublic.azureedge.net/clip/models/")):
        raise ValueError("Unknown download source")
    print("Downloading", url, flush=True)
    with urllib.request.urlopen(url, timeout=90) as response, dest.open("xb") as out:
        if not response.geturl().startswith("https://"):
            raise ValueError("HTTPS required")
        left = size
        while chunk := response.read(1024 * 1024):
            left -= len(chunk)
            if left < 0:
                raise ValueError("Download exceeds manifest size")
            out.write(chunk)
    verify(dest, size, sha)


def restore(root, manifest, group, download=False, folder=None, bundle=None, public=False):
    pending, missing, checked = [], [], 0
    root = root.resolve()
    for name, item in manifest.items():
        if group not in ("all", item["group"]) or (public and item["access"] == "local"):
            continue
        dest = (root / name).resolve()
        if not dest.is_relative_to(root):
            raise ValueError(name)
        if dest.exists():
            verify(dest, item["bytes"], item["sha256"])
            checked += 1
        elif folder or (download and item["access"] in ("release", "download")) or (
                bundle and item["access"] == "release"):
            pending.append((name, item, dest))
        else:
            missing.append(name)
    if missing:
        raise ValueError(f"{len(missing)} missing. First: {missing[0]}. See README.")
    with tempfile.TemporaryDirectory(dir=root, prefix=".assets-") as tmp:
        cache = Path(tmp)
        archive = None
        staged = []
        for number, (name, item, dest) in enumerate(pending):
            copy = cache / str(number)
            if folder:
                src = (folder / name).resolve()
                if not src.is_relative_to(folder.resolve()):
                    raise ValueError(name)
                shutil.copyfile(src, copy)
            elif item["access"] == "release":
                if archive is None:
                    archive = bundle or cache / "models.zip"
                    if not bundle:
                        fetch(item["source"], archive, item["archive_bytes"], item["archive_sha256"])
                    verify(archive, item["archive_bytes"], item["archive_sha256"])
                with zipfile.ZipFile(archive) as z:
                    if z.getinfo(name).file_size != item["bytes"]:
                        raise ValueError(name)
                    with z.open(name) as f, copy.open("xb") as out:
                        shutil.copyfileobj(f, out)
            else:
                fetch(item["source"], copy, item["bytes"], item["sha256"])
            verify(copy, item["bytes"], item["sha256"])
            staged.append((copy, dest))
        for copy, dest in staged:
            dest.parent.mkdir(exist_ok=True, parents=True)
            if os.name == "nt":
                copy.rename(dest)
            else:
                dest.hardlink_to(copy)
    print(f"Verified {checked + len(pending)} files. Restored {len(pending)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-dir", type=Path, help="Trusted original project or bundle directory")
    mode.add_argument("--download", action="store_true", help="Retrieve public assets only")
    mode.add_argument("--bundle", type=Path, help="Official model ZIP only, without third-party weights")
    parser.add_argument("--public", action="store_true", help="Exclude restricted research files")
    parser.add_argument("--group", choices=["app", "benchmark", "research", "all"], default="all")
    args = parser.parse_args()
    data = json.loads(MANIFEST.read_text(encoding="utf8"))
    if args.bundle:
        data = {k: v for k, v in data.items() if v["access"] == "release"}
    try:
        restore(ROOT, data, args.group, args.download, args.from_dir, args.bundle,
                args.public or args.download)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"Artifact check failed: {exc}") from exc


if __name__ == "__main__":
    main()
