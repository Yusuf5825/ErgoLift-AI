"""Offline CI checks. No model imports, network or private dataset required."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    listed = (ROOT / "GITHUB_FILES.txt").read_text(encoding="utf8").splitlines()
    files = set(listed)
    assert len(listed) == len(files)
    if (ROOT / ".git").exists():
        tracked = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
                      .decode().rstrip("\0").split("\0"))
        assert tracked == files, tracked ^ files
    for name in listed:
        path = ROOT / name
        assert path.is_file() and not path.is_symlink(), name
        assert path.stat().st_size < 10_000_000, name
        assert not re.search(r"(?i)(^|/)(\.venv|video_library|__pycache__|\.env|data/raw)(/|$)|\.(pt|pth|mp4|avi|mov|npz|pyc|key|pem|zip)$", name), name
        if path.suffix in (".png", ".pdf"):
            continue
        s = path.read_text(encoding="utf-8-sig")
        assert not re.search(r"(?i)\b[A-Z]:[\\/]+(?:Users|ErgoLift-AI|workspace)[\\/]|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[a-zA-Z0-9]{30,}|BEGIN [A-Z ]*PRIVATE KEY-----", s), name
        if path.suffix == ".py":
            compile(s, name, "exec")
        if path.suffix in (".json", ".ipynb"):
            obj = json.loads(s)
            if path.suffix == ".ipynb":
                for cell in obj["cells"]:
                    assert not cell.get("outputs") and not cell.get("attachments")
                    if cell["cell_type"] == "code":
                        compile("".join(cell["source"]), name, "exec")
        if path.suffix == ".csv":
            data = rows(name)
            assert data and all(None not in r and None not in r.values() for r in data), name
        if path.suffix == ".md":
            for link in re.findall(r"\]\(([^)\n]+)\)", s):
                url = urlsplit(link)
                if not url.scheme and url.path:
                    dest = (path.parent / unquote(url.path)).resolve()
                    assert dest.is_relative_to(ROOT) and dest.exists(), (name, link)
    assert sum(n.endswith(".ipynb") for n in files) == 15
    pdf = (ROOT / "docs/ErgoLift-AI.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and pdf.rstrip().endswith(b"%%EOF")
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) == 16
    start = int(pdf.split(b"startxref")[-1].split()[0])
    assert pdf[start:start+4] == b"xref"
    for n, entry in enumerate(pdf[start:].splitlines()[2:], start=0):
        if not entry.strip() or entry.startswith(b"trailer"):
            break
        if entry.rstrip().endswith(b"n"):
            assert pdf[int(entry[:10]):].startswith(f"{n} 0 obj".encode())
    manifest = json.loads((ROOT / "config/artifacts.json").read_text())
    for name, item in manifest.items():
        assert item["group"] in ("app", "benchmark", "research")
        assert item["policy"] and item["source"] and item["bytes"] > 0
        assert re.fullmatch("[0-9a-f]{64}", item["sha256"])
        if item["access"] == "git":
            content = (ROOT / name).read_bytes()
            assert name in files and len(content) == item["bytes"], name
            assert hashlib.sha256(content).hexdigest() == item["sha256"], name
        else:
            assert name not in files, name
    assert sum(x["access"] == "release" for x in manifest.values()) == 61
    test = rows("benchmark_data/test_runs.csv")
    val = rows("benchmark_data/validation_runs.csv")
    keys = lambda data: {(r["model"], int(r["seed"])) for r in data}
    assert len(test) == len(val) == len(keys(test)) == 60 and keys(test) == keys(val)
    assert len({r["model"] for r in test}) == 12
    assert {int(r["seed"]) for r in test} == {7, 42, 99, 123, 2026}
    histories = [n for n in files if n.startswith("results/dataset_v2/multi_seed/") and n.endswith("/history.csv")]
    assert len(histories) == 60
    for r in test:
        model = r["model"]
        variant = {"gru": "no_attention", "gru_attention": "baseline"}.get(model, model)
        sub = variant if model.startswith(("mlp", "lstm")) else "ablation/" + variant
        folder = f"results/dataset_v2/multi_seed/{sub}/seed_{r['seed']}/"
        assert folder + "history.csv" in histories and int(r["n"]) == 23
        assert manifest[folder + "best.pt"]["sha256"] == r["checkpoint_sha256"]
    print(f"OK: {len(files)} tracked files, 15 notebooks, 60 histories, {len(manifest)} artifacts")


if __name__ == "__main__":
    main()
