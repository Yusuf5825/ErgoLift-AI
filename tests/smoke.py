"""Compile sources in memory and import modules without opening cameras or GUIs."""
from pathlib import Path
import importlib
import json
import sys

root = Path(__file__).resolve().parents[1]
src = root / "src"
sys.path.insert(0, str(src))
files = [p for folder in ("src","tests","research","notebooks","tools","demo")
         for p in (root / folder).rglob("*.py")]
for path in files:
    compile(path.read_bytes(), str(path), "exec")
for path in (root / "research/notebooks").glob("*.ipynb"):
    for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"]
            compile("".join(cell["source"]), str(path), "exec")
loaded = []
for path in src.rglob("*.py"):
    if path.stem.startswith("demo_app") or path.stem == "camera_bencmark":
        continue
    name = ".".join(path.relative_to(src).with_suffix("").parts)
    importlib.import_module(name)
    loaded.append(name)
from auto_labeler_v2 import SIDES, classify
from ergolift.models.gru_attention import GRUAttention
from models.gru_attention import GRUAttention as HistoricalGRU
assert HistoricalGRU is GRUAttention
assert set(SIDES)=={"left","right"} and callable(classify)
print(len(files), "compiled,", len(loaded), "module imports")
