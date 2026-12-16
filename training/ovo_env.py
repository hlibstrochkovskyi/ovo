import importlib.util
import json
from pathlib import Path
import sys


def load_extension():
    target = Path(__file__).resolve().parents[1] / "crates/ovo-py/target"
    name = "libovo_py.dylib" if sys.platform == "darwin" else "libovo_py.so"
    builds = [target / profile / name for profile in ("release", "debug")]
    builds = [path for path in builds if path.is_file()]
    if builds:
        path = max(builds, key=lambda p: p.stat().st_mtime)
        spec = importlib.util.spec_from_file_location("ovo_py", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    try:
        import ovo_py
    except ImportError as error:
        raise ImportError("Build the extension with cargo build --release --manifest-path crates/ovo-py/Cargo.toml") from error
    return ovo_py


ovo = load_extension()


def evaluate(model, stages, episodes, seed, width=4.2, shield=False):
    data = None if model is None else json.dumps(model, allow_nan=False)
    return [
        json.loads(ovo.evaluate_pilot_json(data, episodes, seed, stage, width, shield))
        for stage in stages
    ]
