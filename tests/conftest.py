import importlib.util
import sys

from sharpee.config import ROOT


def load(script: str):
    spec = importlib.util.spec_from_file_location(f"{script}_script", ROOT / "scripts" / f"{script}.py")
    module = sys.modules[f"{script}_script"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def contents(folder) -> dict:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}
