import importlib.util
import sys

from sharpee.config import ROOT


def load(script: str):
    """A script as a module, because scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location(f"{script}_script", ROOT / "scripts" / f"{script}.py")
    module = sys.modules[f"{script}_script"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
