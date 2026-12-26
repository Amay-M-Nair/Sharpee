"""The project is set up as docs/overhaul_plan.md describes: packages, pinned versions, and what git ignores."""

import importlib
import re
import subprocess
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).parents[1]
PACKAGES = ["ingestion", "validation", "preprocessing", "features", "strategies", "portfolio", "backtest",
            "models", "training", "evaluation", "paper"]


def pins() -> dict[str, Requirement]:
    """The pins that apply to this system and Python version."""
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    found = [Requirement(line) for line in lines if re.match(r"[A-Za-z0-9]", line)]
    return {canonicalize_name(r.name): r for r in found if not r.marker or r.marker.evaluate()}


def declared() -> list[Requirement]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = [r for group in project["optional-dependencies"].values() for r in group]
    return [Requirement(r) for r in project["dependencies"] + extras]


@pytest.mark.parametrize("name", PACKAGES)
def test_every_package_in_the_plan_can_be_imported(name):
    assert importlib.import_module(f"sharpee.{name}").__doc__


def test_no_package_is_missing_from_the_list():
    assert sorted(p.parent.name for p in (ROOT / "src" / "sharpee").glob("*/__init__.py")) == sorted(PACKAGES)


@pytest.mark.parametrize("need", declared(), ids=lambda r: r.name)
def test_every_dependency_is_pinned_inside_its_allowed_range(need):
    pin = next(iter(pins()[canonicalize_name(need.name)].specifier))
    assert pin.operator == "=="
    assert need.specifier.contains(pin.version)


def test_the_environment_matches_the_pins():
    wanted = {name: next(iter(r.specifier)).version for name, r in pins().items()}
    wrong = {name: f"{version(name)}, pinned {v}" for name, v in wanted.items() if version(name) != v}
    assert not wrong, f"run: pip install -r requirements.txt -e .  ({wrong})"


@pytest.mark.parametrize("path, ignored", [
    ("data/raw/yahoo/20270101/prices.parquet", True),
    ("data/processed/returns.parquet", True),
    ("data/reference/securities.parquet", True),
    ("runs/0001/metrics.json", True),
    (".env", True),
    (".venv-overhaul/pyvenv.cfg", True),
    ("data/manifests/20270101.json", False),
    ("src/sharpee/ingestion/yahoo.py", False),
    ("configs/data.yaml", False),
])
def test_git_ignores_prices_runs_and_keys_but_not_code(path, ignored):
    found = subprocess.run(["git", "check-ignore", "--quiet", "--no-index", path], cwd=ROOT, check=False)
    assert found.returncode == (0 if ignored else 1)
