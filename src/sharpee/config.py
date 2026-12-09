"""YAML configs live in <repo>/configs; paths in them are relative to the repo root.

Setting the environment variable SHARPEE_VARIANT=<name> overlays
configs/variants/<name>.yaml on the data and experiment settings, so a
robustness run (e.g. a 400-stock universe) writes to its own runs and reports
folders and never touches the main results.

Every file is checked against its schema (config_schema.py) as it is loaded.
"""

import os
from pathlib import Path

import yaml

from .config_schema import check_years, validate, validate_variant

ROOT = Path(__file__).resolve().parents[2]


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(*names: str) -> dict:
    """Merge configs/<name>.yaml files in order; later files win on key clashes."""
    cfg = {}
    for name in names:
        cfg.update(validate(name, _read(ROOT / "configs" / f"{name}.yaml")))
    variant = os.environ.get("SHARPEE_VARIANT")
    if variant and {"data", "experiment"} & set(names):
        path = ROOT / "configs" / "variants" / f"{variant}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"SHARPEE_VARIANT={variant}: no {path.relative_to(ROOT).as_posix()}; "
                                    f"variants are {', '.join(variants()) or 'none'}")
        cfg.update(validate_variant(variant, _read(path)))
    if {"data", "experiment"} <= set(names):
        check_years(cfg)
    return cfg


def variants() -> list[str]:
    """Names of the robustness variants in configs/variants."""
    return sorted(p.stem for p in (ROOT / "configs" / "variants").glob("*.yaml"))


def repo_path(p) -> Path:
    """Resolve a config path against the repo root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
