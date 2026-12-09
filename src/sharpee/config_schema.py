"""Typed schemas for the YAML configs, checked when they are loaded.

A typo in a config key used to surface only as a KeyError deep inside a run
(or, for an optional key, not at all). Each file is now checked against a
dataclass schema: unknown keys (with a suggestion), missing keys, wrong types,
model parameters the model does not accept, and tune-grid keys that point at
nothing all fail at load time. The configs are still used as plain dicts.
"""

import dataclasses
import difflib
import inspect
import types
import typing
from dataclasses import dataclass


class ConfigError(ValueError):
    pass


@dataclass
class DataConfig:
    start: str
    end: str
    market_ticker: str
    membership_url: str
    raw_dir: str
    processed_dir: str
    universe_size: int
    min_price: float
    history_days: int
    min_history_frac: float
    dollar_volume_window: int
    pca_window: int
    n_factors: int
    max_lookback: int


@dataclass
class CostScenario:
    spread_mult: float
    borrow_rate: float


@dataclass
class RealisticCosts:
    tiers: list[list[float]]
    tier_floor_bps: float
    scenarios: dict[str, CostScenario]
    primary: str


@dataclass
class ExperimentConfig:
    cost_bps: float
    cost_grid: list[float]
    cap: float
    embargo_days: int
    train_start: int
    val_years: int
    test_years: list[int]
    holdout_years: list[int]
    runs_dir: str
    reports_dir: str
    seed: int
    realistic_costs: RealisticCosts
    # Replication variants only (docs/holdout_2026.md): read the frozen settings and trial log from
    # frozen_dir instead of runs_dir, and compare with the sealed results in sealed_reports_dir.
    frozen_dir: str | None = None
    sealed_reports_dir: str | None = None


@dataclass
class BaselineConfig:
    window: int
    entry: float
    exit_short: float
    exit_long: float
    kappa_min: float
    tune: dict[str, list[float]] | None = None


@dataclass
class TrainConfig:
    lr: float
    weight_decay: float
    max_epochs: int
    patience: int
    block_days: int
    grad_clip: float
    exposure_lambda: float
    train_cost_bps: float


@dataclass
class NetworkConfig:
    model: str
    lookback: int
    params: dict
    train: TrainConfig
    tune: dict[str, list] | None = None


@dataclass
class TabularConfig:
    model: str
    lookback: int
    params: dict
    tune: dict[str, list] | None = None


NETWORKS = ("mlp", "temporal_cnn", "transformer")
TABULAR = ("ridge", "gbm")
SCHEMAS = {"data": DataConfig, "experiment": ExperimentConfig, "baseline": BaselineConfig,
           **{n: NetworkConfig for n in NETWORKS}, **{n: TabularConfig for n in TABULAR}}


def _unknown(key: str, allowed, where: str) -> ConfigError:
    hint = difflib.get_close_matches(key, list(allowed), n=1)
    return ConfigError(f"{where}: unknown key '{key}'" + (f" (did you mean '{hint[0]}'?)" if hint else ""))


def _check(tp, value, where: str):
    """Raise ConfigError unless value matches the type annotation tp."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return
        tp = next(a for a in args if a is not type(None))
        origin, args = typing.get_origin(tp), typing.get_args(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
        _check_fields(tp, value, where)
    elif origin is list or tp is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        for i, item in enumerate(value):
            if args:
                _check(args[0], item, f"{where}[{i}]")
    elif origin is dict or tp is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
        for k, v in value.items():
            if args:
                _check(args[1], v, f"{where}.{k}")
    elif tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
    elif tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
    elif tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected text, got {value!r}")


def _check_fields(cls, raw: dict, where: str, partial: bool = False):
    hints = typing.get_type_hints(cls)
    for key in raw:
        if key not in hints:
            raise _unknown(key, hints, where)
    if not partial:
        for f in dataclasses.fields(cls):
            required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
            if required and f.name not in raw:
                raise ConfigError(f"{where}: missing key '{f.name}'")
    for key, value in raw.items():
        _check(hints[key], value, f"{where}.{key}")


def _accepted_params(model: str) -> set[str]:
    """Keyword arguments the model's constructor takes (imported lazily: torch and sklearn are heavy)."""
    if model in NETWORKS:
        from .models import MODELS
        return set(inspect.signature(MODELS[model]).parameters) - {"lookback"}
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    estimator = Ridge() if model == "ridge" else HistGradientBoostingRegressor()
    return set(estimator.get_params()) - ({"early_stopping", "random_state"} if model == "gbm" else set())


def _check_tune(raw: dict, where: str, nested: bool):
    for key in raw.get("tune") or {}:
        if nested:
            section, _, name = key.partition(".")
            ok = isinstance(raw.get(section), dict) and name in raw[section]
        else:
            ok = key in raw and key != "tune"
        if not ok:
            raise ConfigError(f"{where}: tune key '{key}' does not name a setting in this file")


def validate(name: str, raw: dict) -> dict:
    """Check one config file's contents against its schema; returns raw unchanged."""
    where = f"configs/{name}.yaml"
    cls = SCHEMAS.get(name)
    if cls is None:
        raise ConfigError(f"{where}: no schema for this config")
    _check_fields(cls, raw, where)
    if cls in (NetworkConfig, TabularConfig):
        if raw["model"] != name:
            raise ConfigError(f"{where}: model is '{raw['model']}', expected '{name}'")
        accepted = _accepted_params(name)
        for key in raw["params"]:
            if key not in accepted:
                raise _unknown(key, accepted, f"{where}.params")
        _check_tune(raw, where, nested=True)
    elif cls is BaselineConfig:
        _check_tune(raw, where, nested=False)
    elif cls is ExperimentConfig:
        rc = raw["realistic_costs"]
        if rc["primary"] not in rc["scenarios"]:
            raise ConfigError(f"{where}.realistic_costs: primary '{rc['primary']}' is not a scenario")
        ranks = [t[0] for t in rc["tiers"]]
        if any(len(t) != 2 for t in rc["tiers"]) or ranks != sorted(ranks):
            raise ConfigError(f"{where}.realistic_costs.tiers: expected [max_rank, bps] pairs in ascending rank")
    return raw


def check_years(cfg: dict):
    """Cross-file check on merged data + experiment settings: every evaluated year must lie inside the data."""
    first, last = int(cfg["start"][:4]), int(cfg["end"][:4])
    for key in ("test_years", "holdout_years"):
        outside = [y for y in cfg[key] if not cfg["train_start"] <= y <= last]
        if outside:
            raise ConfigError(f"{key} {outside} fall outside the data ({cfg['train_start']}-{last}); "
                              f"check end in configs/data.yaml or the variant")
    if cfg["train_start"] < first:
        raise ConfigError(f"train_start {cfg['train_start']} is before the data starts ({cfg['start']})")


def validate_variant(variant: str, raw: dict) -> dict:
    """A variant overlays data and experiment settings, so it may set any of their keys, and only those."""
    where = f"configs/variants/{variant}.yaml"
    for key, value in raw.items():
        cls = next((c for c in (DataConfig, ExperimentConfig) if key in typing.get_type_hints(c)), None)
        if cls is None:
            raise _unknown(key, [*typing.get_type_hints(DataConfig), *typing.get_type_hints(ExperimentConfig)], where)
        _check_fields(cls, {key: value}, where, partial=True)
    return raw
