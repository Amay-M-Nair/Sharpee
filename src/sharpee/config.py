"""Load the settings in configs/ and check every value. Anything wrong stops the program.

    settings = load_settings()
    settings.pca.window

Each file is one dataclass below. A field without a value in the file, a name that does not exist, a wrong type and a
value outside its limits are all errors. There are no hidden defaults: what the files say is what runs.
"""

import types
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import date
from difflib import get_close_matches
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

# 2026 is the final test and is opened once, in 7.5. This is code and not a setting on purpose: opening it takes a
# visible change here, not an edit in a settings file.
LAST_OPEN_DATE = date(2025, 12, 31)


class ConfigError(ValueError):
    """The settings are wrong. The message lists every problem found."""


def limits(low=None, high=None, above=None, choices=None):
    """Allowed values of a field: low <= value <= high, value > above, or one of choices."""
    return field(metadata={"low": low, "high": high, "above": above, "choices": choices})


@dataclass(frozen=True)
class Data:
    first_price_date: date
    first_decision_date: date
    last_date: date
    benchmark: str
    development_universe: str
    universe_size: int = limits(low=20, high=500)
    min_price: float = limits(low=0)
    min_history: float = limits(above=0, high=1)
    dollar_volume_days: int = limits(low=1, high=252)


@dataclass(frozen=True)
class Pca:
    window: int = limits(low=60, high=1260)
    factors: int = limits(low=1, high=50)
    matrix: str = limits(choices=("correlation", "covariance"))
    shrinkage: bool = limits()


@dataclass(frozen=True)
class Ou:
    window: int = limits(low=20, high=252)
    entry: float = limits(above=0, high=5)
    exit_long: float = limits(low=-5, high=5)
    exit_short: float = limits(low=-5, high=5)
    min_speed: float = limits(low=0)


@dataclass(frozen=True)
class Strategies:
    ou: Ou


@dataclass(frozen=True)
class Portfolio:
    stocks: int = limits(low=2, high=500)
    max_weight: float = limits(above=0, high=1)
    max_gross: float = limits(above=0, high=1)


@dataclass(frozen=True)
class CostLevels:
    commission_bps: float = limits(low=0, high=100)
    spread_bps: float = limits(low=0, high=100)
    slippage_bps: float = limits(low=0, high=100)
    impact_bps: float = limits(low=0, high=100)
    borrow_per_year: float = limits(low=0, high=1)
    financing_per_year: float = limits(low=0, high=1)
    delay_days: int = limits(low=0, high=5)

    @property
    def trading_bps(self) -> float:
        """Cost of each dollar traded, all parts together."""
        return self.commission_bps + self.spread_bps + self.slippage_bps + self.impact_bps


@dataclass(frozen=True)
class Costs:
    book_size: float = limits(above=0)
    base: CostLevels = limits()
    scenarios: dict[str, CostLevels] = limits()


@dataclass(frozen=True)
class Fold:
    train: tuple[int, int]
    validate: tuple[int, int]
    test: int


@dataclass(frozen=True)
class Evaluation:
    gap_days: int = limits(low=1, high=252)
    folds: tuple[Fold, ...] = limits()
    final_test: Fold = limits()
    seeds: tuple[int, ...] = limits()
    max_settings_tried: int = limits(low=1, high=100)
    random_books: int = limits(low=30)
    noise_runs: int = limits(low=100)
    bootstrap_block_days: int = limits(low=1, high=252)
    bootstrap_samples: int = limits(low=1000)
    confidence: float = limits(low=0.5, high=0.999)


@dataclass(frozen=True)
class CoverageGate:
    min_share: float = limits(above=0, high=1)
    years: tuple[int, ...] = limits()
    failed: dict[str, date] = limits()


@dataclass(frozen=True)
class FactorGate:
    first_year: int
    last_year: int
    min_overlap: float = limits(low=0, high=1)
    max_market_correlation: float = limits(above=0, high=1)


@dataclass(frozen=True)
class MeanReversionGate:
    first_year: int
    last_year: int
    noise_quantile: float = limits(low=0.5, high=1)
    min_signal: float = limits(low=0)


@dataclass(frozen=True)
class EngineGate:
    max_standard_errors: float = limits(above=0, high=5)


@dataclass(frozen=True)
class NetworkGate:
    min_sharpe: float = limits(low=0)


@dataclass(frozen=True)
class PaperGate:
    days_in_a_row: int = limits(low=1)
    turnover_range: tuple[float, float] = limits()


@dataclass(frozen=True)
class Conclusion:
    min_deflated_sharpe: float = limits(low=0.5, high=1)


@dataclass(frozen=True)
class Gates:
    coverage: CoverageGate
    factors: FactorGate
    mean_reversion: MeanReversionGate
    engine: EngineGate
    networks: NetworkGate
    paper: PaperGate
    conclusion: Conclusion


@dataclass(frozen=True)
class Settings:
    """One attribute per file in configs/."""

    data: Data
    pca: Pca
    strategies: Strategies
    portfolio: Portfolio
    costs: Costs
    evaluation: Evaluation
    gates: Gates


# ---------------------------------------------------------------- reading


class _Loader(yaml.SafeLoader):
    """YAML keeps the last of two equal names without a word. Here that is an error."""


def _mapping(loader, node):
    seen = set()
    for key, _ in node.value:
        if key.value in seen:
            raise ConfigError(f"line {key.start_mark.line + 1}: '{key.value}' appears twice")
        seen.add(key.value)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=True)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)

NAMES = {int: "a whole number", float: "a number", bool: "true or false", str: "text", date: "a date like 2016-01-31"}


def _convert(kind, value, where: str, problems: list[str]):
    """value as `kind`, or None after adding to problems."""
    if is_dataclass(kind):
        return _build(kind, value, where, problems)
    if get_origin(kind) is dict:
        if not isinstance(value, dict):
            problems.append(f"{where} must be a group of settings, not {value!r}")
            return None
        return {str(k): _convert(get_args(kind)[1], v, f"{where}.{k}", problems) for k, v in value.items()}
    if get_origin(kind) is tuple:
        args = get_args(kind)
        size = None if args[-1] is Ellipsis else len(args)
        if not isinstance(value, list) or not value or (size and len(value) != size):
            problems.append(f"{where} must be a list of {size or 'one or more'} values, not {value!r}")
            return None
        return tuple(_convert(args[0], v, f"{where}[{i + 1}]", problems) for i, v in enumerate(value))
    good = type(value) is kind or (kind is float and type(value) is int)
    if not good or (kind is float and not np.isfinite(value)):
        problems.append(f"{where} must be {NAMES[kind]}, not {value!r}")
        return None
    return float(value) if kind is float else value


def _outside(value, rule: types.MappingProxyType) -> str | None:
    if rule.get("choices") and value not in rule["choices"]:
        return f"must be one of {', '.join(rule['choices'])}"
    if rule.get("low") is not None and value < rule["low"]:
        return f"must be at least {rule['low']}"
    if rule.get("above") is not None and value <= rule["above"]:
        return f"must be more than {rule['above']}"
    if rule.get("high") is not None and value > rule["high"]:
        return f"must be at most {rule['high']}"
    return None


def _build(cls, raw, where: str, problems: list[str]):
    if not isinstance(raw, dict):
        problems.append(f"{where} must be a group of settings, not {raw!r}")
        return None
    before, kinds, values = len(problems), get_type_hints(cls), {}
    for name in raw:
        if name not in kinds:
            near = get_close_matches(str(name), kinds, n=1)
            problems.append(f"{where}: unknown setting '{name}'" + (f", did you mean '{near[0]}'?" if near else ""))
    for f in fields(cls):
        if f.name not in raw:
            problems.append(f"{where}: '{f.name}' is missing")
            continue
        value = _convert(kinds[f.name], raw[f.name], f"{where}: {f.name}", problems)
        if value is not None and (rule := _outside(value, f.metadata)):
            problems.append(f"{where}: {f.name} {rule}, not {raw[f.name]}")
        values[f.name] = value
    return cls(**values) if len(problems) == before else None


def _read(folder: Path, name: str, problems: list[str]):
    path = folder / f"{name}.yaml"
    if not path.exists():
        problems.append(f"{path.name} is missing from {folder}")
        return None
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    except (yaml.YAMLError, ConfigError) as error:
        problems.append(f"{path.name}: {error}")
        return None


def _fill_scenarios(raw):
    """A cost scenario names only what it changes; the rest comes from base."""
    if isinstance(raw, dict) and isinstance(raw.get("base"), dict) and isinstance(raw.get("scenarios"), dict):
        filled = {k: {**raw["base"], **v} if isinstance(v, dict) else v for k, v in raw["scenarios"].items()}
        return {**raw, "scenarios": filled}
    return raw


# ---------------------------------------------------------------- rules that involve more than one setting


def trading_days(start: date, end: date) -> int:
    """About how many sessions lie in [start, end). Exact calendars come with the data, in 2.2."""
    return int(np.busday_count(start, end) * 252 / 261)


def _fold_problems(fold: Fold, name: str) -> list[str]:
    (a, b), (c, d) = fold.train, fold.validate
    if not (a <= b and b + 1 == c and c <= d and d + 1 == fold.test):
        return [f"evaluation.yaml: {name} must train, validate and test on years that follow each other"]
    return []


def problems_between(s: Settings) -> list[str]:
    found = []

    def need(ok: bool, message: str):
        if not ok:
            found.append(message)

    d, e = s.data, s.evaluation
    need(d.first_price_date < d.first_decision_date < d.last_date, "data.yaml: the three dates must be in order")
    need(d.last_date <= LAST_OPEN_DATE, f"data.yaml: last_date {d.last_date} is closed. {closed_reason()}")
    warm_up = s.pca.window + s.strategies.ou.window
    have = trading_days(d.first_price_date, d.first_decision_date)
    need(have > warm_up, f"data.yaml: first_price_date leaves about {have} days before the first decision, "
                         f"but pca.yaml and strategies.yaml need more than {warm_up}")
    need((ROOT / d.development_universe).is_file(), f"data.yaml: {d.development_universe} does not exist")
    need(s.pca.factors < s.portfolio.stocks - 1,
         f"portfolio.yaml: {s.portfolio.stocks} stocks are too few to hedge {s.pca.factors} factors and stay balanced")
    need(s.portfolio.stocks <= d.universe_size, "portfolio.yaml: stocks is larger than universe_size in data.yaml")
    need(s.portfolio.stocks * s.portfolio.max_weight >= s.portfolio.max_gross,
         "portfolio.yaml: stocks x max_weight is below max_gross, so the book could never be fully invested")
    ou = s.strategies.ou
    need(-ou.entry < ou.exit_long and ou.exit_short < ou.entry, "strategies.yaml: ou must leave a trade closer to "
                                                                "equilibrium than it enters")
    need(e.gap_days >= ou.window, f"evaluation.yaml: gap_days {e.gap_days} is shorter than the longest input, "
                                  f"{ou.window} days, so information could leak between periods")
    for i, fold in enumerate(e.folds, 1):
        found.extend(_fold_problems(fold, f"fold {i}"))
    found.extend(_fold_problems(e.final_test, "final_test"))
    tests = [f.test for f in e.folds]
    need(tests == list(range(tests[0], tests[0] + len(tests))), "evaluation.yaml: test years must follow each other")
    need(e.folds[0].train[0] == d.first_decision_date.year,
         "evaluation.yaml: fold 1 must start training in the year of first_decision_date")
    need(max(tests) <= LAST_OPEN_DATE.year < e.final_test.test,
         "evaluation.yaml: only final_test may use a year that is still closed")
    need(len(set(e.seeds)) == len(e.seeds), "evaluation.yaml: the seeds must differ")
    g = s.gates
    need(g.coverage.years == tuple(range(d.first_decision_date.year, tests[-1] + 1)),
         "gates.yaml: coverage years must run from the first decision to the last test year")
    for name in ("factors", "mean_reversion"):
        gate = getattr(g, name)
        need(gate.first_year <= gate.last_year < tests[0],
             f"gates.yaml: {name} may only use years before the first test")
    low, high = g.paper.turnover_range
    need(0 <= low < high <= 1, "gates.yaml: turnover_range must be two shares in order")
    return found


# ---------------------------------------------------------------- public


def closed_reason() -> str:
    return f"Nothing after {LAST_OPEN_DATE} may be used until the final test in 7.5"


def require_open(day: date) -> date:
    """Every download and every loader calls this with its last date. It refuses the sealed final test."""
    if day > LAST_OPEN_DATE:
        raise ConfigError(f"{day} is closed. {closed_reason()}")
    return day


def load_settings(folder: Path = CONFIGS) -> Settings:
    problems: list[str] = []
    parts = {}
    for f in fields(Settings):
        raw = _read(folder, f.name, problems)
        if raw is None:
            if not any(p.startswith(f"{f.name}.yaml") for p in problems):
                problems.append(f"{f.name}.yaml is empty")
            continue
        parts[f.name] = _build(f.type, _fill_scenarios(raw) if f.name == "costs" else raw, f"{f.name}.yaml", problems)
    if not problems:
        settings = Settings(**parts)
        problems = problems_between(settings)
    if problems:
        raise ConfigError("the settings are wrong:\n" + "\n".join(f"  - {p}" for p in problems))
    return settings

