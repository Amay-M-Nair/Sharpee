import re
import shutil
from datetime import date
from math import log
from pathlib import Path

import pytest

from sharpee import cli
from sharpee.config import CONFIGS, LAST_OPEN_DATE, ConfigError, load_settings, require_open
from sharpee.ingestion.securities import members

SPEC = (Path(__file__).parents[1] / "docs" / "specification.md").read_text(encoding="utf-8")


@pytest.fixture
def folder(tmp_path):
    return Path(shutil.copytree(CONFIGS, tmp_path / "configs"))


def change(folder, name, old, new):
    path = folder / name
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{old!r} must appear once in {name}"
    path.write_text(text.replace(old, new), encoding="utf-8")


MISTAKES = [
    ("pca.yaml", "window: 252", "windw: 252", "unknown setting 'windw', did you mean 'window'?"),
    ("pca.yaml", "factors: 3", "", "'factors' is missing"),
    ("pca.yaml", "factors: 3", "factors: 3\nfactors: 8", "'factors' appears twice"),
    ("pca.yaml", "window: 252", "window: '252'", "window must be a whole number, not '252'"),
    ("pca.yaml", "window: 252", "window: 252.5", "window must be a whole number"),
    ("pca.yaml", "window: 252", "window: true", "window must be a whole number"),
    ("pca.yaml", "window: 252", "window: 10", "window must be at least 60"),
    ("pca.yaml", "matrix: correlation", "matrix: corelation", "matrix must be one of correlation, covariance"),
    ("pca.yaml", "shrinkage: false", "shrinkage: 0", "shrinkage must be true or false"),
    ("pca.yaml", "window: 252", "window: [252", "pca.yaml:"),
    ("pca.yaml", "window: 252", "window: 600", "pca.yaml and strategies.yaml need more than 660"),
    ("data.yaml", "min_price: 5.0", "min_price: .nan", "min_price must be a number"),
    ("data.yaml", "min_history: 0.98", "min_history: 98", "min_history must be at most 1"),
    ("data.yaml", "first_price_date: 2013-10-01", "first_price_date: 2013", "must be a date like 2016-01-31"),
    ("data.yaml", "first_price_date: 2013-10-01", "first_price_date: 2015-10-01", "days before the first decision"),
    ("data.yaml", "last_date: 2025-12-31", "last_date: 2026-01-02", "2026-01-02 is closed"),
    ("data.yaml", "development_universe.csv", "stocks.csv", "configs/stocks.csv does not exist"),
    ("validation.yaml", "max_move: 0.25", "max_move: 25", "max_move must be at most 1"),
    ("strategies.yaml", "exit_long: -0.50", "exit_long: -2.0", "closer to equilibrium than it enters"),
    ("portfolio.yaml", "stocks: 15", "stocks: 4", "too few to hedge 3 factors"),
    ("portfolio.yaml", "max_weight: 0.10", "max_weight: 0.02", "could never be fully invested"),
    ("portfolio.yaml", "max_gross: 1.0", "max_gross: 2.0", "max_gross must be at most 1"),
    ("costs.yaml", "slippage_bps: 3.0 ", "slippage_bps: -3.0 ", "base: slippage_bps must be at least 0"),
    ("costs.yaml", "late: {delay_days: 1}", "late: {delay: 1}", "scenarios.late: unknown setting 'delay'"),
    ("evaluation.yaml", "gap_days: 60", "gap_days: 30", "information could leak"),
    ("evaluation.yaml", "validate: [2020, 2021]", "validate: [2019, 2021]", "fold 1 must train"),
    ("evaluation.yaml", "test: 2025}", "test: 2026}", "fold 4 must train"),
    ("evaluation.yaml", "seeds: [0, 1, 2]", "seeds: [0, 1, 1]", "the seeds must differ"),
    ("evaluation.yaml", "seeds: [0, 1, 2]", "seeds: []", "seeds must be a list of one or more values"),
    ("gates.yaml", "years: [2016, 2017, ", "years: [", "coverage years must run from the first decision"),
    ("gates.yaml", "min_overlap: 0.95", "min_overlap: 95", "min_overlap must be at most 1"),
    ("gates.yaml", "2017-04-01           # as for Gate 3", "2017-03-01", "companies without older prices can only be"),
    ("gates.yaml", "first_day: 2017-04-01           # as for Gate 3\n  last_day: 2021-12-31",
     "first_day: 2017-04-01\n  last_day: 2022-01-03", "mean_reversion may only use years before the first test"),
]


@pytest.mark.parametrize("name, old, new, message", MISTAKES, ids=[f"{m[0]}-{m[2][:30]}" for m in MISTAKES])
def test_a_planted_mistake_is_refused(folder, name, old, new, message):
    change(folder, name, old, new)
    with pytest.raises(ConfigError) as error:
        load_settings(folder)
    assert message in str(error.value) and name in str(error.value)


def test_every_problem_is_reported_at_once(folder):
    change(folder, "pca.yaml", "factors: 3", "factors: 0")
    change(folder, "portfolio.yaml", "stocks: 15", "stock: 15")
    (folder / "costs.yaml").unlink()
    (folder / "gates.yaml").write_text("# nothing here\n")
    with pytest.raises(ConfigError) as error:
        load_settings(folder)
    for part in ("factors must be at least 1", "unknown setting 'stock'", "'stocks' is missing",
                 "costs.yaml is missing", "gates.yaml is empty"):
        assert part in str(error.value)


def test_2026_is_closed():
    assert require_open(date(2025, 12, 31)) == LAST_OPEN_DATE
    with pytest.raises(ConfigError, match="2026-01-01 is closed.*final test"):
        require_open(date(2026, 1, 1))


def test_settings_cannot_be_changed_while_running():
    with pytest.raises(AttributeError):
        load_settings().pca.window = 504


def test_a_scenario_changes_only_what_it_names():
    costs = load_settings().costs
    assert [costs.scenarios[k].trading_bps for k in ("free", "double", "severe", "late")] == [0, 10, 20, 5]
    assert costs.base.trading_bps == 5
    assert costs.scenarios["late"].borrow_per_year == costs.base.borrow_per_year


def test_the_command_reports_success_and_failure(monkeypatch, capsys):
    assert cli.main(["settings"]) == 0
    assert "All settings are valid" in capsys.readouterr().out

    def broken():
        raise ConfigError("the settings are wrong:\n  - pca.yaml: example")
    monkeypatch.setattr(cli, "load_settings", broken)
    assert cli.main(["settings"]) == 1
    assert "pca.yaml: example" in capsys.readouterr().err


def row(start: str) -> str:
    return re.search(rf"^\| {re.escape(start)} \|.*$", SPEC, re.M)[0]


def test_periods_match_the_specification():
    evaluation = load_settings().evaluation
    rows = {str(i): fold for i, fold in enumerate(evaluation.folds, 1)}
    rows["**Final test, once**"] = evaluation.final_test
    for label, fold in rows.items():
        line = re.search(rf"^\| {re.escape(label)}(?: \(.*?\))? \|.*$", SPEC, re.M)[0].replace("*", "")
        assert f"| {fold.train[0]}–{fold.train[1]} | {fold.validate[0]}–{fold.validate[1]} | {fold.test} |" in line
    assert f"The last {evaluation.gap_days} trading days" in SPEC


def test_parameters_match_the_specification():
    s = load_settings()
    assert f"{s.pca.window} trading days, with {s.pca.factors} factors" in row("PCA lookback")
    assert f"fitted on {s.strategies.ou.window} days" in row("Statistical baseline")
    assert f"{s.portfolio.stocks} stocks, at most {s.portfolio.max_weight:.0%} each" in row("Portfolio size")
    assert s.data.benchmark in row("Benchmark")
    assert f"The {s.data.universe_size} most traded S&P 500 members" in row("**Stocks**")
    assert f"at least {s.data.min_history:.0%} of the days" in SPEC and f"closed above ${s.data.min_price:.0f}" in SPEC
    assert f"over the last {s.data.dollar_volume_days} days" in SPEC
    places, most = s.portfolio.stocks, s.portfolio.max_weight
    assert f"At most {places} of those" in SPEC and f"1/{places} each" in SPEC
    assert f"at most {most:.0%} are in one company" in SPEC
    assert f"To balance {s.pca.factors} factors and both sides, the hedge takes {s.pca.factors + 1} stocks" in SPEC
    assert f"from {most:.0%} long to {most:.0%} short, is ${2 * most * s.costs.book_size:,.0f}" in SPEC
    ou = s.strategies.ou
    assert f"the residuals of the last {ou.window} trading days" in SPEC
    assert f"above {ou.min_speed}, which is a half-life below about {252 * log(2) / ou.min_speed:.0f} days" in SPEC
    assert f"| Below −{ou.entry} | Long |" in SPEC and f"| Above {ou.entry} | Short |" in SPEC
    assert f"| From −{ou.entry} to −{-ou.exit_long:.2f} | Long, if it was long before |" in SPEC
    assert f"| From {ou.exit_short} to {ou.entry} | Short, if it was short before |" in SPEC


def test_pass_marks_match_the_specification():
    s = load_settings()
    g = s.gates
    years = g.coverage.years
    gate1 = re.search(r"^\| 1 \| Can free.*$", SPEC, re.M)[0]
    assert f"At least {g.coverage.min_share:.0%}" in gate1 and f"from {years[0]} to {years[-1]}" in gate1
    names = members().groupby("security")["company"].last()
    assert all(f"{names[security]} ({day.day} {day:%B %Y})" in SPEC for security, day in g.coverage.failed.items())
    assert f"Both use {g.factors.first_day:%B %Y} to {g.factors.last_day:%B %Y} only" in SPEC
    assert (g.factors.first_day, g.factors.last_day) == (g.mean_reversion.first_day, g.mean_reversion.last_day)
    assert f"overlap of at least {g.factors.min_overlap}" in SPEC
    assert f"SPY below {g.factors.max_market_correlation:.2f}" in SPEC
    assert f"than in {g.mean_reversion.noise_quantile:.0%} of noise runs" in SPEC
    tests, window = s.evaluation, s.strategies.ou.window
    assert f"There are {tests.noise_runs} [noise runs]" in SPEC and f"their `b` {window} trading days later" in SPEC
    assert f"drawing blocks of {tests.bootstrap_block_days} days, {tests.bootstrap_samples:,} times" in SPEC
    assert f"{s.evaluation.random_books} random-signal books" in SPEC and g.engine.max_standard_errors == 2
    first, last = s.evaluation.folds[0].validate
    assert f"**The first result of OU (5.5)** uses all days of {first} and {last}" in SPEC
    assert f"{g.paper.days_in_a_row} trading days in a row" in SPEC
    low, high = g.paper.turnover_range
    assert f"the middle {high - low:.0%}" in SPEC
    assert f"Deflated Sharpe Ratio of at least {g.conclusion.min_deflated_sharpe}" in SPEC


def test_costs_match_the_specification():
    costs = load_settings().costs
    for name, level in {"base": costs.base, **costs.scenarios}.items():
        cells = [c.strip() for c in row(f"`{name}`").split("|")[2:-1]]
        assert cells == [f"{level.trading_bps:g} bps", f"{level.borrow_per_year:.1%}", str(level.delay_days)]
