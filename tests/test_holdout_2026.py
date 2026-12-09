"""The 2026 replication setup (docs/holdout_2026.md): frozen settings, separate folders, guards and the reading."""

import re
import shutil

import numpy as np
import pandas as pd
import pytest

from sharpee import cli
from sharpee.commands.replication import consistency, per_year, pooled
from sharpee.config import ROOT, load_config, repo_path
from sharpee.config_schema import ConfigError, check_years
from sharpee.data.download import check_end_has_passed
from sharpee.evaluation.rules import replication, span
from sharpee.evaluation.walk_forward import make_fold
from sharpee.pipeline import frozen_dir, refuse_tuning, verify_frozen

FROZEN = ROOT / "configs" / "frozen"
VARIANTS = ("y2026", "y2026_n400")


def _manifest() -> dict:
    return {name: digest for digest, name in
            (line.split() for line in (FROZEN / "SHA256SUMS").read_text().splitlines() if line.strip())}


def test_frozen_settings_match_their_checksums():
    verify_frozen(FROZEN)
    assert set(_manifest()) == {p.name for p in FROZEN.iterdir()} - {"SHA256SUMS"}


def test_a_changed_frozen_file_is_refused(tmp_path):
    shutil.copytree(FROZEN, tmp_path / "frozen")
    f = tmp_path / "frozen" / "best_transformer.json"
    f.write_bytes(f.read_bytes().replace(b'"lr": 0.001', b'"lr": 0.002'))
    with pytest.raises(RuntimeError, match="frozen settings have changed"):
        verify_frozen(tmp_path / "frozen")


def test_preregistration_lists_the_committed_checksums():
    doc = (ROOT / "docs" / "holdout_2026.md").read_text(encoding="utf-8")
    listed = dict(re.findall(r"\| `([\w.]+)` \| `([0-9a-f]{64})` \|", doc))
    assert listed == _manifest()


@pytest.mark.skipif(not (ROOT / "runs" / "best_transformer.json").exists(), reason="sealed runs are local only")
def test_frozen_copy_is_the_sealed_run():
    for name in _manifest():
        assert (FROZEN / name).read_bytes() == (ROOT / "runs" / name).read_bytes()


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_tests_2026_with_the_same_fold_rule(monkeypatch, variant):
    monkeypatch.setenv("SHARPEE_VARIANT", variant)
    cfg = load_config("data", "experiment")
    assert cfg["holdout_years"] == [2026] and cfg["end"] == "2026-12-31"
    fold = make_fold(2026, 2026, cfg["train_start"], cfg["val_years"])
    assert (fold.train, fold.val) == (("2010-01-01", "2023-12-31"), ("2024-01-01", "2025-12-31"))
    assert frozen_dir(cfg) == FROZEN


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_never_writes_where_the_sealed_results_live(monkeypatch, variant):
    monkeypatch.delenv("SHARPEE_VARIANT", raising=False)
    sealed = [load_config("data", "experiment")]
    monkeypatch.setenv("SHARPEE_VARIANT", "n400")
    sealed.append(load_config("data", "experiment"))
    monkeypatch.setenv("SHARPEE_VARIANT", variant)
    cfg = load_config("data", "experiment")
    for key in ("raw_dir", "processed_dir", "runs_dir", "reports_dir"):
        assert all(repo_path(cfg[key]) != repo_path(s[key]) for s in sealed), key
    assert repo_path(cfg["sealed_reports_dir"]) == repo_path(sealed[variant.endswith("n400")]["reports_dir"])


def test_evaluated_years_must_lie_inside_the_data():
    cfg = load_config("data", "experiment")
    check_years(cfg)
    with pytest.raises(ConfigError, match="holdout_years"):
        check_years({**cfg, "holdout_years": [2026]})       # main data ends 2025
    with pytest.raises(ConfigError, match="train_start"):
        check_years({**cfg, "train_start": 2005})


def test_download_waits_until_the_end_date_has_passed():
    with pytest.raises(SystemExit, match="has not closed yet"):
        check_end_has_passed("2026-12-31", today="2026-12-10")
    with pytest.raises(SystemExit):
        check_end_has_passed("2026-12-31", today="2026-12-31")   # the last close is not in yet
    check_end_has_passed("2026-12-31", today="2027-01-01")
    check_end_has_passed("2025-12-31")


def test_tuning_is_refused_only_with_frozen_settings(monkeypatch):
    monkeypatch.delenv("SHARPEE_VARIANT", raising=False)
    refuse_tuning(load_config("data", "experiment"))
    monkeypatch.setenv("SHARPEE_VARIANT", "y2026")
    with pytest.raises(SystemExit, match="tuning is not allowed"):
        refuse_tuning(load_config("data", "experiment"))


@pytest.mark.parametrize("variant", VARIANTS)
def test_reproduce_runs_only_the_holdout(monkeypatch, variant):
    monkeypatch.setenv("SHARPEE_VARIANT", variant)
    steps = cli.reproduce_steps()
    parser = cli.build_parser()
    for argv, skip in steps:
        parser.parse_args(argv)
        assert skip is None and "--tune" not in argv
        if argv[0] in ("baseline", "tabular", "walk-forward", "backtest"):
            assert "--holdout" in argv
    assert steps[0][0][0] == "download" and steps[-1][0] == ["replication"]


@pytest.mark.parametrize("diff, low, expected", [
    (1.5, 0.2, "replicates on 2026"),
    (1.5, 0.0, "same direction as 2020-2025, but not distinguishable from zero on 2026 alone"),
    (0.01, -2.0, "same direction as 2020-2025, but not distinguishable from zero on 2026 alone"),
    (0.0, -2.0, "does not replicate on 2026"),
    (-0.8, -2.5, "does not replicate on 2026"),
])
def test_replication_wording(diff, low, expected):
    assert replication(diff, low, 2026) == expected


def test_preregistration_quotes_the_implemented_wording():
    doc = (ROOT / "docs" / "holdout_2026.md").read_text(encoding="utf-8")
    for diff, low in ((1, 1), (1, -1), (-1, -1)):
        assert f'"{replication(diff, low, 2026)}"' in doc


def test_span():
    assert span([2020, 2021, 2022, 2023]) == "2020-2023" and span([2026]) == "2026"


def _daily(seed=0, start="2024-01-01", days=504):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=days)
    cols = {(s, "net"): rng.normal(m, 0.01, days) for s, m in (("transformer", 0.001), ("gbm", 0.0), ("ou", 0.0))}
    return pd.DataFrame(cols, index=idx)


def test_per_year_and_pooled_agree_with_direct_sharpes():
    d = _daily()
    rec = per_year(d)
    assert list(rec.index) == sorted(set(d.index.year))
    for y, g in d.groupby(d.index.year):
        t, b = g[("transformer", "net")], g[("gbm", "net")]
        sharpe = np.sqrt(252) * (t.mean() / t.std(ddof=1) - b.mean() / b.std(ddof=1))
        assert rec.loc[y, "minus_gbm"] == pytest.approx(sharpe, rel=1e-6)
    p = pooled(d)
    assert p["days"] == len(d) and p["ci_low"] < p["sharpe"] < p["ci_high"]
    assert p["minus_gbm_low"] < p["minus_gbm"] < p["minus_gbm_high"]


def test_consistency_flags_a_changed_snapshot():
    d = _daily()[("ou", "net")]
    same = consistency(d, d.copy())
    assert same["corr"] == pytest.approx(1.0) and not same["flagged"] and same["days"] == len(d)
    noisy = consistency(d, d + np.random.default_rng(1).normal(0, 0.02, len(d)))
    assert noisy["flagged"]
    partial = consistency(d, d.iloc[10:])
    assert (partial["days"], partial["sealed_days"]) == (len(d) - 10, len(d))
