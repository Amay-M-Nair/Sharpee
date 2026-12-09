"""Load processed market data and the residual panel, rebuilding the panel cache when stale."""

import hashlib
from pathlib import Path

from .config import repo_path
from .data.preprocess import MarketData, eligibility
from .features.pca_residuals import ResidualPanel, build_panel


def eligibility_from_config(md: MarketData, cfg: dict):
    return eligibility(md, cfg["universe_size"], cfg["min_price"], cfg["history_days"],
                       cfg["dollar_volume_window"], cfg["min_history_frac"])


def panel_from_market(md: MarketData, cfg: dict) -> ResidualPanel:
    return build_panel(md, eligibility_from_config(md, cfg), cfg["n_factors"], cfg["pca_window"],
                       cfg["max_lookback"], cfg["universe_size"])


def load_panel(cfg: dict, rebuild: bool = False) -> ResidualPanel:
    processed = repo_path(cfg["processed_dir"])
    if not (processed / "close.parquet").exists():
        raise FileNotFoundError(f"{processed} is empty; run scripts/download_data.py first")
    cache = processed / (f"panel_N{cfg['universe_size']}_K{cfg['n_factors']}"
                         f"_W{cfg['pca_window']}_L{cfg['max_lookback']}.npz")
    stale = not cache.exists() or cache.stat().st_mtime < (processed / "close.parquet").stat().st_mtime
    if rebuild or stale:
        panel = panel_from_market(MarketData.load(processed), cfg)
        panel.save(cache)
        return panel
    return ResidualPanel.load(cache)


def runs_dir(cfg: dict) -> Path:
    d = repo_path(cfg.get("runs_dir", "runs"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def frozen_dir(cfg: dict) -> Path:
    """Where the frozen settings (best_<model>.json) and the trial log are read from.

    Normally the run's own folder. A replication variant sets `frozen_dir` to the committed copy of the
    sealed run's settings (configs/frozen), so it reuses them exactly and never tunes anything itself.
    """
    d = repo_path(cfg.get("frozen_dir") or cfg.get("runs_dir", "runs"))
    verify_frozen(d)
    return d


def verify_frozen(d: Path):
    """If d holds a SHA256SUMS manifest, every file it lists must match it byte for byte."""
    manifest = d / "SHA256SUMS"
    if not manifest.exists():
        return
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        f = d / name.lstrip("*")
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"{f} does not match {manifest}: the frozen settings have changed")


def refuse_tuning(cfg: dict):
    """Tuning writes new settings and trials; a variant that reuses frozen settings must never do that."""
    if cfg.get("frozen_dir"):
        raise SystemExit(f"this variant reuses the frozen settings in {cfg['frozen_dir']}; tuning is not allowed")
