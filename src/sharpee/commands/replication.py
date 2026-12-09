"""The replication report for a fresh holdout year (docs/holdout_2026.md).

    sharpee --variant y2026 replication        # 150 stocks, the primary reading
    sharpee --variant y2026_n400 replication   # 400 stocks, secondary

Run after `backtest --holdout` (flat costs, then `--costs realistic`) in the same
variant. Reads that variant's holdout results and the sealed 2020-2025 results in
`sealed_reports_dir`, and writes <reports_dir>/replication.md and replication.csv:

- the primary reading: rule 4 (Transformer minus gradient boosting, 5 bps) on the
  fresh year, worded by evaluation.rules.replication;
- rules 1-3 on the fresh year, the same rule under realistic costs, and the
  Transformer's per-year record against gradient boosting and OU since 2020;
- 2024 to the fresh year pooled, descriptive only, since 2024-2025 was already seen;
- a data check: OU, which has no trained parameters, recomputed on the fresh
  snapshot over 2020-2025 and compared day by day with the sealed OU returns.

Nothing here changes a sealed result.
"""

import json

import numpy as np
import pandas as pd

from ..backtest.engine import run_backtest
from ..config import load_config, repo_path
from ..evaluation.rules import BASELINE_LABELS, RULE4_BASELINE, judge, replication
from ..evaluation.significance import daily_sharpe, paired_sharpe_difference, psr, stationary_bootstrap_ci
from ..pipeline import frozen_dir, load_panel
from ..strategies.ou_strategy import ou_positions

PRIMARY = "transformer"
CONSISTENCY_FLAG = 0.9   # pre-registered: a daily OU correlation below this is flagged as a material data change


def annual_sharpe(r) -> float:
    return daily_sharpe(np.asarray(r)) * np.sqrt(252)


def per_year(daily: pd.DataFrame, primary: str = PRIMARY, others=("gbm", "ou")) -> pd.DataFrame:
    """Each calendar year's net Sharpe of the primary, and its point difference against each other strategy."""
    rows = []
    for year, g in daily.groupby(daily.index.year):
        row = {"year": int(year), "days": len(g), primary: annual_sharpe(g[(primary, "net")])}
        for o in others:
            row[f"minus_{o}"] = row[primary] - annual_sharpe(g[(o, "net")])
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


def pooled(daily: pd.DataFrame, primary: str = PRIMARY, others=("gbm", "ou")) -> dict:
    """Sharpe, interval and PSR of the primary over the whole frame, and paired differences against others."""
    r = daily[(primary, "net")].to_numpy()
    lo, hi = stationary_bootstrap_ci(r)
    out = {"days": len(r), "sharpe": annual_sharpe(r), "ci_low": lo, "ci_high": hi, "psr": psr(r)}
    for o in others:
        d, d_lo, d_hi = paired_sharpe_difference(r, daily[(o, "net")].to_numpy())
        out[f"minus_{o}"], out[f"minus_{o}_low"], out[f"minus_{o}_high"] = d, d_lo, d_hi
    return out


def consistency(sealed: pd.Series, fresh: pd.Series) -> dict:
    """Day-by-day agreement of two daily return series on the dates they share."""
    both = pd.concat({"sealed": sealed, "fresh": fresh}, axis=1, join="inner").dropna()
    corr = float(both["sealed"].corr(both["fresh"])) if len(both) > 1 else float("nan")
    return {"days": len(both), "sealed_days": len(sealed), "corr": corr,
            "sealed_sharpe": annual_sharpe(both["sealed"]), "fresh_sharpe": annual_sharpe(both["fresh"]),
            "flagged": bool(not corr >= CONSISTENCY_FLAG)}


def _ci(d: float, lo: float, hi: float) -> str:
    return f"{d:+.2f} (95% CI {lo:+.2f} to {hi:+.2f})"


def run(args):
    cfg = load_config("data", "experiment")
    if not (cfg.get("frozen_dir") and cfg.get("sealed_reports_dir")):
        raise SystemExit("replication runs in a replication variant (frozen_dir and sealed_reports_dir set), "
                         "e.g. sharpee --variant y2026 replication")
    frozen = frozen_dir(cfg)  # raises if the frozen settings no longer match their checksums
    year = cfg["holdout_years"][-1]
    new = repo_path(cfg["reports_dir"]) / "phase3"
    sealed = repo_path(cfg["sealed_reports_dir"]) / "phase3"
    if not (new / "holdout_daily.parquet").exists():
        raise SystemExit(f"no {cfg['reports_dir']}/phase3/holdout_daily.parquet: run `backtest --holdout` "
                         f"in this variant first")

    fresh = pd.read_parquet(new / "holdout_daily.parquet")
    sealed_daily = {p: pd.read_parquet(sealed / f"{p}_daily.parquet") for p in ("test", "holdout")}
    if fresh.index.min() <= sealed_daily["holdout"].index.max():
        raise SystemExit(f"the fresh results start {fresh.index.min().date()}, inside the sealed period; "
                         f"holdout_years must come after {sealed_daily['holdout'].index.max().year}")
    label = BASELINE_LABELS[RULE4_BASELINE]

    comp = pd.read_csv(new / "holdout_neural_vs_baselines.csv", index_col="baseline")
    c = comp.loc[RULE4_BASELINE]
    reading = replication(c["diff"], c["ci_low"], year)

    sig = pd.read_csv(new / "holdout_significance.csv", index_col="strategy").loc[PRIMARY]
    verdict = judge(sig["psr"], sig["dsr"], sig["diff_vs_ou"], sig["diff_ci_low"], sig["diff_ci_high"])

    realistic = new / "realistic" / "holdout_neural_vs_baselines.csv"
    real = None
    if realistic.exists():
        rc = pd.read_csv(realistic, index_col="baseline").loc[RULE4_BASELINE]
        real = (rc, replication(rc["diff"], rc["ci_low"], year))

    cols = [(s, "net") for s in (PRIMARY, "gbm", "ou")]
    record = per_year(pd.concat([sealed_daily["test"][cols], sealed_daily["holdout"][cols], fresh[cols]]))
    pool = pooled(pd.concat([sealed_daily["holdout"][cols], fresh[cols]]))

    # OU has no trained parameters, so on the sealed years any difference is the data snapshot's
    params = json.loads((frozen / "best_ou.json").read_text())["params"]
    panel = load_panel(cfg)
    pos = ou_positions(panel, np.arange(len(panel.dates)), **params)
    checks = {}
    for p, d in sealed_daily.items():
        idx = panel.index_of(str(d.index[0].date()), str(d.index[-1].date()))
        f = run_backtest(panel, idx, pos[idx], cost_bps=cfg["cost_bps"], cap=cfg["cap"], center=False)
        checks[p] = consistency(d[("ou", "net")], f["net"])

    n = cfg["universe_size"]
    lines = [f"# Replication on {year} ({n} stocks)", "",
             f"Pre-registered in [docs/holdout_{year}.md](../../docs/holdout_{year}.md). Frozen settings: "
             f"`{cfg['frozen_dir']}`, checked against its SHA256SUMS. Sealed results compared with: "
             f"`{cfg['sealed_reports_dir']}/phase3`.", "",
             f"## Primary: rule 4 on {year}, net of {cfg['cost_bps']:g} bps", "",
             f"- Sharpe(Transformer) minus Sharpe({label}): {_ci(c['diff'], c['ci_low'], c['ci_high'])}", "",
             f"**Reading: {reading}.**", "",
             "## Secondary", "",
             f"- Rules 1-3 on {year}: net Sharpe {_ci(sig['net_sharpe'], sig['ci_low'], sig['ci_high'])}, "
             f"PSR {sig['psr']:.3f}, DSR {sig['dsr']:.3f}, vs OU "
             f"{_ci(sig['diff_vs_ou'], sig['diff_ci_low'], sig['diff_ci_high'])}. Verdict: {verdict.text}."]
    if real is not None:
        rc, rtext = real
        lines.append(f"- Rule 4 under realistic costs: {_ci(rc['diff'], rc['ci_low'], rc['ci_high'])}; {rtext}.")
    else:
        lines.append("- Rule 4 under realistic costs: not run yet (`backtest --holdout --costs realistic`).")
    lines += ["", f"### Per-year record, net of {cfg['cost_bps']:g} bps (point estimates)", "",
              "| Year | Days | Transformer | minus gradient boosting | minus OU |", "|---|---|---|---|---|"]
    for y, r in record.iterrows():
        lines.append(f"| {y}{' (fresh)' if y == year else ''} | {r['days']:.0f} | {r[PRIMARY]:+.2f} | "
                     f"{r['minus_gbm']:+.2f} | {r['minus_ou']:+.2f} |")
    ahead = int((record["minus_gbm"] > 0).sum())
    lines += ["", f"The Transformer is ahead of {label} in {ahead} of {len(record)} years.", "",
              f"### 2024-{year} pooled (descriptive: 2024-2025 was already seen)", "",
              f"- Transformer: Sharpe {_ci(pool['sharpe'], pool['ci_low'], pool['ci_high'])}, PSR {pool['psr']:.3f}",
              f"- minus {label}: {_ci(pool['minus_gbm'], pool['minus_gbm_low'], pool['minus_gbm_high'])}",
              f"- minus OU: {_ci(pool['minus_ou'], pool['minus_ou_low'], pool['minus_ou_high'])}", "",
              "### Data check: OU on the fresh snapshot vs the sealed one", "",
              "| Sealed period | Days matched | Daily correlation | Sealed Sharpe | Fresh Sharpe | Flag |",
              "|---|---|---|---|---|---|"]
    for p, k in checks.items():
        lines.append(f"| {p} | {k['days']} of {k['sealed_days']} | {k['corr']:.3f} | {k['sealed_sharpe']:+.2f} | "
                     f"{k['fresh_sharpe']:+.2f} | {'material change' if k['flagged'] else 'ok'} |")
    lines += ["", f"A daily correlation below {CONSISTENCY_FLAG} is flagged as a material data change, as "
              "pre-registered. It is disclosed, and it changes no reading above.", ""]
    text = "\n".join(lines)

    out = repo_path(cfg["reports_dir"])
    (out / "replication.md").write_text(text, encoding="utf-8")
    table = record.reset_index().assign(kind="per_year")
    extra = pd.DataFrame([{"kind": "pooled", **pool}, *({"kind": f"consistency_{p}", **k} for p, k in checks.items())])
    pd.concat([table, extra], ignore_index=True).to_csv(out / "replication.csv", index=False)
    print(text, end="")
    print(f"\nwrote {out}/replication.md and replication.csv")
