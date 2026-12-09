"""Phase 3 evaluation: backtest every strategy on the test years and apply the pre-registered rules.

    python scripts/run_backtest.py              # 2020-2023, from runs/walkforward/test
    python scripts/run_backtest.py --holdout    # 2024-2025, run once at the very end
    python scripts/run_backtest.py --costs realistic [--holdout]   # spread tiers + borrow fees

Rules, metrics and seed handling follow docs/phase3_protocol.md: each neural
model's seeds are combined with one third of capital in each seed's book, and
the Transformer is the primary candidate. Writes reports/phase3/<period>_*, or
reports/phase3/realistic/<period>_* with --costs realistic, which rescores the
same saved scores under per-stock spread tiers and borrow fees
(docs/realistic_costs.md); nothing is retrained.
"""

import argparse

import numpy as np
import pandas as pd

from sharpee.backtest.engine import run_backtest
from sharpee.backtest.realistic import spread_matrix
from sharpee.config import load_config, repo_path
from sharpee.evaluation.metrics import summarize
from sharpee.evaluation.significance import (daily_sharpe, dsr, paired_sharpe_difference, psr,
                                             stationary_bootstrap_ci)
from sharpee.evaluation.strategies import AMENDMENT, combined, strategy_scores
from sharpee.pipeline import load_panel, runs_dir
from sharpee.training.trials import load_trials

PRIMARY = "transformer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--costs", choices=["flat", "realistic"], default="flat")
    args = ap.parse_args()
    cfg = load_config("data", "experiment")
    runs = runs_dir(cfg)
    period = "holdout" if args.holdout else "test"
    years = cfg["holdout_years"] if args.holdout else cfg["test_years"]
    out = repo_path(cfg["reports_dir"]) / "phase3"
    out.mkdir(parents=True, exist_ok=True)

    panel = load_panel(cfg)
    idx = panel.index_of(f"{years[0]}-01-01", f"{years[-1]}-12-31")
    scores = strategy_scores(panel, runs, period, idx)

    # cost settings as (label, backtest arguments); the rules use the primary label
    if args.costs == "flat":
        cost_key, primary = "cost_bps", cfg["cost_bps"]
        settings = [(c, {"cost_bps": c}) for c in cfg["cost_grid"]]
        cost_text = f"{cfg['cost_bps']:g} bps"
    else:
        rc = cfg["realistic_costs"]
        cost_key, primary = "scenario", rc["primary"]
        spread = spread_matrix(panel, cfg)
        settings = [(name, {"spread": spread * s["spread_mult"], "borrow_rate": s["borrow_rate"]})
                    for name, s in rc["scenarios"].items()]
        s = rc["scenarios"][primary]
        cost_text = f"{primary} costs (spread tiers x{s['spread_mult']:g}, {s['borrow_rate']:.1%} a year borrow)"
        out = out / "realistic"
        out.mkdir(parents=True, exist_ok=True)
    print(f"{period} {panel.dates[idx[0]].date()}..{panel.dates[idx[-1]].date()} ({len(idx)} days): "
          f"{', '.join(scores)}")

    # The original models keep the pre-registered N = 15; the amendment baselines count every trial
    trials = load_trials(runs)
    trials = trials[trials["fold"] == "test_2020"]
    original = trials[~trials["model"].isin(AMENDMENT)]
    bars = {"original": (len(original), float(original["val_sr_daily"].var())),
            "all": (len(trials), float(trials["val_sr_daily"].var()))}
    n_trials = bars["original"][0]

    summary, per_seed, per_year, daily = [], [], [], {}
    for name, seeds in scores.items():
        center = name != "ou"
        for label, kw in settings:
            for delay in (0, 1):
                frames = [run_backtest(panel, idx, s, delay=delay, cap=cfg["cap"], center=center, **kw)
                          for _, s in seeds]
                book = combined(frames)
                summary.append({"strategy": name, cost_key: label, "delay": delay, **summarize(book),
                                "spread_drag": book["spread_cost"].mean() * 252,
                                "borrow_drag": book["borrow_cost"].mean() * 252,
                                "effective_bps": book["spread_cost"].sum() / book["turnover"].sum() * 1e4})
                if label == primary and delay == 0:
                    for (seed, _), f in zip(seeds, frames, strict=True):
                        per_seed.append({"strategy": name, "seed": seed, **summarize(f)})
                    for year, g in book.groupby(book.index.year):
                        per_year.append({"strategy": name, "year": year, **summarize(g)})
                    daily[name] = book

    base = daily["ou"]["net"].to_numpy()
    sig = []
    for name, book in daily.items():
        r = book["net"].to_numpy()
        lo, hi = stationary_bootstrap_ci(r)
        n, v = bars["all"] if name in AMENDMENT else bars["original"]
        row = {"strategy": name, "net_sharpe": daily_sharpe(r) * np.sqrt(252), "ci_low": lo, "ci_high": hi,
               "psr": psr(r), "dsr": dsr(r, n, v), "n_trials": n}
        if name != "ou":
            d, d_lo, d_hi = paired_sharpe_difference(r, base)
            row.update(diff_vs_ou=d, diff_ci_low=d_lo, diff_ci_high=d_hi)
        sig.append(row)
    sig = pd.DataFrame(sig)

    pd.DataFrame(summary).to_csv(out / f"{period}_summary.csv", index=False)
    pd.DataFrame(per_seed).to_csv(out / f"{period}_per_seed.csv", index=False)
    pd.DataFrame(per_year).to_csv(out / f"{period}_per_year.csv", index=False)
    sig.to_csv(out / f"{period}_significance.csv", index=False)
    pd.concat({k: v for k, v in daily.items()}, axis=1).to_parquet(out / f"{period}_daily.parquet")

    view = pd.DataFrame(summary)
    view = view[(view[cost_key] == primary) & (view.delay == 0)].set_index("strategy")
    print(f"\nnet of {cost_text}, seeds combined")
    print(view[["sharpe", "gross_sharpe", "avg_turnover", "effective_bps", "spread_drag", "borrow_drag",
                "max_drawdown", "beta"]].round(3).to_string())
    print("\nsignificance")
    print(sig.set_index("strategy").round(3).to_string())

    if PRIMARY in daily:
        p = sig.set_index("strategy").loc[PRIMARY]
        rule1, rule2 = p["psr"] >= 0.95, p["dsr"] >= 0.95
        rule3 = p["diff_ci_low"] > 0 or p["diff_ci_high"] < 0
        better = p["diff_vs_ou"] > 0
        if rule1 and rule3 and better:
            verdict = "beats OU after costs" + (" and survives multiple testing" if rule2 else "")
        elif rule1:
            verdict = "positive after costs, but not distinguishable from OU"
        elif rule3 and better:
            verdict = "better than OU, but no reliable positive edge"
        else:
            verdict = "no reliable edge after costs"
        lines = [
            f"# Phase 3 verdict ({period}, {years[0]}-{years[-1]})", "",
            f"Primary candidate: Transformer, seeds combined, net of {cost_text}.", "",
            f"- Net Sharpe {p['net_sharpe']:+.2f} (95% CI {p['ci_low']:+.2f} to {p['ci_high']:+.2f})",
            f"- Rule 1, PSR = {p['psr']:.3f} (needs >= 0.95): {'pass' if rule1 else 'fail'}",
            f"- Rule 2, DSR = {p['dsr']:.3f} with N = {n_trials} (needs >= 0.95): {'pass' if rule2 else 'fail'}",
            f"- Rule 3, Sharpe vs OU {p['diff_vs_ou']:+.2f} (95% CI {p['diff_ci_low']:+.2f} to "
            f"{p['diff_ci_high']:+.2f}, must exclude 0): {'pass' if rule3 else 'fail'}", "",
            f"**Verdict: {verdict}.**",
        ]
        (out / f"{period}_verdict.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n" + "\n".join(lines))

    # Amendment rules 4 and 5: does the neural part matter? (docs/phase3_amendment_baselines.md)
    if PRIMARY in daily and AMENDMENT & set(daily):
        prim = daily[PRIMARY]["net"].to_numpy()
        rows = []
        for base_name in [s for s in ("gbm", "ridge") if s in daily]:
            d, d_lo, d_hi = paired_sharpe_difference(prim, daily[base_name]["net"].to_numpy())
            rows.append({"baseline": base_name, "diff": d, "ci_low": d_lo, "ci_high": d_hi})
        comp = pd.DataFrame(rows).set_index("baseline")
        comp.to_csv(out / f"{period}_neural_vs_baselines.csv")
        lines = [f"# Amendment: does the neural part matter? ({period}, {years[0]}-{years[-1]})", "",
                 f"Sharpe(Transformer) minus Sharpe(baseline), net of {cost_text}, paired 95% interval.",
                 ""]
        for rule, base_name, label in [(4, "gbm", "gradient boosting")]:
            if base_name in comp.index:
                c = comp.loc[base_name]
                lines.append(f"- Rule {rule}, vs {label}: {c['diff']:+.2f} (95% CI {c['ci_low']:+.2f} to "
                             f"{c['ci_high']:+.2f}): {'yes' if c['ci_low'] > 0 else 'no'}")
        if "ridge" in comp.index:
            c = comp.loc["ridge"]
            lines.append(f"- Reported, vs ridge: {c['diff']:+.2f} (95% CI {c['ci_low']:+.2f} to "
                         f"{c['ci_high']:+.2f})")
        (out / f"{period}_amendment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n" + "\n".join(lines))
    print(f"\nwrote {out}/{period}_*")


if __name__ == "__main__":
    main()
