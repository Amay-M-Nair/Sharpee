"""The pre-registered pass/fail rules and the verdict documents they produce.

Rules 1-3 come from docs/phase3_protocol.md and judge the primary candidate
(the Transformer, seeds combined) on its daily net returns:

    1. PSR >= 0.95                         a positive Sharpe after costs
    2. DSR >= 0.95                         the same, allowing for every configuration tried
    3. paired 95% interval vs OU excludes 0

Rule 4 comes from docs/phase3_amendment_baselines.md: the paired interval of
Transformer minus gradient boosting must lie above 0. Ridge is reported
alongside without a rule.

The replication reading comes from docs/holdout_2026.md: rule 4 on one fresh
year, read in three ways because one year has little power (see that file).

The thresholds and the wording are part of the pre-registration, so they live
here, in one tested place, rather than inside a script.
"""

from dataclasses import dataclass

PSR_BAR = 0.95
DSR_BAR = 0.95
RULE4_BASELINE = "gbm"
BASELINE_LABELS = {"gbm": "gradient boosting", "ridge": "ridge"}


def excludes_zero(low: float, high: float) -> bool:
    """A two-sided interval rules out zero only when it lies strictly on one side of it."""
    return bool(low > 0 or high < 0)


def beats_baseline(ci_low: float) -> bool:
    """Rule 4: the paired interval of primary minus baseline lies strictly above zero."""
    return bool(ci_low > 0)


@dataclass(frozen=True)
class Verdict:
    rule1: bool            # PSR >= PSR_BAR
    rule2: bool            # DSR >= DSR_BAR
    rule3: bool            # paired interval vs OU excludes zero
    better_than_ou: bool   # point estimate of the difference is above zero

    @property
    def text(self) -> str:
        if self.rule1 and self.rule3 and self.better_than_ou:
            return "beats OU after costs" + (" and survives multiple testing" if self.rule2 else "")
        if self.rule1:
            return "positive after costs, but not distinguishable from OU"
        if self.rule3 and self.better_than_ou:
            return "better than OU, but no reliable positive edge"
        return "no reliable edge after costs"


def judge(psr: float, dsr: float, diff_vs_ou: float, diff_ci_low: float, diff_ci_high: float) -> Verdict:
    return Verdict(rule1=bool(psr >= PSR_BAR), rule2=bool(dsr >= DSR_BAR),
                   rule3=excludes_zero(diff_ci_low, diff_ci_high), better_than_ou=bool(diff_vs_ou > 0))


def describe_costs(cfg: dict, costs: str) -> str:
    """How the verdict documents name the cost model: 'flat' or 'realistic' (the primary scenario)."""
    if costs == "flat":
        return f"{cfg['cost_bps']:g} bps"
    rc = cfg["realistic_costs"]
    s = rc["scenarios"][rc["primary"]]
    return f"{rc['primary']} costs (spread tiers x{s['spread_mult']:g}, {s['borrow_rate']:.1%} a year borrow)"


def span(years) -> str:
    """'2020-2023' for a range, '2026' for a single year."""
    return f"{years[0]}" if years[0] == years[-1] else f"{years[0]}-{years[-1]}"


def _mark(passed: bool) -> str:
    return "pass" if passed else "fail"


def verdict_markdown(p, period: str, years, cost_text: str, n_trials: int) -> str:
    """The <period>_verdict.md document. p: the primary's significance row (net_sharpe, ci_low, ci_high,
    psr, dsr, diff_vs_ou, diff_ci_low, diff_ci_high)."""
    v = judge(p["psr"], p["dsr"], p["diff_vs_ou"], p["diff_ci_low"], p["diff_ci_high"])
    lines = [
        f"# Phase 3 verdict ({period}, {span(years)})", "",
        f"Primary candidate: Transformer, seeds combined, net of {cost_text}.", "",
        f"- Net Sharpe {p['net_sharpe']:+.2f} (95% CI {p['ci_low']:+.2f} to {p['ci_high']:+.2f})",
        f"- Rule 1, PSR = {p['psr']:.3f} (needs >= {PSR_BAR}): {_mark(v.rule1)}",
        f"- Rule 2, DSR = {p['dsr']:.3f} with N = {n_trials} (needs >= {DSR_BAR}): {_mark(v.rule2)}",
        f"- Rule 3, Sharpe vs OU {p['diff_vs_ou']:+.2f} (95% CI {p['diff_ci_low']:+.2f} to "
        f"{p['diff_ci_high']:+.2f}, must exclude 0): {_mark(v.rule3)}", "",
        f"**Verdict: {v.text}.**",
    ]
    return "\n".join(lines) + "\n"


def amendment_markdown(comp, period: str, years, cost_text: str) -> str:
    """The <period>_amendment.md document. comp: DataFrame indexed by baseline with diff, ci_low, ci_high."""
    lines = [f"# Amendment: does the neural part matter? ({period}, {span(years)})", "",
             f"Sharpe(Transformer) minus Sharpe(baseline), net of {cost_text}, paired 95% interval.", ""]
    if RULE4_BASELINE in comp.index:
        c = comp.loc[RULE4_BASELINE]
        lines.append(f"- Rule 4, vs {BASELINE_LABELS[RULE4_BASELINE]}: {c['diff']:+.2f} (95% CI "
                     f"{c['ci_low']:+.2f} to {c['ci_high']:+.2f}): {'yes' if beats_baseline(c['ci_low']) else 'no'}")
    if "ridge" in comp.index:
        c = comp.loc["ridge"]
        lines.append(f"- Reported, vs ridge: {c['diff']:+.2f} (95% CI {c['ci_low']:+.2f} to "
                     f"{c['ci_high']:+.2f})")
    return "\n".join(lines) + "\n"


# docs/holdout_2026.md: how rule 4 on the fresh year is read, fixed before the year's data existed
SEALED_YEARS = "2020-2025"


def replication(diff: float, ci_low: float, year: int) -> str:
    """Rule 4 on a single fresh year: replicated, same direction only, or not replicated."""
    if beats_baseline(ci_low):
        return f"replicates on {year}"
    if diff > 0:
        return f"same direction as {SEALED_YEARS}, but not distinguishable from zero on {year} alone"
    return f"does not replicate on {year}"
