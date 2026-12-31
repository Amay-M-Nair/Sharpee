"""The gates that software decides, from the newest run that measured them and the pass marks in configs/gates.yaml."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from .config import ROOT, Gates, load_settings
from .ingestion.securities import members
from .registry import DEVELOPMENT, Record, all_runs

ANSWERS = ROOT / "docs" / "gates.md"


class GateError(RuntimeError):
    """The gate cannot be answered, or it is not passed."""


@dataclass(frozen=True)
class Check:
    mark: str
    result: str
    passed: bool


def coverage(found: dict, marks: Gates) -> list[Check]:
    gate, names = marks.coverage, members().groupby("security")["company"].last()
    have, wanted = found["covered"]["either"], found["member_days"]
    share = {year: have.get(str(year), 0) / wanted[str(year)] for year in gate.years}
    lowest = min(share, key=share.get)
    if set(found["failed"]) != set(gate.failed) or set(found["fallen"]) - set(gate.failed):
        raise GateError("the run and configs/gates.yaml name different companies that failed")
    missing = {security: min(days.values()) for security, days in found["failed"].items()}
    return [
        Check(f"At least {gate.min_share:.0%} of index member-days have prices in each year from {gate.years[0]} to "
              f"{gate.years[-1]}", f"{share[lowest]:.2%} in {lowest}, the lowest year",
              share[lowest] >= gate.min_share),
        Check("No company that failed while in the index is missing",
              "; ".join(f"{names[s]}: {f'{days} days missing' if days else 'complete'}" for s, days in missing.items()),
              not any(missing.values()))]


def dataset(found: dict, marks: Gates) -> list[Check]:
    doubts, open_ones = sum(found["doubts"].values()), found["unexplained"]
    return [
        Check("Every validation check passes or has a written explanation",
              f"{doubts} doubts, {len(open_ones) or 'none'} of them without an explanation", not open_ones),
        Check("A rebuild gives the same checksums", "the same" if found["rebuilt"] else "others", found["rebuilt"])]


def factors(found: dict, marks: Gates) -> list[Check]:
    gate, tried = marks.factors, found["order"].index(found["chosen"])
    setting = found["settings"][found["chosen"]]
    name = found["chosen"] + (f", after {tried} that failed" if tried else "")
    return [
        Check(f"Average month-to-month factor overlap of at least {gate.min_overlap}",
              f"{setting['overlap']:.3f}, and {setting['lowest_overlap']:.3f} in the lowest month ({name})",
              setting["overlap"] >= gate.min_overlap),
        Check(f"Average correlation between residuals and SPY below {gate.max_market_correlation:.2f}",
              f"{setting['market']:.3f}", setting["market"] < gate.max_market_correlation)]


def mean_reversion(found: dict, marks: Gates) -> list[Check]:
    gate, runs, real = marks.mean_reversion, found["noise_runs"], found["real"]["index members"]["passing"]
    below, (average, low, high) = sum(run < real for run in runs), found["ranking"]["index members"]["open 1"]
    return [
        Check(f"More fits pass the speed filter than in {gate.noise_quantile:.0%} of noise runs",
              f"{real:.1%} pass, more than in {below} of {len(runs)}", below >= gate.noise_quantile * len(runs)),
        Check("The signal's ranking of returns after the next open is positive, with its 95% interval above zero",
              f"{average:+.4f}, with an interval from {low:+.4f} to {high:+.4f}", low > gate.min_signal)]


def engine(found: dict, marks: Gates) -> list[Check]:
    tests, books, allowed = found["tests"], found["random"]["small"]["earned"], marks.engine.max_standard_errors
    average, error = mean(books), stdev(books) / sqrt(len(books))
    return [
        Check("Every engine test passes", f"{tests['passed']} of {tests['passed'] + tests['failed']} pass",
              tests["passed"] > 0 and not tests["failed"]),
        Check(f"{len(books)} random-signal books make zero before costs on average, within {allowed:g} standard errors",
              f"{average:+.2%} a year, {abs(average) / error:.1f} standard errors from zero",
              abs(average) <= allowed * error)]


@dataclass(frozen=True)
class Gate:
    question: str
    model: str               # of the run that measured it
    check: Callable[[dict, Gates], list[Check]]


GATES = {1: Gate("can free sources provide the required coverage?", "coverage", coverage),
         2: Gate("can the dataset be trusted and rebuilt?", "dataset", dataset),
         3: Gate("are the factors stable?", "pca", factors),
         4: Gate("do residuals mean-revert?", "mean-reversion", mean_reversion),
         5: Gate("can the engine be trusted?", "ou-baseline", engine)}


def answer(number: int, runs: list[Record] | None = None, marks: Gates | None = None) -> tuple[bool, str]:
    """Is the gate passed, and the section for docs/gates.md."""
    if number not in GATES:
        raise GateError(f"software cannot answer gate {number} yet, only {', '.join(map(str, GATES))}")
    gate = GATES[number]
    runs = all_runs() if runs is None else runs
    runs = [run for run in runs if run.start["model"] == gate.model and run.status == "finished"]
    if not runs:
        raise GateError(f"gate {number} needs a finished run of '{gate.model}'")
    run = runs[-1]
    if run.start["universe"] == DEVELOPMENT:
        raise GateError(f"run {run.number:04d} used the development set, which decides nothing")
    checks = gate.check(run.metrics, marks or load_settings().gates)
    passed = all(check.passed for check in checks)
    day = datetime.fromisoformat(run.result["finished"])
    lines = [f"| {c.mark} | {c.result} | {'Yes' if c.passed else '**No**'} |" for c in checks]
    return passed, "\n".join([
        f"## Gate {number}: {gate.question}", "",
        f"**{'Passed' if passed else 'Not passed'} on {day.day} {day:%B %Y}.** Decided by software, from run "
        f"{run.number:04d}.", "", "| Pass mark | Result | Passed? |", "|---|---|---|", *lines]) + "\n"


def write(number: int, text: str, path: Path = ANSWERS):
    page = path.read_text(encoding="utf-8")
    if f"## Gate {number}:" in page:
        raise GateError(f"{path.name} already has an answer for gate {number}")
    path.write_text(f"{page.rstrip()}\n\n{text}", encoding="utf-8", newline="\n")
