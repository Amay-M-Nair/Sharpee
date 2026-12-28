"""docs/specification.md is complete, and the development universe matches it."""

import csv
import re
from collections import Counter
from datetime import date
from pathlib import Path

from sharpee.ingestion.securities import members, members_on
from sharpee.registry import DEVELOPMENT_LABEL, open_run

ROOT = Path(__file__).parents[1]
SPEC = (ROOT / "docs" / "specification.md").read_text(encoding="utf-8")

# The parameters the proposal asks Phase 0 to settle
PARAMETERS = ["Market", "Historical period", "Initial development universe", "Benchmark", "Frequency", "PCA lookback",
              "Statistical baseline", "Neural models", "Portfolio size", "Initial deployment", "Framework"]
SECTORS = {"Technology and communications": 26, "Financials": 15, "Consumer and retail": 16, "Industrials": 12,
           "Healthcare": 15, "Energy and utilities": 9, "Materials": 5, "Real estate": 2}


def section(title: str) -> str:
    return re.search(rf"^## {title}\n(.*?)(?=^## |\Z)", SPEC, re.M | re.S)[1]


def universe() -> list[dict]:
    with open(ROOT / "configs" / "development_universe.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_every_parameter_has_a_final_value():
    rows = [[cell.strip() for cell in line.split("|")[1:-1]]
            for line in section("Parameters").splitlines() if line.startswith("|")][2:]
    assert [name for name, *_ in rows] == PARAMETERS
    assert all(value for _, value, _ in rows)


def test_every_gate_has_a_question_and_a_pass_mark():
    rows = re.findall(r"^\| (\d) \| (.+?) \| (.+?) \|$", section("Gates"), re.M)
    assert [int(n) for n, _, _ in rows] == list(range(9))
    assert all(question.endswith("?") and mark for _, question, mark in rows)


def test_only_the_first_stage_uses_the_surviving_stocks():
    row = r"^\| ([^|]+?) \| (100 surviving stocks|Point-in-time universe) \|"
    stages = dict(re.findall(row, section("The two datasets"), re.M))
    assert list(stages) == ["Initial development", "Statistical baseline", "MLP training", "Transformer training",
                            "Final evaluation"]
    assert [s for s, universe in stages.items() if universe == "100 surviving stocks"] == ["Initial development"]
    assert f'"{DEVELOPMENT_LABEL}"' in section("The two datasets")


def test_the_calibration_tables_equal_the_run_they_name():
    logged = open_run(int(re.search(r"on simulated data \(run (\d{4})\)", section("Gates"))[1])).metrics

    def cells(start: str) -> list[str]:
        return [c.strip() for c in re.search(rf"^\| {start}.*$", section("Gates"), re.M)[0].split("|")[2:-1]]

    for start, name in (("Factors never change", "constant_factors"), ("Factors lose .* 1 year", "half-life_1_year"),
                        ("Factors lose .* 3 months", "half-life_3_months")):
        overlap, correlation = (logged[f"gate3_{name}_{part}"] for part in ("overlap", "market_correlation"))
        assert cells(start) == [f"{overlap:.3f}", f"{correlation:.3f}", {1: "Yes", 0: "No"}[logged[f"gate3_{name}"]]]
    for start, share in (("None, pure noise", "0"), ("Weak", "0.02"), ("Modest", "0.05"), ("Clear", "0.1")):
        small, large = (f"gate4_{n}_stocks_share_{share}" for n in (100, 450))
        sharpe = round(logged[f"{small}_sharpe"], 1) + 0          # + 0 turns -0.0 into 0.0
        assert cells(start) == [f"{sharpe:.1f}", f"{logged[small]:.0%}", f"{logged[large]:.0%}"]


def test_no_phase_starts_before_the_last_gate_is_passed():
    plan, gates = ((ROOT / "docs" / name).read_text(encoding="utf-8") for name in ("overhaul_plan.md", "gates.md"))
    passed = {int(n) for n in re.findall(r"^## Gate (\d): .+\n\n\*\*Passed on \d+ \w+ \d{4}\.\*\*", gates, re.M)}
    phases = re.findall(r"^## Phase (\d): (.*?)(?=^## |\Z)", plan, re.M | re.S)
    assert [int(n) for n, _ in phases] == list(range(9))
    for number, text in phases:
        if "[x]" in text:
            assert set(range(int(number))) <= passed, f"phase {number} has started, but an earlier gate is still open"


def test_every_data_source_is_fully_described():
    text = (ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8")
    entries = re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert len(entries) == 6 and entries[-1][0] == "Looked at and not used"
    needed = {"Use", "Access", "Limits", "Adjustment", "Storing", "Training models", "Known problems"}
    for name, entry in entries[:-1]:
        rows = dict(re.findall(r"^\| (.+?) \| (.+) \|$", entry, re.M))
        assert set(rows) >= needed, name


def test_the_page_on_data_fields_equals_the_runs_it_names():
    text = " ".join((ROOT / "docs" / "data_fields.md").read_text(encoding="utf-8").split())
    proof, sample = (open_run(int(re.search(rf"\*\*{title}\*\* \(run (\d{{4}})\)", text)[1])).metrics
                     for title in ("How it was checked", "Result"))
    assert f"There were {proof['changes']} ticker changes" in text
    assert f"all {proof['dates_right']} dates are right" in text
    assert f"For {proof['alpaca']} of them, Alpaca" in text and f"for {proof['yfinance']} Yahoo has them" in text
    assert f"The other {proof['notice']} are confirmed by official notices" in text and proof["none"] == 0
    assert f"Alpaca does not know {proof['changes'] - proof['alpaca']} of these changes" in text
    assert f"{sample['price_rows']:,} daily prices and {sample['action_rows']} corporate actions" in text
    assert f"on {sample['close']:.1%} of the closing prices and {sample['open']:.1%} of the opening prices" in text
    assert f"{len({*members()['security']})} in all" in text


def test_the_shares_of_the_index_with_prices_equal_the_run_they_name():
    text = section("The two datasets")
    found = open_run(int(re.search(r"Counted for the \[coverage report\]\(.+?\) \(run (\d{4})\)", text)[1])).metrics
    years = re.search(r"^\| Share of index member-days with prices \| (.+) \|$", text, re.M)[1].split(" | ")
    for name, source in (("yfinance", "yfinance"), ("Alpaca", "alpaca")):
        shares = re.search(rf"^\| {name} \| (.+) \|$", text, re.M)[1].split(" | ")
        assert shares == [f"{found['covered'][source][year] / found['member_days'][year]:.1%}" for year in years]
    gone = {s for s, days in found["missing"]["yfinance"].items() if days == found["member_days_of"][s]}
    start = members_on(date(2016, 1, 4))["security"]
    assert f"yfinance lacks {start.isin(gone).sum()} of the {len(start)} members of that time" in " ".join(text.split())


def test_only_a_success_may_be_called_confirmed():
    conclude = section("What the study can conclude")
    verdicts = re.findall(r"^\| \*\*(.+?)\*\* \| (.+?) \| \"(.+?)\" \|$", conclude, re.M)
    assert [name for name, _, _ in verdicts] == ["Success", "Promising", "No answer", "Failure", "Failure"]
    assert [name for name, _, wording in verdicts if "confirmed" in wording] == ["Success"]
    periods = re.findall(r"^\| .+? \| (Good|Bad|In between) \| \"(.+?)\" \|$", conclude, re.M)
    assert [result for result, _ in periods] == ["Good", "Bad", "In between"] * 2
    assert not any("confirmed" in wording.lower() for _, wording in periods)


def test_the_status_table_matches_the_plan():
    plan = (ROOT / "docs" / "overhaul_plan.md").read_text(encoding="utf-8")
    boxes = re.findall(r"^- \[([ x])\] \*\*(\d)\.\d", plan, re.M)
    for phase, total, done in re.findall(r"^\| \[(\d)\..*?\| (\d+) \| (\d+) \|$", plan, re.M):
        mine = [box for box, p in boxes if p == phase]
        assert (int(total), int(done)) == (len(mine), mine.count("x"))


def test_the_development_universe_is_100_different_companies():
    rows = universe()
    assert len(rows) == len({r["ticker"] for r in rows}) == len({r["company"] for r in rows}) == 100
    assert all(re.fullmatch(r"[A-Z]{1,5}", r["ticker"]) for r in rows)
    assert Counter(r["sector"] for r in rows) == SECTORS


def test_the_stocks_that_need_care_are_in_the_universe():
    named = re.findall(r"^\| ([A-Z]+) \|", section("The two datasets"), re.M)
    assert named == ["META", "BKNG", "LIN", "AMD"]
    assert set(named) <= {r["ticker"] for r in universe()}


def test_links_in_the_documents_work():
    texts = {d.resolve(): d.read_text(encoding="utf-8") for d in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]}
    anchors = {d: {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", text, re.M)}
               for d, text in texts.items()}
    for doc, text in texts.items():
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith("http"):
                continue
            path, _, anchor = link.partition("#")
            target = (doc.parent / path).resolve() if path else doc
            assert target.exists() and (not anchor or anchor in anchors[target]), f"{doc.name}: {link}"
