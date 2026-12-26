"""docs/specification.md is complete, and the development universe matches it."""

import csv
import re
from collections import Counter
from pathlib import Path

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
    for doc in [ROOT / "README.md", ROOT / "docs" / "specification.md", ROOT / "docs" / "overhaul_plan.md"]:
        text = doc.read_text(encoding="utf-8")
        anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", text, re.M)}
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith("#"):
                assert link[1:] in anchors, f"{doc.name}: {link}"
            elif not link.startswith("http"):
                assert (doc.parent / link).exists(), f"{doc.name}: {link}"
