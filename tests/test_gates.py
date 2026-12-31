import re
from copy import deepcopy
from datetime import date

import pytest

from sharpee import cli, gates
from sharpee.config import ROOT, load_settings
from sharpee.gates import GateError, answer, write
from sharpee.ingestion.securities import members_on
from sharpee.registry import Record, all_runs

MARKS = load_settings().gates
YEARS = [str(year) for year in MARKS.coverage.years]
GOOD = {
    "member_days": dict.fromkeys(YEARS, 1000),
    "covered": {"either": dict.fromkeys(YEARS, 999), "yfinance": dict.fromkeys(YEARS, 800)},
    "failed": {security: {"yfinance": 100, "alpaca": 0} for security in MARKS.coverage.failed},
    "fallen": {"SIVB-2023": -0.6},
}


def run(found: dict = GOOD, number: int = 7, model: str = "coverage", universe: str = "index_members",
        status: str = "finished") -> Record:
    return Record(number, {"model": model, "universe": universe},
                  {"status": status, "metrics": found, "finished": "2026-12-29T21:30:00+00:00"})


def changed(*path, to) -> dict:
    found = deepcopy(GOOD)
    place = found
    for key in path[:-1]:
        place = place[key]
    place[path[-1]] = to
    return found


def test_a_gate_that_is_passed():
    passed, text = answer(1, [run()], MARKS)
    assert passed and text.startswith("## Gate 1: can free sources provide the required coverage?\n\n"
                                      "**Passed on 29 December 2026.** Decided by software, from run 0007.\n")
    assert "| 99.90% in 2016, the lowest year | Yes |" in text and "SVB Financial Group: complete" in text


@pytest.mark.parametrize("found, result", [
    (changed("covered", "either", "2018", to=949), "| 94.90% in 2018, the lowest year | **No** |"),
    (changed("covered", "either", to={year: 999 for year in YEARS if year != "2025"}), "| 0.00% in 2025, the lowest"),
    (changed("failed", "FRC-2023", to={"yfinance": 3, "alpaca": 2}), "First Republic Bank: 2 days missing | **No** |"),
])
def test_a_gate_that_is_not_passed(found, result):
    passed, text = answer(1, [run(found)], MARKS)
    assert not passed and "**Not passed on 29 December 2026.**" in text and result in text


def test_exactly_at_the_pass_mark_is_enough():
    assert answer(1, [run(changed("covered", "either", "2018", to=950))], MARKS)[0]


@pytest.mark.parametrize("found", [
    changed("fallen", to={"SIVB-2023": -0.6, "TWTR-2022": -0.5}),
    changed("failed", to={"SIVB-2023": {"yfinance": 0, "alpaca": 0}}),
], ids=["one that the settings do not name", "one that the run did not look at"])
def test_a_failed_company_cannot_be_forgotten(found):
    with pytest.raises(GateError, match="different companies that failed"):
        answer(1, [run(found)], MARKS)


@pytest.mark.parametrize("found, passed, result", [
    ({}, True, "| 52 doubts, none of them without an explanation | Yes |"),
    ({"unexplained": ["AAPL 2020-01-02 jump"]}, False, "| 52 doubts, 1 of them without an explanation | **No** |"),
    ({"rebuilt": False}, False, "| A rebuild gives the same checksums | others | **No** |"),
])
def test_the_gate_of_the_dataset(found, passed, result):
    good = {"doubts": {"jump": 50, "missing day": 2}, "unexplained": [], "rebuilt": True}
    found = answer(2, [run({**good, **found}, model="dataset")], MARKS)
    assert found[0] == passed and result in found[1]
    assert found[1].startswith("## Gate 2: can the dataset be trusted and rebuilt?")


@pytest.mark.parametrize("found, passed, result", [
    ({}, True, "| 0.970, and 0.900 in the lowest month (5 factors) | Yes |"),
    ({"chosen": "8 factors"}, False, "0.949, and 0.700 in the lowest month (8 factors, after 1 that failed) | **No"),
    ({"chosen": "3 factors"}, False, "| Average correlation between residuals and SPY below 0.10 | 0.100 | **No** |"),
])
def test_the_gate_of_the_factors(found, passed, result):
    settings = {"5 factors": {"overlap": 0.97, "lowest_overlap": 0.9, "market": 0.05},
                "8 factors": {"overlap": 0.949, "lowest_overlap": 0.7, "market": 0.05},
                "3 factors": {"overlap": 0.95, "lowest_overlap": 0.9, "market": 0.1}}
    good = {"order": list(settings), "chosen": "5 factors", "settings": settings}
    found = answer(3, [run({**good, **found}, model="pca", universe="point_in_time")], MARKS)
    assert found[0] == passed and result in found[1] and found[1].startswith("## Gate 3: are the factors stable?")


@pytest.mark.parametrize("real, ranking, passed, result", [
    (0.7945, [0.005, 0.0001, 0.01], True, "| 79.5% pass, more than in 95 of 100 | Yes |"),
    (0.7935, [0.005, 0.0001, 0.01], False, "| 79.3% pass, more than in 94 of 100 | **No** |"),
    (0.7945, [0.005, 0, 0.01], False, "| +0.0050, with an interval from +0.0000 to +0.0100 | **No** |"),
])
def test_the_gate_of_mean_reversion(real, ranking, passed, result):
    found = {"real": {"index members": {"passing": real}}, "ranking": {"index members": {"open 1": ranking}},
             "noise_runs": [0.7 + 0.001 * run for run in range(100)]}
    answered = answer(4, [run(found, model="mean-reversion")], MARKS)
    assert answered[0] == passed and result in answered[1]
    assert answered[1].startswith("## Gate 4: do residuals mean-revert?")


@pytest.mark.parametrize("average, failed, passed, result", [
    (0.0019, 0, True, "| +0.19% a year, 1.9 standard errors from zero | Yes |"),
    (-0.0021, 0, False, "| -0.21% a year, 2.1 standard errors from zero | **No** |"),
    (0.0, 1, False, "| Every engine test passes | 40 of 41 pass | **No** |"),
])
def test_the_gate_of_the_engine(average, failed, passed, result):
    spread = 0.001 * 10 * (99 / 100)**0.5                           # so that the standard error of 100 books is 0.1%
    books = [average + side * spread for side in (-1, 1) for _ in range(50)]
    found = {"tests": {"passed": 40, "failed": failed}, "random": {"small": {"earned": books}}}
    answered = answer(5, [run(found, model="ou-baseline", universe="point_in_time")], MARKS)
    assert answered[0] == passed and result in answered[1]
    assert answered[1].startswith("## Gate 5: can the engine be trusted?")


def test_the_newest_finished_run_counts():
    worse = changed("covered", "either", "2018", to=100)
    runs = [run(worse, 5), run(GOOD, 6), run(worse, 8, status="failed"), run(worse, 9, model="feasibility")]
    assert answer(1, runs, MARKS)[0] and "from run 0006" in answer(1, runs, MARKS)[1]
    with pytest.raises(GateError, match="needs a finished run of 'coverage'"):
        answer(1, runs[2:], MARKS)


def test_the_development_set_decides_nothing():
    with pytest.raises(GateError, match="run 0007 used the development set"):
        answer(1, [run(universe="development")], MARKS)


def test_an_answer_is_written_once(tmp_path):
    page = tmp_path / "gates.md"
    page.write_text("# Gate answers\n\n## Gate 0: a question?\n", encoding="utf-8")
    write(1, answer(1, [run()], MARKS)[1], page)
    text = page.read_text(encoding="utf-8")
    assert text.startswith("# Gate answers\n\n## Gate 0: a question?\n\n## Gate 1: can free sources")
    with pytest.raises(GateError, match="already has an answer for gate 1"):
        write(1, "## Gate 1: another answer", page)


def test_the_command(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(gates, "all_runs", lambda: [run()])
    assert cli.main(["gate", "1"]) == 0 and "Passed on 29 December 2026" in capsys.readouterr().out
    monkeypatch.setattr(gates, "all_runs", lambda: [run(changed("covered", "either", "2018", to=1))])
    assert cli.main(["gate", "1"]) == 1 and "gate 1 is not passed" in capsys.readouterr().err
    assert cli.main(["gate", "6"]) == 1 and "software cannot answer gate 6 yet" in capsys.readouterr().err


def test_the_answers_in_the_documents_are_what_software_gave():
    page = (ROOT / "docs" / "gates.md").read_text(encoding="utf-8")
    for number, named in re.findall(r"^## Gate (\d): .+\n\n.*Decided by software, from run (\d{4})\.", page, re.M):
        _, text = answer(int(number), [r for r in all_runs() if r.number == int(named)])
        assert text in page


def test_the_companies_that_failed_stopped_trading_while_in_the_index():
    for security, last in MARKS.coverage.failed.items():
        assert security in set(members_on(last)["security"]) and last.year == int(security[-4:])
        assert security not in set(members_on(date(2025, 12, 31))["security"])
