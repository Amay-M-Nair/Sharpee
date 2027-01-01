import csv
import re
from collections import Counter
from datetime import date
from pathlib import Path

from sharpee.config import load_settings
from sharpee.ingestion.securities import members, members_on
from sharpee.registry import DEVELOPMENT_LABEL, open_run

ROOT = Path(__file__).parents[1]
SPEC = (ROOT / "docs" / "specification.md").read_text(encoding="utf-8")

PARAMETERS = ["Market", "Historical period", "Initial development universe", "Benchmark", "Frequency", "PCA lookback",
              "Statistical baseline", "Neural models", "Portfolio size", "Initial deployment", "Framework"]
SECTORS = {"Technology and communications": 26, "Financials": 15, "Consumer and retail": 16, "Industrials": 12,
           "Healthcare": 15, "Energy and utilities": 9, "Materials": 5, "Real estate": 2}


def section(title: str) -> str:
    return re.search(rf"^## {title}\n(.*?)(?=^## |\Z)", SPEC, re.M | re.S)[1]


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
    row = r"^\| ([^|]+?) \| (100 surviving stocks|Point-in-time universe|Every index member of the day) \|"
    stages = dict(re.findall(row, section("The two datasets"), re.M))
    assert list(stages) == ["Initial development", "Statistical baseline", "MLP training", "Transformer training",
                            "Final evaluation"]
    assert [s for s, universe in stages.items() if universe == "100 surviving stocks"] == ["Initial development"]
    assert [s for s, universe in stages.items() if "index" in universe] == ["MLP training", "Transformer training"]
    assert f'"{DEVELOPMENT_LABEL}"' in section("The two datasets")


def test_the_calibration_tables_equal_the_run_they_name():
    runs = [re.search(rf"\[For Gate {gate}\].+?\(run (\d{{4}})\):", section("Gates"), re.S)[1] for gate in (3, 4)]
    third, fourth = (open_run(int(run)).metrics for run in runs)

    def cells(start: str) -> list[str]:
        return [c.strip() for c in re.search(rf"^\| {start}.*$", section("Gates"), re.M)[0].split("|")[2:-1]]

    for start, name in (("Factors never change", "constant_factors"), ("Factors lose .* 1 year", "half-life_1_year"),
                        ("Factors lose .* 6 months", "half-life_6_months"),
                        ("Factors lose .* 3 months", "half-life_3_months")):
        overlap, correlation = (third[f"gate3_{name}_{part}"] for part in ("overlap", "market_correlation"))
        assert cells(start) == [f"{overlap:.3f}", f"{correlation:.3f}", f"{third[f'gate3_{name}']:.0%}"]
    for start, share in (("None, pure noise", "0"), ("Weak", "0.02"), ("Modest", "0.05"), ("Clear", "0.1")):
        small, large = (f"gate4_{n}_stocks_share_{share}" for n in (100, 450))
        sharpe = round(fourth[f"{small}_sharpe"], 1) + 0                   # not -0.0
        assert cells(start) == [f"{sharpe:.1f}", f"{fourth[small]:.0%}", f"{fourth[large]:.0%}"]


def test_the_table_of_book_rules_equals_the_run_it_names():
    text = section("The portfolio")
    found = open_run(int(re.search(r"\(run (\d{4}),", text)[1])).metrics

    def against_ours(signal: str, rule: str) -> str:
        gaps = [found[f"{signal}, {rule}, {share} reverts"]["against_ours"] for share in ("5%", "20%")]
        return " and ".join(f"−{-gap:.1f}" for gap in gaps)
    for start, rule in (("The 15 strongest", "the strongest anew each day"), ("Sizes in", "sized by the signal")):
        cells = [cell.strip() for cell in re.search(rf"^\| {start}.*$", text, re.M)[0].split("|")[2:-1]]
        assert cells == [against_ours(name, rule) for name in ("OU", "s-score of every stock", "5-day reversal")]
    full, ours = (found[f"OU, {rule}, 20% reverts"] for rule in ("as full as possible", "ours"))
    assert f"{full['invested']:.0%} invested, not {ours['invested']:.0%} | {abs(full['against_ours']):.1f} |" in text


def test_what_is_said_about_the_real_books_equals_the_run_it_names():
    text = " ".join(section("The portfolio").split())
    found = open_run(int(re.search(r"\*\*On real prices,\*\* .+? \(run (\d{4})\)", text)[1])).metrics
    assert max(found[book][what] for book in ("full", "small") for what in ("largest_net", "largest_factor")) < 1e-14
    assert f"on all {found['small']['days_checked']:,} days from 2016 to 2021" in text
    assert f"In the middle, {found['small']['invested'][2]:.0%} of the small book was invested" in text
    assert f"at most {found['largest_possible_trade_of_it']['day']:.2%}, as the least traded stock had " \
           f"${found['least_dollars']['day'] / 1e6:.0f} million a day (the same run," in text


def test_what_is_said_about_trades_equals_the_run_it_names():
    text = " ".join(section("The portfolio").split())
    found = open_run(int(re.search(r"\(run (\d{4}), \[program\]\(\S+/count_fills", text)[1])).metrics
    small = found["small"]
    assert f"happened to {small['missed']} of {small['trades']:,} trades in the small book of OU, on " \
           f"{small['days_with_a_missed_trade']} of {small['days']:,} days" in text
    assert f"the book was {small['then']['largest_net']:.0%} net short" in text
    assert f"the move of that night, usually {found['usual_move_of_a_night']:.1%}" in text


def test_what_is_said_about_costs_equals_the_run_it_names():
    text, costs = " ".join(section("Costs").split()), load_settings().costs
    found = open_run(int(re.search(r"\(run (\d{4})\)", text)[1])).metrics
    small, full = found["small"], found["full"]
    fee = costs.scenarios["extreme_borrow"].borrow_per_year
    small_fee, full_fee = (book["invested"][2] / 2 * fee for book in (small, full))
    assert f"a borrowing fee of {fee:.0%} costs about {small_fee:.1%} and {full_fee:.0%} a year" in text
    middle, _, most = small["trades_of_usual"]["opening auction"]
    assert f"in the middle {middle:.1%} of what is usually traded" in text and f"and {most:.0%} at most" in text


def test_what_is_said_about_the_result_of_ou_equals_its_run():
    texts = {name: " ".join((ROOT / name).read_text(encoding="utf-8").split())
             for name in ("README.md", "docs/gates.md", "docs/overhaul_plan.md")}
    small = open_run(20).metrics["ou"]["small"]["base"]
    lost, (_, low, high) = f"{-small['net']:.1%} a year", small["sharpe"]
    assert f"lost {lost} after them" in texts["README.md"] and f"it loses {lost}" in texts["docs/overhaul_plan.md"]
    assert f"OU earns {small['earned']:.1%} a year before costs in the small book" in texts["docs/gates.md"]
    assert f"The costs take {sum(small['costs'].values()):.1%}, so it loses {lost}" in texts["docs/gates.md"]
    assert f"after costs goes from {low:+.2f} to {high:+.2f}" in texts["docs/gates.md"]
    longer = open_run(21).metrics["open_years"]["ou"]["small"]
    after = f"{-longer['net']:.1%}"
    assert f"it lost {-longer['earned']:.1%} a year before costs and {after} after them" in texts["README.md"]
    assert f"and {after} in all open years" in texts["docs/overhaul_plan.md"]


def test_what_is_said_about_the_networks_equals_the_run_it_names():
    stop, sets = section("What the study can conclude"), " ".join(section("The two datasets").split())
    number = re.search(r"\(run (\d{4}),", stop)[1]
    found = open_run(int(number)).metrics
    for start, signal in (("As strong as", "strong"), ("Half as strong", "half"), ("None", "none")):
        cells = [cell.strip() for cell in re.search(rf"^\| {start}.*$", stop, re.M)[0].split("|")[2:-1]]
        assert cells == [f"{found['passes'][width][signal]:.0%}" for width in ("0.8", "0.95")]
    examples = found["examples"]
    assert f"{examples['members']:,} examples instead of {examples['the 100']:,} (run {number})" in sets


def test_no_phase_starts_before_the_last_gate_is_passed_or_the_author_goes_on():
    plan, gates = ((ROOT / "docs" / name).read_text(encoding="utf-8") for name in ("overhaul_plan.md", "gates.md"))
    answers, phases = (re.findall(rf"^## {what} (\d): (.*?)(?=^## |\Z)", page, re.M | re.S)
                       for what, page in (("Gate", gates), ("Phase", plan)))
    answers = {int(n): " ".join(text.split()) for n, text in answers}
    assert [int(n) for n, _ in phases] == list(range(9))
    for number, text in phases:
        for gate in range(int(number) if "[x]" in text else 0):
            answer = answers.get(gate, "")
            assert "**Passed on" in answer or f"the author decided to go on to Phase {number}" in answer, \
                f"phase {number} has started, but gate {gate} is still open"


def test_every_data_source_is_fully_described():
    text = (ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8")
    entries = re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert len(entries) == 5 and entries[-1][0] == "Looked at and not used"
    needed = {"Use", "Access", "Limits", "Adjustment", "Storing", "Training models", "Known problems"}
    for name, entry in entries[:-1]:
        rows = dict(re.findall(r"^\| (.+?) \| (.+) \|$", entry, re.M))
        assert set(rows) >= needed, name


def test_the_page_on_data_fields_equals_the_run_it_names():
    text = " ".join((ROOT / "docs" / "data_fields.md").read_text(encoding="utf-8").split())
    proof = open_run(int(re.search(r"\*\*How it was checked\*\* \(run (\d{4})\)", text)[1])).metrics
    assert f"There were {proof['changes']} ticker changes" in text
    assert f"all {proof['dates_right']} dates are right" in text
    assert f"For {proof['alpaca']} of them, Alpaca" in text and f"for {proof['yfinance']} Yahoo has them" in text
    assert f"The other {proof['notice']} are confirmed by official notices" in text and proof["none"] == 0
    assert f"Alpaca does not know {proof['changes'] - proof['alpaca']} of these changes" in text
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
    assert [name for name, _, _ in verdicts] == ["Success", "Promising", "No answer", *["Failure"] * 4]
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
    with open(ROOT / "configs" / "development_universe.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["ticker"] for r in rows}) == len({r["company"] for r in rows}) == 100
    assert all(re.fullmatch(r"[A-Z]{1,5}", r["ticker"]) for r in rows)
    assert Counter(r["sector"] for r in rows) == SECTORS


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
