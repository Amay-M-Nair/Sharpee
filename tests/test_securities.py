"""Every member of the index has one permanent ID, and the script that builds the table works."""

import csv
from collections import defaultdict
from datetime import date

import pandas as pd
import pytest
from conftest import load

from sharpee.config import ROOT, ConfigError
from sharpee.ingestion import securities
from sharpee.ingestion.securities import EARLIER, members, members_on, periods, security_on
from sharpee.validation.calendar import sessions

builder = load("index_members")
DAY = pd.Timedelta(days=1)


def test_the_index_always_has_about_500_members():
    table, days = members(), sessions(date(2013, 10, 1), date(2025, 12, 31))
    size = pd.Series(0, days)
    for row in table.itertuples():
        size[(days >= row.first_day) & (days <= row.last_day)] += 1
    assert size.min() >= 500 and size.max() <= 507


@pytest.mark.parametrize("one, other", [("ticker", "security"), ("security", "ticker")])
def test_nobody_shares_a_ticker_and_nobody_has_two(one, other):
    table = members().sort_values([one, "first_day"])
    assert (table["first_day"] <= table["last_day"]).all()
    until = table.groupby(one)["last_day"].shift()
    assert not (table["first_day"] <= until).any()


def test_every_id_follows_the_rule():
    newest = members().sort_values("first_day").groupby("security").tail(1)
    for row in newest.itertuples():
        still = row.last_day == pd.Timestamp(2025, 12, 31)
        assert row.security == (row.ticker if still else f"{row.ticker}-{row.last_day.year}")


@pytest.mark.parametrize("ticker, day, security", [
    ("FB", date(2016, 1, 4), "META"), ("META", date(2025, 12, 31), "META"),
    ("PCLN", date(2018, 2, 26), "BKNG"), ("BKNG", date(2018, 2, 27), "BKNG"),
    ("PX", date(2018, 10, 30), "PX-2018"), ("LIN", date(2018, 11, 6), "LIN"),
    ("DOW", date(2017, 8, 31), "DD"), ("DWDP", date(2018, 1, 2), "DD"), ("DOW", date(2019, 4, 2), "DOW"),
    ("DD", date(2017, 8, 31), "DD-2017"), ("DD", date(2019, 6, 3), "DD"),
    ("GOOG", date(2014, 4, 2), "GOOGL"), ("GOOG", date(2014, 4, 3), "GOOG"),
    ("CB", date(2016, 1, 14), "CB-2016"), ("ACE", date(2016, 1, 14), "CB"), ("CB", date(2016, 1, 15), "CB"),
    ("UA", date(2016, 12, 6), "UAA-2022"), ("UA.C", date(2016, 12, 6), "UA-2022"),
    ("UA", date(2016, 12, 7), "UA-2022"),
    ("FOXA", date(2019, 3, 18), "TFCFA-2019"), ("FOXA", date(2019, 3, 19), "FOXA"),
    ("IR", date(2020, 2, 28), "TT"), ("TT", date(2020, 3, 2), "TT"), ("IR", date(2020, 3, 3), "IR"),
    ("BBT", date(2019, 12, 6), "TFC"), ("FTI", date(2017, 1, 13), "FTI-2017"), ("FTI", date(2017, 1, 17), "FTI-2021"),
    ("TWTR", date(2022, 10, 27), "TWTR-2022"), ("SIVB", date(2023, 3, 9), "SIVB-2023"),
    ("SPY", date(2020, 1, 2), "SPY"),
])
def test_known_companies(ticker, day, security):
    assert security_on(ticker, day) == security


@pytest.mark.parametrize("ticker, day", [
    ("AMD", date(2016, 1, 4)), ("META", date(2022, 6, 8)), ("NONE", date(2020, 1, 2))])
def test_a_ticker_that_nobody_in_the_index_had(ticker, day):
    with pytest.raises(LookupError, match=ticker):
        security_on(ticker, day)


def trading(monkeypatch, companies: dict[str, tuple]):
    """Invented: today's ticker, and the first and last trading day."""
    table = pd.DataFrame.from_dict(companies, orient="index", columns=["ticker_today", "first_trade", "last_trade"])
    days = {column: pd.to_datetime(table[column]) for column in ("first_trade", "last_trade")}
    monkeypatch.setattr(securities, "listed", lambda: table.assign(**days))


START, END = date(2016, 1, 1), date(2025, 12, 31)


@pytest.mark.parametrize("security, first_trade, last_trade, expected", [
    ("META", "2012-01-03", "2025-12-31", ["FB 2016-01-01 2022-06-08", "META 2022-06-09 2025-12-31"]),
    ("KDP", "2008-01-02", "2025-12-31", ["DPS 2016-01-01 2018-07-01", "KDP 2018-07-02 2025-12-31"]),  # back in 2022
    ("SNDK", "2025-03-03", "2025-12-31", ["SNDK 2025-03-03 2025-12-31"]),           # another company until 2016
    ("FOXA", "2019-03-04", "2025-12-31", ["FOXA 2019-03-19 2025-12-31"]),           # the old Fox until the day before
    ("AAL-2024", "2013-12-02", "2025-12-31", ["AAL 2016-01-01 2025-12-31"]),
    ("TWTR-2022", "2013-11-01", "2022-10-27", ["TWTR 2016-01-01 2022-10-31"]),
    ("AGN-2015", "2000-01-03", "2015-03-16", []),
    ("IR", "2017-05-12", "2025-12-31", ["GDI 2016-01-01 2020-03-01", "IR 2020-03-02 2025-12-31"]),   # IR was TT then
    ("INFO-2022", "2014-06-19", "2022-02-25", ["MRKT 2016-01-01 2016-07-12", "INFO 2016-07-13 2022-03-01"]),
])
def test_a_company_is_asked_for_by_the_tickers_it_had(security, first_trade, last_trade, expected, monkeypatch):
    trading(monkeypatch, {security: ("TODAY", first_trade, last_trade)})
    found = periods(security, START, END)
    assert [f"{p.ticker} {p.first} {p.last}" for p in found] == expected
    assert all(security_on(p.ticker, p.since) == security_on(p.ticker, p.as_of) == security for p in found
               if p.ticker not in ("GDI", "MRKT"))


def test_earlier_tickers_end_just_before_the_company_joined():
    table = members()
    for security, (ticker, until) in EARLIER.items():
        joined = table[table["security"] == security]["first_day"].min()
        assert until < joined and (security == "INFO-2022" or (joined - until).days <= 2)
        assert ticker not in set(table["ticker"])


def test_a_source_that_knows_only_todays_tickers_is_asked_once(monkeypatch):
    trading(monkeypatch, {"META": ("TODAY", "2012-01-03", "2025-12-31"), "SNDK": ("SNDK", "2025-03-03", "2025-12-31"),
                          "AGN-2015": ("AGN1", "2000-01-03", "2015-03-16")})
    asked = {security: [p[:3] for p in periods(security, START, END, old_tickers=False)]
             for security in ("META", "SNDK", "AGN-2015")}
    assert asked == {"META": [("TODAY", START, END)], "SNDK": [("SNDK", date(2025, 3, 3), END)], "AGN-2015": []}


def test_a_fund_keeps_its_ticker():
    assert [p[:3] for p in periods("SPY", START, END)] == [("SPY", START, END)]


def test_every_day_in_the_index_is_asked_for_and_no_day_of_another_company(monkeypatch):
    table, asked = members(), defaultdict(list)
    trading(monkeypatch, dict.fromkeys(table["security"], ("TODAY", "1990-01-02", "2025-12-31")))
    for security in table["security"].unique():
        for period in periods(security, date(2013, 10, 1), END):
            asked[period.ticker].append((security, period))
    for row in table.itertuples():
        first, last = row.first_day.date(), row.last_day.date()
        found = [(security, p) for security, p in asked[row.ticker] if p.first <= last and p.last >= first]
        assert [security for security, _ in found] == [row.security]
        assert found[0][1].first <= first and found[0][1].last >= last


def test_without_the_private_list_the_error_says_how_to_get_it(monkeypatch, tmp_path):
    monkeypatch.setattr(securities, "PRIVATE", tmp_path / "securities.csv")
    with pytest.raises(ConfigError, match="python scripts/index_members.py --write"):
        securities.listed.__wrapped__()


def test_the_development_stocks_are_members():
    with open(ROOT / "configs" / "development_universe.csv", encoding="utf-8", newline="") as file:
        tickers = {row["ticker"] for row in csv.DictReader(file)}
    assert tickers <= set(members_on(date(2025, 12, 31))["security"])


def test_the_licence_of_the_list_comes_with_the_table():
    text = (ROOT / "configs" / "index_members.LICENSE.txt").read_text(encoding="utf-8")
    assert "Copyright (c)" in text and "Permission is hereby granted" in text


def lists(entries: list[tuple], securities: list[tuple]) -> tuple[str, str]:
    """(ticker, start, end) of the index, and (ticker, earlier tickers, first and last trading day) of securities."""
    return ("ticker,company,start_date,end_date\n" + "".join(f"{t},{t} Inc,{a},{b}\n" for t, a, b in entries),
            "ticker,category,relatedtickers,firstpricedate,lastpricedate,permaticker\n" + "".join(
                f"{t},Domestic Common Stock,{old},{a},{b},{i}\n" for i, (t, old, a, b) in enumerate(securities, 1)))


SINCE, STILL = "1990-01-02", "2026-12-24"
CASES = {
    "a new ticker": (
        [("OLD", "2000-01-03", "2018-05-01"), ("NEW", "2018-05-01", "")], [("NEW", "OLD", SINCE, STILL)],
        [("NEW", "NEW", "2018-05-01", "2025-12-31"), ("NEW", "OLD", "2013-10-01", "2018-04-30")]),
    "a ticker used again after its owner stopped trading": (
        [("ABC", "2000-01-03", "")], [("ABC1", "", SINCE, "2017-01-13"), ("ABC", "XYZ", SINCE, STILL)],
        [("ABC", "ABC", "2017-01-14", "2025-12-31"), ("ABC-2017", "ABC", "2013-10-01", "2017-01-13")]),
    "a ticker handed over by a company that moved to another": (
        [("ABC", "2000-01-03", ""), ("MOVED", "2020-03-03", "")],
        [("MOVED", "ABC", SINCE, STILL), ("ABC", "", "2017-05-12", STILL)],
        [("ABC", "ABC", "2020-03-03", "2025-12-31"), ("MOVED", "ABC", "2013-10-01", "2020-03-02"),
         ("MOVED", "MOVED", "2020-03-03", "2025-12-31")]),
    "a company that left the market, and another with the same name": (
        [("ABC", "2000-01-03", "2015-03-23"), ("XYZ", "2000-01-03", "2015-06-15"), ("ABC", "2015-06-15", "")],
        [("ABC1", "", SINCE, "2015-03-16"), ("ABC", "XYZ", SINCE, STILL)],
        [("ABC", "ABC", "2015-06-15", "2025-12-31"), ("ABC", "XYZ", "2013-10-01", "2015-06-14"),
         ("ABC-2015", "ABC", "2013-10-01", "2015-03-22")]),
    "two share classes": (
        [("AB.A", "2000-01-03", ""), ("AB.B", "2016-01-04", "2020-01-02")],
        [("AB.A", "AB.B", SINCE, STILL), ("AB.B", "AB.A", SINCE, STILL)],
        [("AB.A", "AB.A", "2013-10-01", "2025-12-31"), ("AB.B-2020", "AB.B", "2016-01-04", "2020-01-01")]),
    "nothing after 2025 is looked at": (
        [("ABC", "2000-01-03", "2026-07-01"), ("LATE", "2026-07-01", "")],
        [("ABC", "", SINCE, "2026-06-30"), ("LATE", "", SINCE, STILL)],
        [("ABC", "ABC", "2013-10-01", "2025-12-31")]),
}


@pytest.mark.parametrize("entries, securities, expected", CASES.values(), ids=CASES.keys())
def test_the_script_finds_who_had_a_ticker(entries, securities, expected, monkeypatch):
    monkeypatch.setattr(builder, "DATES", {})
    table, private = builder.build(*lists(entries, securities))
    found = [(r.security, r.ticker, str(r.first_day.date()), str(r.last_day.date())) for r in table.itertuples()]
    assert sorted(found) == sorted(expected)
    assert private["last_trade"].max() <= pd.Timestamp(2025, 12, 31)


def test_a_wrong_date_in_the_list_is_corrected_on_both_sides(monkeypatch):
    monkeypatch.setattr(builder, "DATES", {("NEW", pd.Timestamp(2018, 5, 1)): pd.Timestamp(2018, 5, 2)})
    table, _ = builder.build(*lists(*CASES["a new ticker"][:2]))
    assert table.set_index("ticker").loc["NEW", "first_day"] == table.set_index("ticker").loc["OLD", "last_day"] + DAY
    assert table["first_day"].max() == pd.Timestamp(2018, 5, 2)


def test_an_entry_without_a_company_stops_the_script(monkeypatch):
    monkeypatch.setattr(builder, "DATES", {})
    with pytest.raises(SystemExit, match="nobody found for ABC"):
        builder.build(*lists([("ABC", "2000-01-03", "")], [("XYZ", "", SINCE, STILL)]))


@pytest.mark.parametrize("old_until, listed, new_history, expected", [
    ("2018-05-01", "2018-05-02", True, ("alpaca", True)),
    ("2018-05-02", "2018-05-02", True, ("alpaca", False)),            # the list is early, the old ticker still in use
    ("2018-04-30", "2018-05-02", True, ("none", False)),              # the list is late
    ("2018-05-01", "2018-05-02", False, ("none", True)),              # no source has prices from before
])
def test_a_ticker_change_is_proved_with_prices(old_until, listed, new_history, expected, monkeypatch):
    prices = {d: 10 + i for i, d in enumerate(sessions(date(2018, 4, 2), date(2018, 5, 31)))}

    def closes(ticker, as_of, days):
        changed = pd.Timestamp(old_until) + DAY
        if ticker == "OLD":
            return pd.Series({d: prices[d] for d in days if as_of < changed}, dtype=float)
        return pd.Series({d: prices[d] for d in days if new_history or d >= changed}, dtype=float)

    class Nothing:
        def fetch(self, *_):
            raise builder.NoData("nothing")
    monkeypatch.setattr(builder, "closes", closes)
    monkeypatch.setattr(builder, "open_provider", lambda _: Nothing())
    table = pd.DataFrame({"security": ["NEW", "NEW"], "ticker": ["OLD", "NEW"], "company": ["", ""],
                          "first_day": pd.to_datetime(["2016-01-04", listed]),
                          "last_day": pd.to_datetime([pd.Timestamp(listed) - DAY, "2025-12-31"])})
    change = next(builder.changes(table).itertuples())
    result = builder.prove(change, {"NEW": "NEW"})
    assert (result["proof"], result["date"]) == expected


def test_a_company_that_came_back_with_another_ticker_is_proved_as_well():
    table = members()
    found = builder.changes(table).set_index("ticker")
    assert found.loc["KDP", "old"] == "DPS" and found.loc["KDP", "first_day"] > found.loc["KDP", "old_last_day"] + DAY
    assert found["first_day"].is_monotonic_increasing and found["first_day"].min() == pd.Timestamp(2016, 1, 15)
