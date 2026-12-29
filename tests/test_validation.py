"""Every rule repairs its fault, and every check finds an error planted on purpose. All prices are invented."""

import re
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from invented import CHANGE, DAYS, PAID, SPLIT, adjusted, answer, listed, snapshots

from sharpee import cli
from sharpee.config import ROOT, load_settings
from sharpee.ingestion import Download
from sharpee.ingestion.provider import AUCTIONS
from sharpee.ingestion.securities import known
from sharpee.validation import validate as whole
from sharpee.validation.calendar import sessions
from sharpee.validation.checks import CHECKS, Company, doubts
from sharpee.validation.rules import assume_loss, clean, comparable, divided, official, paid, trading_days

LIMITS = load_settings().validation
SATURDAY = pd.Timestamp(2021, 4, 10)
NOTHING = listed()                   # no rows


def company(prices=lambda p: p, actions=lambda a: a, other=answer, last=DAYS[-1]) -> Company:
    good = answer()
    after = Download(official(trading_days(prices(good.prices)), LIMITS.min_auction),
                     actions(good.actions.assign(source="alpaca")))
    return Company(after, [DAYS[0], CHANGE], DAYS[0], last, other and other())


def put(day, column, change):
    """A change to one price, or to all from a day on."""
    def planted(prices):
        prices = prices.copy()
        prices.loc[day, column] = change(prices.loc[day, column])
        return prices
    return planted


def test_a_good_company_raises_no_doubts():
    assert doubts(company(), LIMITS).empty
    assert doubts(company(other=None), LIMITS).empty


ALONE = {"other": None}
LEVEL = ["high", "low", "close", "auction_open", "auction_close"]
PLANTED = {
    "a missing day": ("missing day", DAYS[20], "no price", {"prices": lambda p: p.drop(DAYS[20])}),
    "a missing week": ("missing day", DAYS[20], "5 trading days in a row", {"prices": lambda p: p.drop(DAYS[20:25])}),
    "a late start": ("missing day", DAYS[0], "3 trading days in a row", {"prices": lambda p: p.drop(DAYS[:3])}),
    "a filled day": ("missing day", DAYS[20], "no price", {"prices": put(DAYS[20], "volume", lambda v: 0)}),
    "a price on a Saturday": ("closed day", SATURDAY, "without trading", {
        "prices": lambda p: pd.concat([p, p.loc[[DAYS[28]]].set_axis([SATURDAY])]).sort_index()}),
    "a price of zero": ("invalid price", DAYS[20], "not above zero", {
        "prices": put(DAYS[20], "auction_close", lambda c: 0.0)}),
    "a missing close": ("invalid price", DAYS[20], "no closing price", {
        "prices": put(DAYS[20], ["close", "auction_close"], lambda c: np.nan)}),
    "high and low swapped": ("invalid price", DAYS[20], "highest price is below", {
        "prices": put(DAYS[20], ["high", "low"], lambda p: p.to_numpy()[::-1])}),
    "an open outside the day": ("invalid price", DAYS[20], "open lies outside", {
        "prices": put(DAYS[20], "auction_open", lambda c: c * 1.05)}),
    "half a day of data": ("odd volume", DAYS[20], "of the usual volume", {
        "prices": put(DAYS[20], "volume", lambda v: v * 0.02)}),
    "a jump": ("jump", DAYS[50], "a move of +4", {
        "prices": put(slice(DAYS[50], None), LEVEL, lambda c: c * 1.4), **ALONE}),
    "a jump that only one source has": ("jump", DAYS[50], "a move of +4", {
        "prices": put(slice(DAYS[50], None), LEVEL, lambda c: c * 1.4)}),
    "a split that nobody lists": ("jump", SPLIT, "a move of -5", {"actions": lambda a: a[a["kind"] != "split"],
                                                                 **ALONE}),
    "a close that comes back": ("reversal", DAYS[20], "the close is", {
        "prices": put(DAYS[20], ["high", "auction_close"], lambda c: c * 1.2), **ALONE}),
    "one on days without an opening price": ("reversal", DAYS[20], "the close is", {
        "prices": lambda p: put(DAYS[20], ["high", "auction_close"], lambda c: c * 1.2)(p.assign(auction_open=np.nan)),
        **ALONE}),
    "an open that comes back": ("reversal", DAYS[20], "the open is", {
        "prices": put(DAYS[20], ["low", "auction_open"], lambda c: c * 0.8)}),
    "a split that never happened": ("wrong split", DAYS[20], "a split of 1.3 leaves a move of", {
        "actions": lambda a: pd.concat([a, listed((DAYS[20], "split", 1.3))]), **ALONE}),
    "a spin-off by its number of shares alone": ("wrong split", DAYS[20], "a spin-off whose value nobody lists", {
        "actions": lambda a: pd.concat([a, listed((DAYS[20], "spin_off", np.nan))]), **ALONE}),
    "a spin-off at a wrong value": ("wrong split", DAYS[20], "a spin-off worth $20 leaves a move of +4", {
        "actions": lambda a: pd.concat([a, listed((DAYS[20], "spin_off", 20))]), **ALONE}),
    "a small split that never happened": ("return", DAYS[20], "a total return +5", {
        "actions": lambda a: pd.concat([a, listed((DAYS[20], "split", 1.05))])}),
    "a missing split": ("return", SPLIT, "a total return -49", {"actions": lambda a: a[a["kind"] != "split"]}),
    "a missing dividend": ("return", PAID, "a total return -0.6% from", {
        "actions": lambda a: a[a["kind"] != "dividend"]}),
    "another company under the new ticker": ("ticker change", CHANGE, "on the first day under a new ticker", {
        "prices": put(slice(CHANGE, None), LEVEL, lambda c: c * 0.8), **ALONE}),
    "an early end": ("delisting", DAYS[-5], "end 4 trading days before", {"prices": lambda p: p.iloc[:-4]}),
    "a late end": ("delisting", DAYS[-1], "go on for 3 trading days after", {"last": DAYS[-4]}),
    "a company that left for an unknown price": ("delisting", DAYS[-1], "nobody has looked up what its shares", {
        "actions": lambda a: assume_loss(Download(answer().prices, a), -0.3).actions}),
    "a wrong close": ("difference", DAYS[20], "+2.0% from the second source", {
        "prices": put(DAYS[20], "auction_close", lambda c: c * 1.02)}),
    "wrong closes for a week": ("difference", DAYS[20], "on 5 days in a row", {
        "prices": put(slice(DAYS[20], DAYS[24]), "auction_close", lambda c: c * 1.02)}),
}


@pytest.mark.parametrize("check, day, reason, change", PLANTED.values(), ids=PLANTED.keys())
def test_a_planted_error_is_found(check, day, reason, change):
    found = doubts(company(**change), LIMITS)
    found = found[found["check"] == check]
    assert found["date"].iloc[0] == day and reason in found["reason"].iloc[0]
    assert found["date"].iloc[-1] <= day + pd.Timedelta(days=1)             # a price that comes back jumps twice


def test_every_check_has_a_planted_error():
    assert {check for check, *_ in PLANTED.values()} == set(CHECKS)


def test_the_page_on_data_checks_names_every_check_and_its_limit():
    page = (ROOT / "docs" / "data_checks.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| ([^|]+) \| ([^|]+) \|$", page[page.index("## Checks"):], re.M))
    assert {name.lower() for name in rows} >= set(CHECKS) and f"less than ${LIMITS.min_auction:,.0f} was traded" in page
    for name, limit in {"Invalid price": LIMITS.max_outside, "Odd volume": LIMITS.min_volume, "Jump": LIMITS.max_move,
                        "Reversal": LIMITS.max_reversal, "Wrong split": LIMITS.max_split_move,
                        "Return": LIMITS.max_difference, "Ticker change": LIMITS.max_ticker_move,
                        "Difference": LIMITS.max_difference}.items():
        assert f"{limit * 100:g}%" in rows[name]
    assert f"−{-LIMITS.unknown_final:.0%} is assumed" in page


def test_a_move_that_both_sources_have_raises_no_doubt():
    crash = put(slice(DAYS[50], None), [*LEVEL, "adj_close"], lambda c: c * 0.6)

    def other():
        good = answer()
        return Download(crash(good.prices), good.actions)
    assert doubts(company(prices=crash, other=other), LIMITS).empty
    assert list(doubts(company(prices=crash, other=None), LIMITS)["check"]) == ["jump"]


def test_a_return_in_our_own_table_is_not_doubted():
    found = company(actions=lambda a: a[a["kind"] != "dividend"])
    assert len(doubts(found, LIMITS)) == 1 and doubts(replace(found, settled=(PAID,)), LIMITS).empty


def test_one_day_of_difference_in_the_last_trading_day_is_normal():
    assert doubts(company(prices=lambda p: p.iloc[:-1]), LIMITS).empty and doubts(company(last=DAYS[-2]), LIMITS).empty


def test_open_and_close_are_the_auctions_and_never_a_guess():
    prices = answer().prices
    prices.loc[DAYS[3], ["auction_open", "auction_open_size"]] = np.nan                 # no auction
    prices.loc[DAYS[4], "auction_open_size"] = 100                                      # one on a side exchange
    prices.loc[DAYS[5], ["auction_close", "auction_close_size"]] = np.nan
    found = official(prices, LIMITS.min_auction)
    assert found.index[found["open"].isna()].tolist() == [DAYS[3], DAYS[4]]
    assert (found["open"].drop(DAYS[3:5]) == prices["auction_open"].drop(DAYS[3:5])).all()
    assert found["close"].equals(prices["close"])                                       # the last trade stands in


def test_a_day_without_volume_is_no_trading_day():
    prices = answer().prices
    prices.loc[DAYS[3], "volume"], prices.loc[DAYS[4], "volume"] = 0, np.nan
    assert trading_days(prices).index.equals(DAYS.delete([3, 4]))


DAY = DAYS[10]
ONE_DAY = {
    "one that is listed twice": ([0.01, 0.01], [0.01], 0.01),                   # GE in June 2021
    "two real ones of the same size": ([0.15, 0.15], [0.30], 0.30),             # Ford in February 2025
    "a part beside the total": ([0.075, 0.15], [0.15], 0.15),                   # Freeport
    "a regular and a variable one": ([0.58, 0.20], [0.78], 0.78),               # ConocoPhillips
    "the same amount, and no second source": ([0.01, 0.01], [], 0.01),
    "different amounts, and no second source": ([0.15, 0.41], [], 0.56),        # Coterra
    "a single one that differs": ([0.75], [1.02], 0.75),
    "one after Irish tax": ([0.3825], [0.51], 0.51),
    "one after Irish tax, rounded by Yahoo": ([0.226875], [0.303], 0.303),       # Smurfit Westrock
    "one after Dutch tax": ([0.8619], [1.014], 1.014),
}


@pytest.mark.parametrize("mine, others, right", ONE_DAY.values(), ids=ONE_DAY.keys())
def test_dividends_on_one_day(mine, others, right):
    lists = [listed(*((DAY, "dividend", value) for value in values), (SPLIT, "split", 2)) for values in (mine, others)]
    found = paid(*lists)
    assert found["kind"].tolist() == ["dividend"] and found["value"].tolist() == pytest.approx([right])


def test_a_dividend_that_only_yahoo_lists_counts_unless_alpaca_has_it_days_apart():
    mine = listed((DAYS[2], "dividend", 0.3), (DAYS[50], "dividend", 0.3))
    found = paid(mine, listed((DAYS[1], "dividend", 0.3), (DAYS[25], "dividend", 0.4)))
    assert found["value"].to_dict() == {DAYS[2]: 0.3, DAYS[25]: 0.4, DAYS[50]: 0.3}
    assert found["source"].to_dict() == {DAYS[2]: "alpaca", DAYS[25]: "yfinance", DAYS[50]: "alpaca"}


# what Alpaca and Yahoo list, and the kind and value that count. The price before is $80
RATIOS = {
    "a real split": ([("split", 4)], [4], ("split", 4)),
    "one that only Yahoo lists": ([], [4], ("split", 4)),
    "one that only Alpaca lists": ([("split", 0.05)], [], ("split", 0.05)),
    "a spin-off as a ratio": ([("split", 1.25001)], [1.25001], ("spin_off", 16.0005)),
    "one that only Yahoo lists as such": ([], [1.6001], ("spin_off", 30.0031)),
    "one that Alpaca lists by its shares": ([("spin_off", 0.5)], [1.6001], ("spin_off", 30.0031)),
    "one with a value that nobody lists": ([("spin_off", 0.5)], [], ("spin_off", np.nan)),
    "an uneven reverse split": ([("split", 0.97165)], [0.971], ("split", 0.971)),
}


@pytest.mark.parametrize("mine, others, right", RATIOS.values(), ids=RATIOS.keys())
def test_splits_are_told_from_spin_offs_which_are_stored_in_dollars(mine, others, right):
    found = divided(listed(*((DAY, *entry) for entry in mine)), listed(*((DAY, "split", ratio) for ratio in others)),
                    pd.Series(80.0, DAYS))
    assert found["kind"].tolist() == [right[0]] and found["value"].tolist() == pytest.approx([right[1]], nan_ok=True)


def test_our_own_table_overrules_both_sources():
    own = listed((PAID, "dividend", 0), (DAYS[20], "spin_off", 5), (SPLIT, "split", 1), (DAYS[40], "dividend", 0.1),
                 (DAYS[-1], "final", 0))
    lists = listed((DAYS[5], "dividend", 0.2), (PAID, "dividend", 0.3), (DAYS[20], "split", 1.07), (SPLIT, "split", 2),
                   (SPLIT, "dividend", 0.4))
    found = clean(Download(answer().prices, lists), None, own, LIMITS.min_auction)[0].actions
    assert [(day, kind, value) for day, kind, value, _ in found.itertuples()] == [
        (DAYS[5], "dividend", 0.2), (DAYS[20], "spin_off", 5), (SPLIT, "dividend", 0.4), (DAYS[40], "dividend", 0.1),
        (DAYS[-1], "final", 0)]
    assert found["source"].tolist() == ["alpaca", "own", "alpaca", "own", "own"]


def test_our_own_table_can_correct_a_closing_price():
    """On 13 March 2020, Royal Caribbean was halted, and one small trade after the end is Alpaca's close."""
    own = listed((DAYS[20], "close", 12.34), (DAYS[20], "dividend", 0.5))
    found = clean(answer(), None, own, LIMITS.min_auction)[0]
    assert found.prices["close"][DAYS[20]] == 12.34 and found.actions["value"].tolist() == [0.3, 0.5, 2]
    assert found.prices["close"].drop(DAYS[20]).equals(answer().prices["auction_close"].drop(DAYS[20]))


def test_the_second_source_is_made_comparable():
    found = comparable(adjusted(later=4), answer())
    assert np.allclose(found.prices["close"], answer().prices["close"], atol=0.01)
    assert found.actions["value"].tolist() == pytest.approx([0.3, 2])
    other = adjusted()
    other.prices["close"] = np.linspace(20, 90, len(DAYS))
    assert comparable(other, answer()) is None


def test_the_years_before_alpaca_come_from_yahoo_without_an_opening_price():
    early = sessions(date(2015, 12, 1), date(2016, 1, 29))
    before, prices = early < "2016-01-01", answer(early).prices
    alpaca = Download(prices[~before], listed())
    yahoo = Download(prices.assign(**dict.fromkeys(AUCTIONS, np.nan)), listed())
    found = clean(alpaca, yahoo, NOTHING, LIMITS.min_auction)[0].prices
    assert found.index.equals(early) and before.sum() == 22
    assert found["open"].isna().tolist() == before.tolist() and found["close"].notna().all()
    assert clean(None, yahoo, NOTHING, LIMITS.min_auction)[0].prices.index.equals(early[before])
    data, other = clean(alpaca, None, NOTHING, LIMITS.min_auction)
    assert data.prices.index.equals(early[~before]) and other is None


def test_the_years_of_another_company_are_left_out():
    """Until 2016, Yahoo's Johnson Controls is Tyco. The two become one company later, so the last days agree."""
    early = sessions(date(2015, 12, 1), date(2016, 5, 31))
    prices, merger = answer(early).prices, early[80]
    drift = np.where(early < merger, np.linspace(0.8, 1.2, len(early)), 1)
    another = prices.assign(close=prices["close"] * drift, **dict.fromkeys(AUCTIONS, np.nan))
    alpaca = Download(prices[early >= "2016-01-01"], NOTHING)
    found = clean(alpaca, Download(another, listed((early[3], "dividend", 0.2))), NOTHING, LIMITS.min_auction)[0]
    assert found.prices.index[0] == pd.Timestamp(2016, 1, 4) and found.actions.empty


@pytest.fixture
def two(tmp_path):
    """AAPL has a wrong price at Alpaca, META a double dividend, and SNDK was not in the index then."""
    good = answer()
    bad = Download(put(DAYS[20], "auction_close", lambda c: c * 1.02)(good.prices), good.actions)
    double = Download(good.prices, pd.concat([good.actions, good.actions.iloc[[0]]]))
    return snapshots(tmp_path, alpaca={"AAPL": bad, "META": double, "SNDK": bad, "SPY": good},
                     yfinance=dict.fromkeys(["AAPL", "META", "SNDK", "SPY"], adjusted()))


@pytest.mark.parametrize("security, day, right", [
    ("SPY", "2013-10-01", True), ("AMD", "2013-10-01", True),                   # the benchmark, and a development stock
    ("MRNA", "2019-04-25", True), ("MRNA", "2019-04-24", False),                # 564 trading days before it joined
    ("TWTR-2022", "2022-10-28", True), ("TWTR-2022", "2022-11-01", False)])
def test_which_days_a_later_step_reads(security, day, right):
    table = pd.DataFrame({"security": [security], "date": pd.DatetimeIndex([day]).as_unit("us")})
    assert whole.used(table).tolist() == [right]


def test_an_explanation_belongs_to_one_doubt_or_to_a_whole_day(tmp_path, monkeypatch):
    path = tmp_path / "explained.csv"
    path.write_text("security,date,check,explanation\nAAPL,2021-03-01,jump,real\n*,2021-03-02,jump,a crash\n")
    monkeypatch.setattr(whole, "EXPLAINED", path)
    table = pd.DataFrame([("AAPL", DAYS[0], "jump"), ("AAPL", DAYS[0], "reversal"), ("KO", DAYS[0], "jump"),
                          ("KO", DAYS[1], "jump"), ("AAPL", DAYS[1], "jump")], columns=["security", "date", "check"])
    assert whole.explain(table).tolist() == ["real", "", "", "a crash", "a crash"]


def test_the_written_explanations_are_in_order():
    table = pd.read_csv(whole.EXPLAINED)
    assert set(table["security"]) <= {*known(), "*"} and set(table["check"]) <= set(CHECKS)
    assert not table.duplicated(["security", "date", "check"]).any() and table["explanation"].str.len().min() > 10
    assert table.sort_values(["date", "check", "security"]).index.is_monotonic_increasing
    assert pd.to_datetime(table["date"]).isin(sessions(date(2013, 10, 1), date(2025, 12, 31))).all()


def test_two_downloads_are_checked_together(two):
    good, found = whole.validate(*two, LIMITS)
    assert found["date"].dtype == DAYS.dtype
    assert list(good) == ["AAPL", "META", "SNDK", "SPY"]
    assert good["META"].actions["value"].tolist() == [0.3, 2] and good["SPY"].prices["open"].notna().all()
    assert [tuple(row) for row in found[["security", "date", "check", "used"]].to_numpy()] == [
        ("AAPL", DAYS[20], "difference", True), ("SNDK", DAYS[20], "difference", False)]


def test_a_company_that_left_for_an_unknown_price_ends_with_a_loss(tmp_path):
    good, last = answer(), DAYS[-6]
    gone = Download(good.prices.loc[:last], good.actions)
    alpaca, yahoo = snapshots(tmp_path, alpaca={"TWTR-2022": gone, "CHK-2018": gone, "SPY": good},
                              yfinance={"TWTR-2022": None, "CHK-2018": None, "SPY": adjusted()})
    for table in (alpaca.tickers, yahoo.tickers):
        table.loc[table["security"] != "SPY", "last_trade"] = last
    companies, found = whole.validate(alpaca, yahoo, LIMITS)
    final = companies["TWTR-2022"].actions.iloc[-1]
    assert final.name == DAYS[-5] and final["kind"] == "final" and final["source"] == "assumed"
    assert final["value"] == pytest.approx(0.7 * good.prices["close"][last])
    assert found[["security", "date", "check"]].to_numpy().tolist() == [["TWTR-2022", last, "delisting"]]
    assert "final" not in set(companies["CHK-2018"].actions["kind"])            # out of the index, so nobody held it


def test_our_own_table_ends_a_halted_company_and_a_spin_off_without_a_value_is_left_out(tmp_path, monkeypatch):
    good, last = answer(), DAYS[-6]                                             # but it left the market on the last day
    halted = Download(good.prices.loc[:last], good.actions)
    parent = Download(good.prices, pd.concat([good.actions, listed((DAYS[20], "spin_off", 0.5))]))
    pair = snapshots(tmp_path, alpaca={"AAPL": parent, "TWTR-2022": halted, "SPY": good},
                     yfinance={"AAPL": None, "TWTR-2022": None, "SPY": adjusted()})
    own = listed((DAYS[-5], "final", 1.5)).assign(security="TWTR-2022")
    monkeypatch.setattr(whole, "looked_up", lambda: own)
    companies, found = whole.validate(*pair, LIMITS)
    assert companies["TWTR-2022"].actions["value"].tolist() == [0.3, 2, 1.5]
    assert companies["AAPL"].actions["value"].tolist() == [0.3, 2]
    assert found[["security", "date", "check"]].to_numpy().tolist() == [["AAPL", DAYS[20], "wrong split"]]


def test_the_command(two, monkeypatch, capsys):
    monkeypatch.setattr(cli, "open_snapshot", {s.manifest["id"]: s for s in two}.get)
    assert cli.main(["check", *(s.manifest["id"] for s in two)]) == 0
    out = capsys.readouterr().out
    assert f"AAPL          {DAYS[20]:%Y-%m-%d}  difference      +2.0% from the second source" in out
    assert "SNDK" not in out
    assert out.endswith("1 new doubts on days that are used, 0 explained ones, and 1 on other days\n")
    assert f"4 companies, {4 * len(DAYS)} daily prices" in out
