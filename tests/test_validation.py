"""Every rule repairs its fault, and every check finds an error planted on purpose. All prices are invented."""

import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

from sharpee import cli
from sharpee.config import ROOT, load_settings
from sharpee.ingestion import Download, securities
from sharpee.ingestion.provider import AUCTIONS, PRICES
from sharpee.ingestion.snapshots import save
from sharpee.ingestion.tables import rows
from sharpee.validation import validate as whole
from sharpee.validation.calendar import sessions
from sharpee.validation.checks import CHECKS, Company, doubts
from sharpee.validation.rules import clean, comparable, official, paid, trading_days

LIMITS = load_settings().validation
DAYS = sessions(date(2021, 3, 1), date(2021, 5, 28))
SPLIT, CHANGE = DAYS[30], DAYS[45]                    # 2 for 1, and a new ticker
SATURDAY = pd.Timestamp(2021, 4, 10)


def listed(*entries) -> pd.DataFrame:
    """Corporate actions from (day, kind, value)."""
    return pd.DataFrame({"kind": [kind for _, kind, _ in entries], "value": [float(value) for *_, value in entries]},
                        pd.DatetimeIndex([day for day, *_ in entries], name="date").as_unit("us"))


def answer(days=DAYS) -> Download:
    """A quiet company. The first trade of the day is always 1% off the opening auction."""
    random = np.random.default_rng(3)
    close = pd.Series(50 * np.cumprod(1 + random.normal(0, 0.01, len(days))), days).round(2)
    close[days >= SPLIT] = (close[days >= SPLIT] / 2).round(2)
    start = (close * (1 + random.normal(0, 0.003, len(days)))).round(2)
    prices = pd.DataFrame({
        "open": start * 1.01, "high": close * 1.02, "low": close * 0.98, "close": close,
        "volume": 1e6 * random.uniform(0.7, 1.4, len(days)), "adj_close": close, "auction_open": start,
        "auction_open_size": 20_000.0, "auction_close": close, "auction_close_size": 200_000.0}, days)
    return Download(prices[PRICES], listed((DAYS[10], "dividend", 0.3), (SPLIT, "split", 2)))


def company(prices=lambda p: p, actions=lambda a: a, other=answer, last=DAYS[-1]) -> Company:
    good = answer()
    after = Download(official(trading_days(prices(good.prices)), LIMITS.min_auction), actions(good.actions))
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
    "a small split that never happened": ("wrong split", DAYS[20], "only the first source lists, 1.05", {
        "actions": lambda a: pd.concat([a, listed((DAYS[20], "split", 1.05))])}),
    "a missing split": ("wrong split", SPLIT, "only the second source lists, 2", {
        "actions": lambda a: a[a["kind"] != "split"]}),
    "another company under the new ticker": ("ticker change", CHANGE, "on the first day under a new ticker", {
        "prices": put(slice(CHANGE, None), LEVEL, lambda c: c * 0.8), **ALONE}),
    "an early end": ("delisting", DAYS[-5], "end 4 trading days before", {"prices": lambda p: p.iloc[:-4]}),
    "a late end": ("delisting", DAYS[-1], "go on for 3 trading days after", {"last": DAYS[-4]}),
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
                        "Ticker change": LIMITS.max_ticker_move, "Difference": LIMITS.max_difference}.items():
        assert f"{limit * 100:g}%" in rows[name]


def test_a_move_that_both_sources_have_raises_no_doubt():
    crash = put(slice(DAYS[50], None), LEVEL, lambda c: c * 0.6)

    def other():
        good = answer()
        return Download(crash(good.prices), good.actions)
    assert doubts(company(prices=crash, other=other), LIMITS).empty
    assert list(doubts(company(prices=crash, other=None), LIMITS)["check"]) == ["jump"]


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
TWICE = {
    "one that is listed twice": ([0.01, 0.01], [0.01], 0.01),                   # GE in June 2021
    "two real ones of the same size": ([0.15, 0.15], [0.30], 0.30),             # Ford in February 2025
    "a part beside the total": ([0.075, 0.15], [0.15], 0.15),                   # Freeport
    "a regular and a variable one": ([0.58, 0.20], [0.78], 0.78),               # ConocoPhillips
    "the same amount, and no second source": ([0.01, 0.01], [], 0.01),
    "different amounts, and no second source": ([0.15, 0.41], [], 0.56),        # Coterra
    "a single one that differs": ([0.75], [1.00], 0.75),
}


@pytest.mark.parametrize("mine, others, right", TWICE.values(), ids=TWICE.keys())
def test_dividends_on_one_day(mine, others, right):
    actions = listed(*((DAY, "dividend", value) for value in mine), (SPLIT, "split", 2))
    other = Download(answer().prices, listed(*((DAY, "dividend", value) for value in others)))
    for second in [other] if others else [other, None]:
        found = paid(actions, second)
        assert found["kind"].tolist() == ["dividend", "split"] and found["value"].tolist() == pytest.approx([right, 2])


def adjusted(later: float = 1.0) -> Download:
    """The same company from Yahoo, which divides the past by later splits."""
    good, factor = answer(), np.where(DAYS < SPLIT, 2, 1) * later
    prices = good.prices.assign(**{column: good.prices[column] / factor for column in ("open", "high", "low", "close")},
                                volume=good.prices["volume"] * factor)
    prices[AUCTIONS] = np.nan
    return Download(prices, good.actions.assign(value=[0.3 / 2 / later, 2]))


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
    found = clean(alpaca, yahoo, LIMITS.min_auction)[0].prices
    assert found.index.equals(early) and before.sum() == 22
    assert found["open"].isna().tolist() == before.tolist() and found["close"].notna().all()
    assert clean(None, yahoo, LIMITS.min_auction)[0].prices.index.equals(early[before])
    data, other = clean(alpaca, None, LIMITS.min_auction)
    assert data.prices.index.equals(early[~before]) and other is None


def snapshots(folder, **answers) -> tuple:
    """Two saved downloads, from the answers of each source by company."""
    found = []
    for source, companies in answers.items():
        prices, actions = (pd.concat(tables, ignore_index=True) for tables in zip(
            *(rows(security, source, download) for security, download in companies.items()), strict=True))
        tickers = pd.DataFrame({"security": list(companies), "ticker": "X", "first_day": DAYS[0], "last_day": DAYS[-1]})
        about = {"first": DAYS[0].date(), "last": DAYS[-1].date()}
        found.append(save(source, {"prices": prices, "actions": actions, "tickers": tickers}, {}, about, folder))
    return tuple(found)


@pytest.fixture
def two(tmp_path, monkeypatch):
    """AAPL has a wrong price at Alpaca, META a double dividend, and SNDK was not in the index then."""
    monkeypatch.setattr(securities, "listed", lambda: pd.DataFrame(
        {"first_trade": DAYS[0], "last_trade": DAYS[-1]}, ["AAPL", "META", "SNDK"]))
    monkeypatch.setattr(whole, "listed", securities.listed)
    good = answer()
    bad = Download(put(DAYS[20], "auction_close", lambda c: c * 1.02)(good.prices), good.actions)
    double = Download(good.prices, pd.concat([good.actions, good.actions.iloc[[0]]]))
    return snapshots(tmp_path, alpaca={"AAPL": bad, "META": double, "SNDK": bad, "SPY": good},
                     yfinance={"AAPL": adjusted(), "META": adjusted(), "SNDK": adjusted(), "SPY": adjusted()})


def test_doubts_about_the_benchmark_are_shown():
    table = pd.DataFrame({"security": ["SPY", "SNDK"], "date": DAYS[:2]})
    assert whole._in_index(table).tolist() == [True, False]


def test_two_downloads_are_checked_together(two):
    good, found = whole.validate(*two, LIMITS)
    assert found["date"].dtype == DAYS.dtype
    assert list(good) == ["AAPL", "META", "SNDK", "SPY"]
    assert good["META"].actions["value"].tolist() == [0.3, 2] and good["SPY"].prices["open"].notna().all()
    assert [tuple(row) for row in found[["security", "date", "check", "in_index"]].to_numpy()] == [
        ("AAPL", DAYS[20], "difference", True), ("SNDK", DAYS[20], "difference", False)]


def test_the_command(two, monkeypatch, capsys):
    monkeypatch.setattr(cli, "open_snapshot", {s.manifest["id"]: s for s in two}.get)
    assert cli.main(["check", *(s.manifest["id"] for s in two)]) == 0
    out = capsys.readouterr().out
    assert f"AAPL          {DAYS[20]:%Y-%m-%d}  difference      +2.0% from the second source" in out
    assert "SNDK" not in out and out.endswith("1 doubts on days in the index, and 1 on others\n")
    assert f"4 companies, {4 * len(DAYS)} daily prices" in out
