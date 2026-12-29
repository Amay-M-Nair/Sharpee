"""Every source answers in one form, never for closed days, and tells "nothing" from "failed". Prices are invented."""

import json
import subprocess
from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests
import yfinance as yf

from sharpee import cli
from sharpee.config import ROOT, ConfigError
from sharpee.ingestion import SOURCES, Download, MissingKey, NoData, Provider, ProviderError, alpaca, open_provider
from sharpee.ingestion.keys import read_key
from sharpee.ingestion.provider import ACTIONS, PRICES, BrokenAnswer

FIRST, LAST = date(2021, 3, 1), date(2021, 3, 3)
DAYS = pd.DatetimeIndex(["2021-03-01", "2021-03-02", "2021-03-03"], name="date")


@pytest.fixture(scope="session", autouse=True)
def own_yfinance_cache(tmp_path_factory):
    """Test processes that share yfinance's cache can lock each other out."""
    yf.set_tz_cache_location(str(tmp_path_factory.mktemp("yfinance")))


class Internet(requests.Session):
    """Answers from a function, and remembers every question."""

    def __init__(self, answer):
        super().__init__()
        self.answer, self.asked = answer, []

    def get(self, url, params=None, **_):
        self.asked.append((url, dict(params or {})))
        status, content = self.answer(url, params or {})
        if isinstance(content, Exception):
            raise content
        response = requests.Response()
        response.status_code, response.url = status, url
        response._content = (content if isinstance(content, str) else json.dumps(content)).encode()
        return response


def connected(name, answer, monkeypatch) -> Provider:
    monkeypatch.setenv("ALPACA_KEY_ID", "PUBLIC-PART")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "SECRET-PART")
    monkeypatch.setattr(alpaca.time, "sleep", lambda _: None)
    source = open_provider(name)
    headers = source.session.headers
    source.session = Internet(answer)
    source.session.headers = headers
    return source


class Invented(Provider):
    name, split_adjusted = "invented", False

    def __init__(self, change=lambda prices, actions: (prices, actions)):
        prices = pd.DataFrame(10.0, index=DAYS, columns=PRICES)
        actions = pd.DataFrame({"kind": ["dividend"], "value": [0.5]}, index=DAYS[1:2])
        self.download, self.requests = Download(*change(prices, actions)), 0

    def _request(self, symbol, first, last, as_of):
        self.requests += 1
        return self.download


FAULTS = {
    "a day after the last": (lambda p, a: (p.set_axis(p.index + pd.Timedelta(days=1)), a), "outside the days asked"),
    "an action after the last": (lambda p, a: (p, a.set_axis(a.index + pd.Timedelta(days=9))), "outside the days"),
    "a time zone": (lambda p, a: (p.tz_localize("UTC"), a), "prices are not listed by day"),
    "a time of day": (lambda p, a: (p.set_axis(p.index + pd.Timedelta(hours=5)), a), "prices are not listed by day"),
    "another precision": (lambda p, a: (p.set_axis(p.index.as_unit("s")), a), "prices are not listed by day"),
    "the wrong order": (lambda p, a: (p[::-1], a), "prices are not in order"),
    "a day twice": (lambda p, a: (p.iloc[[0, 1, 1]], a), "a day appears twice"),
    "another column": (lambda p, a: (p.rename(columns={"open": "Open"}), a), "prices have the columns Open, high"),
    "text": (lambda p, a: (p.astype({"close": object}), a), "a price is not a number"),
    "no rows": (lambda p, a: (p.iloc[:0], a), "should have been reported as NoData"),
    "an unknown action": (lambda p, a: (p, a.assign(kind="merger")), "unknown kind of action: merger"),
    "a split of zero": (lambda p, a: (p, a.assign(value=0.0)), "an action has no positive value"),
}


@pytest.mark.parametrize("change, message", FAULTS.values(), ids=FAULTS.keys())
def test_an_answer_that_breaks_the_agreement_is_refused_and_comes_along(change, message):
    source = Invented(change)
    with pytest.raises(BrokenAnswer, match=message) as raised:
        source.fetch("ABC", FIRST, LAST)
    assert raised.value.download is source.download


def test_a_good_answer_is_passed_on_and_missing_prices_stay_missing():
    source = Invented(lambda p, a: (p.assign(open=[1.0, np.nan, 3.0]), a.iloc[:0]))
    download = source.fetch("ABC", FIRST, LAST)
    assert download is source.download and np.isnan(download.prices["open"].iloc[1])


def test_closed_days_are_refused_before_anything_is_sent(monkeypatch):
    for source in [Invented()] + [connected(name, lambda *_: 1 / 0, monkeypatch) for name in SOURCES]:
        with pytest.raises(ConfigError, match="2026-01-02 is closed"):
            source.fetch("ABC", FIRST, date(2026, 1, 2))
        with pytest.raises(ValueError, match="is after the last"):
            source.fetch("ABC", LAST, FIRST)
        assert not getattr(source, "requests", 0) and not getattr(getattr(source, "session", None), "asked", [])


def chart(**changes) -> dict:
    times = [int((day + pd.Timedelta(hours=9.5)).tz_localize("America/New_York").timestamp()) for day in DAYS]
    quote = {"open": [10.0, 11.0, 6.0], "high": [12.0, 12.0, 7.0], "low": [9.0, 10.0, 5.0], "close": [11.0, 11.5, 6.5],
             "volume": [100, 200, 300]}
    result = {"meta": {"currency": "USD", "symbol": "ABC", "instrumentType": "EQUITY", "priceHint": 2,
                       "exchangeTimezoneName": "America/New_York", "dataGranularity": "1d", "range": "",
                       "regularMarketPrice": 999.25, "regularMarketTime": 1800000000, "validRanges": ["1d", "max"]},
              "timestamp": times, "indicators": {"quote": [quote], "adjclose": [{"adjclose": [10.5, 11.25, 6.5]}]},
              "events": {"dividends": {str(times[1]): {"amount": 0.25, "date": times[1]}},
                         "splits": {str(times[2]): {"date": times[2], "numerator": 2.0, "denominator": 1.0,
                                                    "splitRatio": "2:1"}}}}
    return {"chart": {"result": [{**result, **changes}], "error": None}}


def yahoo(symbol, monkeypatch, status=200, content=None):
    """yfinance remembers its answers, so every test needs a symbol of its own."""
    def answer(url, _):
        return (status, chart() if content is None else content) if "/chart/" in url else (200, "crumb")
    source = connected("yfinance", answer, monkeypatch)
    return source, lambda: source.fetch(symbol, FIRST, LAST)


def test_yahoo_prices_and_actions(monkeypatch):
    source, fetch = yahoo("BRK.B", monkeypatch)
    download = fetch()
    expected = pd.DataFrame({"open": [10.0, 11.0, 6.0], "high": [12.0, 12.0, 7.0], "low": [9.0, 10.0, 5.0],
                             "close": [11.0, 11.5, 6.5], "volume": [100.0, 200.0, 300.0],
                             "adj_close": [10.5, 11.25, 6.5]}, index=DAYS).reindex(columns=PRICES)
    pd.testing.assert_frame_equal(download.prices, expected, check_freq=False)
    assert [(str(d.date()), k, v) for d, k, v in download.actions.itertuples()] == [
        ("2021-03-02", "dividend", 0.25), ("2021-03-03", "split", 2.0)]
    assert not (download.prices == 999.25).any(axis=None)                    # today's price, which Yahoo always adds


def test_yahoo_is_asked_openly_and_only_for_the_days_wanted(monkeypatch):
    source, fetch = yahoo("OPENLY", monkeypatch)
    fetch()
    charts = [(url, params) for url, params in source.session.asked if "/chart/" in url]
    assert len(charts) == 1 and charts[0][0].endswith("/OPENLY") and "range" not in charts[0][1]
    start, end = (pd.Timestamp(charts[0][1][k], unit="s", tz="America/New_York") for k in ("period1", "period2"))
    assert (str(start), str(end)) == ("2021-03-01 00:00:00-05:00", "2021-03-04 00:00:00-05:00")
    assert source.session.headers["User-Agent"] == "research-client/1.0"


def error(text):
    return {"chart": {"result": None, "error": {"code": "x", "description": text}}}


EMPTY = {"timestamp": None, "events": None, "indicators": {"quote": [{}], "adjclose": [{}]}}
YAHOO_ANSWERS = {
    "GONE": (404, error("No data found, symbol may be delisted"), NoData),
    "REUSED": (400, error("Data doesn't exist for startDate = 1, endDate = 2"), NoData),
    "WEEKEND": (200, chart(**EMPTY), NoData),
    "BUSY": (429, "Too Many Requests", ProviderError),
    "TROUBLE": (500, error("Internal error"), ProviderError),
    "HTML": (503, "<html>down</html>", ProviderError),
    "OFFLINE": (0, requests.ConnectionError("no route"), ProviderError),
}


@pytest.mark.parametrize("symbol", YAHOO_ANSWERS)
def test_yahoo_having_nothing_is_not_the_same_as_failing(symbol, monkeypatch):
    status, content, expected = YAHOO_ANSWERS[symbol]
    with pytest.raises((NoData, ProviderError)) as raised:
        yahoo(symbol, monkeypatch, status, content)[1]()
    assert raised.type is expected and symbol in str(raised.value)


def test_yahoo_is_asked_again_when_it_was_too_busy(monkeypatch):
    busy = [429, 429]

    def answer(url, _):
        if "/chart/" not in url:
            return 200, "crumb"
        return (busy.pop(), "Too Many Requests") if busy else (200, chart())
    assert len(connected("yfinance", answer, monkeypatch).fetch("BUSYONCE", FIRST, LAST).prices) == 3


def test_yahoo_is_asked_again_after_a_lost_request(monkeypatch):
    lost = [requests.ReadTimeout("slow"), requests.ConnectionError("no route")]

    def answer(url, _):
        if "/chart/" not in url:
            return 200, "crumb"
        return (0, lost.pop()) if lost else (200, chart())
    assert len(connected("yfinance", answer, monkeypatch).fetch("LOST", FIRST, LAST).prices) == 3


def bar(day, price):
    return {"t": f"{day}T05:00:00Z", "o": price, "h": price + 1, "l": price - 1, "c": price, "v": 10, "n": 1}


CORPORATE = {"corporate_actions": {
    "cash_dividends": [{"symbol": "ABC", "rate": 0.5, "ex_date": "2021-03-02", "process_date": "2021-03-20"},
                       {"symbol": "ABC", "rate": 0.6, "ex_date": "2021-03-15", "process_date": "2021-03-31"}],
    "forward_splits": [{"symbol": "ABC", "new_rate": 3, "old_rate": 2, "ex_date": "2021-03-03"}],
    "reverse_splits": [{"symbol": "ABC", "new_rate": 1, "old_rate": 8, "ex_date": "2021-03-01"}],
    "spin_offs": [{"source_symbol": source, "new_symbol": new, "source_rate": 3, "new_rate": 1, "ex_date": "2021-03-02"}
                  for source, new in (("ABC", "NEW"), ("PARENT", "ABC"))]}}


def auction(kind, price, size, exchange="N"):
    return {"c": kind, "p": price, "s": size, "x": exchange, "t": "2021-03-01T14:30:01Z"}


# On 1 March, a small auction comes first and the page ends in the middle. On the 2nd, the main exchange had no opening.
AUCTIONS = [[{"d": "2021-03-01", "o": [auction("Q", 20.1, 9), auction("O", 20.2, 300, "T")], "c": None}],
            [{"d": "2021-03-01", "o": [auction("O", 20.5, 9000)], "c": [auction("6", 21.5, 50000), auction("M", 1, 1)]},
             {"d": "2021-03-02", "o": [auction("Q", 21.3, 10, "P")], "c": [auction("6", 22.5, 60000)]}]]


def alpaca_answer(url, params):
    if "corporate-actions" in url:
        return 200, CORPORATE
    if "auctions" in url:
        more = "page_token" in params
        return 200, {"auctions": {"ABC": AUCTIONS[more]}, "next_page_token": None if more else "more"}
    days = [bar("2021-03-01", 20.0), bar("2021-03-02", 21.0), bar("2021-03-03", 7.0)]
    if params["adjustment"] == "all":
        days = [{**d, "c": d["c"] / 2} for d in days]
    if "page_token" not in params:
        return 200, {"bars": days[:2], "next_page_token": "more", "symbol": "ABC"}
    return 200, {"bars": days[2:], "next_page_token": None, "symbol": "ABC"}


def test_alpaca_prices_and_actions(monkeypatch):
    source = connected("alpaca", alpaca_answer, monkeypatch)
    download = source.fetch("ABC", FIRST, LAST)
    assert download.prices["open"].to_dict() == dict(zip(DAYS, [20.0, 21.0, 7.0], strict=True))
    assert list(download.prices["adj_close"]) == [10.0, 10.5, 3.5] and list(download.prices.columns) == PRICES
    assert [(str(d.date()), k, round(v, 4)) for d, k, v in download.actions.itertuples()] == [
        ("2021-03-01", "split", 0.125), ("2021-03-02", "dividend", 0.5), ("2021-03-02", "spin_off", 0.3333),
        ("2021-03-03", "split", 1.5)]


def test_the_largest_auction_of_the_day_is_the_official_one(monkeypatch):
    prices = connected("alpaca", alpaca_answer, monkeypatch).fetch("ABC", FIRST, LAST).prices
    assert prices["auction_open"].tolist() == pytest.approx([20.5, np.nan, np.nan], nan_ok=True)
    assert prices["auction_open_size"].tolist() == pytest.approx([9000, np.nan, np.nan], nan_ok=True)
    assert prices["auction_close"].tolist() == pytest.approx([21.5, 22.5, np.nan], nan_ok=True)
    assert prices["auction_close_size"].tolist() == pytest.approx([50000, 60000, np.nan], nan_ok=True)


def test_alpaca_can_be_asked_for_the_company_that_had_the_ticker_earlier(monkeypatch):
    source = connected("alpaca", alpaca_answer, monkeypatch)
    source.fetch("ABC", FIRST, LAST, as_of=date(2020, 6, 30))
    assert {params.get("asof") for url, params in source.session.asked if "stocks" in url} == {"2020-06-30"}


def test_alpaca_refuses_closed_days_on_every_path(monkeypatch):
    source = connected("alpaca", lambda *_: 1 / 0, monkeypatch)
    with pytest.raises(ConfigError, match="2026-01-02 is closed"):
        next(source._pages("/v2/stocks/ABC/bars", {"end": "2026-01-02T09:40:00-05:00"}))
    with pytest.raises(KeyError, match="end"):
        next(source._pages("/v2/stocks/ABC/bars", {"start": "2025-12-01"}))
    assert source.session.asked == []


def test_alpaca_is_asked_at_most_200_times_a_minute(monkeypatch):
    source, waited = connected("alpaca", alpaca_answer, monkeypatch), []
    monkeypatch.setattr(alpaca.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(alpaca.time, "sleep", waited.append)
    source.fetch("ABC", FIRST, LAST)
    assert len(waited) == len(source.session.asked) == 7
    assert np.allclose(waited, alpaca.PAUSE * np.arange(7)) and 60 / alpaca.PAUSE < 200


def test_alpaca_with_adjusted_prices_for_other_days(monkeypatch):
    def answer(url, params):
        status, content = alpaca_answer(url, params)
        if params.get("adjustment") == "all" and "page_token" in params:
            content = {**content, "bars": []}
        return status, content
    with pytest.raises(BrokenAnswer, match="alpaca, ABC: the adjusted prices cover other days") as raised:
        connected("alpaca", answer, monkeypatch).fetch("ABC", FIRST, LAST)
    assert raised.value.download.prices["adj_close"].isna().tolist() == [False, False, True]


def test_alpaca_is_never_asked_for_closed_days_and_never_shows_the_key(monkeypatch):
    source = connected("alpaca", alpaca_answer, monkeypatch)
    source.fetch("ABC", FIRST, LAST)
    with pytest.raises((NoData, ProviderError)):          # the invented bars are from 2021
        source.fetch("ABC", date(2025, 12, 1), date(2025, 12, 31))
    ends = [params["end"] for _, params in source.session.asked]
    assert ends[0] == "2021-03-03T12:00:00Z" and "2021-06-11" in ends and max(ends) == "2025-12-31T23:59:00Z"
    assert {params["asof"] for url, params in source.session.asked if "/bars" in url} == {"2021-03-03", "2025-12-31"}
    assert "PART" not in str(source.session.asked)
    assert source.session.headers["APCA-API-SECRET-KEY"] == "SECRET-PART"


def test_alpaca_failures(monkeypatch):
    def fetch(answer):
        source = connected("alpaca", answer, monkeypatch)
        try:
            source.fetch("ABC", FIRST, LAST)
        finally:
            fetch.asked = len(source.session.asked)
    with pytest.raises(NoData, match="alpaca has no prices of ABC from 2021-03-01 to 2021-03-03"):
        fetch(lambda *_: (200, {"bars": None, "next_page_token": None}))
    with pytest.raises(ProviderError, match="the key was refused") as raised:
        fetch(lambda *_: (403, {"message": "forbidden"}))
    assert fetch.asked == 1 and "PART" not in str(raised.value)
    with pytest.raises(ProviderError, match="HTTP 429"):
        fetch(lambda *_: (429, "slow down"))
    assert fetch.asked == 4
    for content in ("<html>", requests.ConnectionError("no route")):
        with pytest.raises(ProviderError, match="no usable answer"):
            fetch(lambda *_, content=content: (200, content))
    renamed = {"corporate_actions": {"spinoffs": [{}], "name_changes": []}}
    with pytest.raises(ProviderError, match="unknown actions, spinoffs"):
        fetch(lambda url, params: (200, renamed) if "corporate-actions" in url else alpaca_answer(url, params))
    answers = iter([(503, "down")] + [(200, {"bars": None})])
    with pytest.raises(NoData):
        fetch(lambda *_: next(answers))


def test_keys_come_from_the_environment_or_the_private_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ALPACA_KEY_ID", raising=False)
    with pytest.raises(MissingKey, match="fill in ALPACA_KEY_ID in the file .env"):
        read_key("ALPACA_KEY_ID", tmp_path)
    (tmp_path / ".env").write_text('\ufeffOTHER=x\n# ALPACA_KEY_ID=old\nALPACA_KEY_ID = "ab=c" \nALPACA_SECRET_KEY=\n',
                                   encoding="utf-8")
    assert read_key("ALPACA_KEY_ID", tmp_path) == "ab=c"
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    with pytest.raises(MissingKey):
        read_key("ALPACA_SECRET_KEY", tmp_path)
    monkeypatch.setenv("ALPACA_KEY_ID", "from the environment")
    assert read_key("ALPACA_KEY_ID", tmp_path) == "from the environment"


def test_the_private_file_is_never_committed():
    assert subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT, check=False).returncode == 0
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        assert line.startswith("#") or line.endswith("="), "the example must not contain a value"


def test_the_command_says_which_source_works(monkeypatch, capsys):
    days = pd.DatetimeIndex(["2025-12-22", "2025-12-23", "2025-12-24", "2025-12-26", "2025-12-29", "2025-12-30",
                             "2025-12-31"], name="date")

    def good(p, a):
        return pd.DataFrame(1.0, index=days, columns=PRICES), a.iloc[:0]
    monkeypatch.setattr(cli, "open_provider", lambda _: Invented(good))
    assert cli.main(["sources"]) == 0 and capsys.readouterr().out.count("works") == len(SOURCES)

    def one_missing(name):
        if name == "alpaca":
            raise MissingKey("no key yet")
        return Invented(lambda p, a: tuple(t.iloc[:6] for t in good(p, a)))
    monkeypatch.setattr(cli, "open_provider", one_missing)
    assert cli.main(["sources"]) == 1
    out, err = capsys.readouterr()
    assert "returned 6 days instead of 7" in out and "no key yet" in out and "not usable yet: yfinance, alpaca" in err
    assert ACTIONS == ["kind", "value"]


def test_an_unknown_source_is_refused():
    with pytest.raises(ValueError, match="use one of yfinance, alpaca"):
        open_provider("yahoo")
