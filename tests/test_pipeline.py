"""Every download is kept as it came, in a folder of its own, and a change to it is noticed. All prices are invented."""

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import pytest

from sharpee import cli
from sharpee.config import ConfigError
from sharpee.ingestion import Download, NoData, Provider, ProviderError, pipeline, securities
from sharpee.ingestion.pipeline import ask, download
from sharpee.ingestion.provider import PRICES
from sharpee.ingestion.snapshots import SnapshotError, open_snapshot, save
from sharpee.ingestion.tables import problems
from sharpee.registry import checksum, file_checksum
from sharpee.validation.calendar import sessions

FIRST, LAST = date(2022, 6, 1), date(2022, 6, 15)
LISTED = pd.DataFrame({"ticker_today": ["AAPL", "GE", "HWM", "META", "TWTR"]},
                      index=["AAPL", "GE", "HWM", "META", "TWTR-2022"]).assign(
    first_trade=pd.Timestamp(2000, 1, 3), last_trade=pd.Timestamp(2025, 12, 31))


class Source(Provider):
    """Each ticker has its own price. gone: tickers without data. broken: what to do to the answer for a ticker."""

    name, adjustment, old_tickers, first_day, at_once = "alpaca", "none", True, date(2016, 1, 1), 2

    def __init__(self, price=10.0, gone=(), broken=None):
        self.price, self.gone, self.broken, self.asked = price, gone, broken or {}, []

    def _request(self, symbol, first, last, as_of):
        self.asked.append((symbol, first, last, as_of))
        days = self.days(symbol, sessions(first, last), as_of)
        if symbol in self.gone or not len(days):
            raise NoData(symbol)
        prices = pd.DataFrame(self.price + len(symbol), index=days, columns=PRICES)
        actions = pd.DataFrame({"kind": ["dividend"], "value": [0.5]}, index=days[:1])
        return Download(*self.broken.get(symbol, lambda p, a: (p, a))(prices, actions))

    def days(self, symbol, days, as_of):
        return days


@pytest.fixture
def connect(monkeypatch):
    monkeypatch.setattr(securities, "listed", lambda: LISTED)

    def use(source):
        monkeypatch.setattr(pipeline, "open_provider", lambda _: source)
        return source
    return use


def contents(folder) -> dict:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_a_second_download_leaves_the_first_unchanged(connect, tmp_path):
    connect(Source(10.0))
    first = download("alpaca", ["META", "AAPL"], FIRST, LAST, tmp_path)
    before = contents(tmp_path)
    connect(Source(20.0))
    second = download("alpaca", ["META", "AAPL"], FIRST, LAST, tmp_path)
    after, names = contents(tmp_path), (first.manifest["id"], second.manifest["id"])
    assert len(before) == 4 and len(after) == 8 and before.items() <= after.items()
    assert names[0] != names[1] and all(name.startswith("alpaca-20") for name in names)
    assert [open_snapshot(name, tmp_path).prices["close"].max() for name in names] == [14.0, 24.0]


def test_a_download_opens_with_the_same_tables(connect, tmp_path):
    source = connect(Source(gone=["TWTR"]))
    found = download("alpaca", ["TWTR-2022", "META", "AAPL", "META"], FIRST, LAST, tmp_path)
    assert problems(found.prices, found.actions) == []
    assert found.prices.groupby("security")["date"].agg(list).to_dict() == dict.fromkeys(
        ["AAPL", "META"], list(sessions(FIRST, LAST)))
    assert found.prices.groupby("security")["close"].agg(set).to_dict() == {"AAPL": {14.0}, "META": {12.0, 14.0}}
    assert [" ".join(row) for row in found.tickers.iloc[:, :4].astype(str).to_numpy()] == [
        "AAPL AAPL 2022-06-01 2022-06-15", "META FB 2022-06-01 2022-06-08", "META META 2022-06-09 2022-06-15",
        "TWTR-2022 TWTR 2022-06-01 2022-06-15"]
    assert (found.tickers["first_trade"] == pd.Timestamp(FIRST)).all() and len(found.tickers.columns) == 6
    assert found.manifest["companies"] == ["AAPL", "META"] and found.manifest["no_data"] == ["TWTR-2022"]
    assert (found.manifest["first"], found.manifest["last"]) == ("2022-06-01", "2022-06-15")
    assert len(source.asked) == 4 and found.manifest["quarantined"] == []
    assert found.manifest["adjustment"] == "none" and found.manifest["symbol_map"] == {
        "index_members.csv": file_checksum(securities.TABLE)}


def test_the_public_manifest_does_not_say_what_is_private(connect, tmp_path, monkeypatch):
    """Today's ticker and the trading days come from a list that must not be published."""
    private = LISTED.assign(ticker_today="PRIVATE", first_trade=pd.Timestamp(2022, 6, 3),
                            last_trade=pd.Timestamp(2022, 6, 10))
    source = connect(Source())
    monkeypatch.setattr(securities, "listed", lambda: private)
    monkeypatch.setattr(source, "old_tickers", False)
    found = download("alpaca", ["AAPL"], FIRST, LAST, tmp_path)
    text = (tmp_path / "manifests" / f"{found.manifest['id']}.json").read_text(encoding="utf-8")
    assert source.asked[0][0] == "PRIVATE" and not re.search("PRIVATE|2022-06-03|2022-06-10", text)


@pytest.fixture
def saved(connect, tmp_path):
    connect(Source())
    return download("alpaca", ["AAPL"], FIRST, LAST, tmp_path).manifest["id"]


@pytest.mark.parametrize("place", [0, 0.5, -1], ids=["first", "middle", "last"])
@pytest.mark.parametrize("file", ["prices.parquet", "actions.parquet", "tickers.parquet"])
def test_one_altered_byte_is_caught(saved, tmp_path, file, place):
    path = tmp_path / "raw" / "alpaca" / saved / file
    content = bytearray(path.read_bytes())
    content[int(place * len(content)) if place > 0 else place] ^= 1
    path.write_bytes(content)
    with pytest.raises(SnapshotError, match=f"{file} has changed since it was saved"):
        open_snapshot(saved, tmp_path)


@pytest.mark.parametrize("change, message", [
    (lambda text: text.replace("2022-06-15", "2022-06-14"), "was edited"),
    (lambda text: text.replace("prices.parquet", "Prices.parquet"), "was edited"),
    (lambda text: text[1:], "cannot be read"),
    (lambda text: "{}", "cannot be read"),
])
def test_a_changed_manifest_is_caught(saved, tmp_path, change, message):
    path = tmp_path / "manifests" / f"{saved}.json"
    path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(SnapshotError, match=message):
        open_snapshot(saved, tmp_path)


def test_a_missing_part_is_noticed(saved, tmp_path):
    (tmp_path / "raw" / "alpaca" / saved / "actions.parquet").unlink()
    with pytest.raises(SnapshotError, match="actions.parquet is not on this computer"):
        open_snapshot(saved, tmp_path)
    (tmp_path / "manifests" / f"{saved}.json").unlink()
    with pytest.raises(SnapshotError, match="was never finished"):
        open_snapshot(saved, tmp_path)


def test_downloads_saved_together_do_not_overwrite_each_other(tmp_path):
    def one(value):
        table = pd.DataFrame({"value": [value]})
        about = {"first": FIRST, "last": LAST}
        return save("alpaca", dict.fromkeys(["prices", "actions", "tickers"], table), {}, about, tmp_path)
    with ThreadPoolExecutor(6) as pool:
        found = list(pool.map(one, range(12)))
    assert len({s.manifest["id"] for s in found}) == 12 and [s.prices["value"].item() for s in found] == list(range(12))


BROKEN = {
    "an unknown action": (lambda p, a: (p, a.assign(kind="merger")), "alpaca, GE: unknown kind of action: merger"),
    "a day twice": (lambda p, a: (p.iloc[[0, 1, 1]], a), "alpaca, GE: a day appears twice"),
    "text for a price": (lambda p, a: (p.astype({"close": object}).replace({"close": {12.0: "n/a"}}), a),
                         "alpaca, GE: a price is not a number"),
}


@pytest.mark.parametrize("change, reason", BROKEN.values(), ids=BROKEN.keys())
def test_a_company_that_breaks_the_form_is_put_aside_with_a_report(connect, tmp_path, change, reason):
    connect(Source(broken={"GE": change}))
    found = download("alpaca", ["AAPL", "GE"], FIRST, LAST, tmp_path)
    assert found.manifest["quarantined"] == ["GE"] and set(found.prices["security"]) == {"AAPL"}
    aside = tmp_path / "quarantine" / found.manifest["id"]
    assert (aside / "report.txt").read_text(encoding="utf-8") == f"GE: {reason}\n"
    source = Source(broken={"GE": change})._request("GE", FIRST, LAST, LAST)
    assert len(pd.read_csv(aside / "GE-prices.csv")) == len(source.prices)
    assert len(pd.read_csv(aside / "GE-actions.csv")) == len(source.actions)


def test_a_dividend_that_is_listed_twice_is_kept_as_it_came(connect, tmp_path):
    connect(Source(broken={"GE": lambda p, a: (p, pd.concat([a, a]))}))
    found = download("alpaca", ["GE"], FIRST, LAST, tmp_path)
    assert found.companies()["GE"].actions["value"].tolist() == [0.5, 0.5] and not found.manifest["quarantined"]


def test_a_download_can_consist_of_problems_only(connect, tmp_path):
    connect(Source(gone=["AAPL"], broken={"FB": BROKEN["a day twice"][0]}))
    found = download("alpaca", ["AAPL", "META"], FIRST, LAST, tmp_path)
    assert found.prices.empty and problems(found.prices, found.actions) == []
    assert found.manifest["no_data"] == ["AAPL"] and found.manifest["quarantined"] == ["META"]


def test_closed_days_are_refused_before_anything_is_asked_or_saved(connect, tmp_path):
    source = connect(Source())
    with pytest.raises(ConfigError, match="2026-01-02 is closed"):
        download("alpaca", ["AAPL"], FIRST, date(2026, 1, 2), tmp_path)
    assert source.asked == [] and contents(tmp_path) == {}


def test_a_download_with_closed_days_cannot_be_opened(saved, tmp_path):
    path = tmp_path / "manifests" / f"{saved}.json"
    text = path.read_text(encoding="utf-8")
    manifest = {**open_snapshot(saved, tmp_path).manifest, "last": "2026-01-02"}
    path.write_text(text.replace("2022-06-15", "2026-01-02").replace(
        checksum({**manifest, "last": "2022-06-15"}), checksum(manifest)), encoding="utf-8")
    with pytest.raises(ConfigError, match="2026-01-02 is closed"):
        open_snapshot(saved, tmp_path)


def test_a_download_goes_on_where_it_stopped(connect, tmp_path):
    def fail(prices, actions):
        raise ProviderError("no route")
    connect(Source(10.0, broken={"META": fail}))
    with pytest.raises(ProviderError, match="no route\nThe same command goes on where this one stopped"):
        download("alpaca", ["AAPL", "META"], FIRST, LAST, tmp_path)
    assert not (tmp_path / "manifests").exists() and [path[-11:] for path in contents(tmp_path)] == ["AAPL.pickle"]
    connect(Source(30.0))                                                      # other questions start from nothing
    for companies, last in ((["AAPL"], LAST), (["AAPL", "META"], date(2022, 6, 14))):
        assert download("alpaca", companies, FIRST, last, tmp_path).prices["close"].min() >= 32.0
    again = connect(Source(20.0))
    found = download("alpaca", ["META", "AAPL"], FIRST, LAST, tmp_path)
    assert [ticker for ticker, *_ in again.asked] == ["FB", "META"]
    assert found.prices.groupby("security")["close"].max().to_dict() == {"AAPL": 14.0, "META": 24.0}
    assert not list((tmp_path / "raw" / "alpaca").glob(".unfinished-*"))


def test_nothing_more_is_asked_after_a_failure(connect):
    def fail(prices, actions):
        raise ProviderError("no route")
    source = connect(Source(broken=dict.fromkeys(["AAPL", "GE"], fail)))
    with pytest.raises(ProviderError, match="no route"):
        ask(source, ["AAPL", "GE", "HWM", "META", "TWTR-2022"], FIRST, LAST)
    assert "TWTR" not in {ticker for ticker, *_ in source.asked}


class NewNumber(Source):
    """Alcoa's shares got a new number on 6 October 2016. Asked as of a later day, its earlier prices are missing."""

    def days(self, symbol, days, as_of):
        return days[days >= "2016-10-06"] if symbol == "AA" and as_of >= date(2016, 10, 6) else days


def test_a_lost_past_is_found_as_of_an_earlier_day(connect):
    source = connect(NewNumber())
    found = ask(source, ["HWM"], date(2016, 1, 1), date(2016, 11, 30))["HWM"]
    assert source.asked == [("AA", date(2016, 1, 1), date(2016, 10, 31), date(2016, 10, 31)),
                            ("AA", date(2016, 1, 1), date(2016, 10, 31), date(2016, 10, 5)),
                            ("ARNC", date(2016, 11, 1), date(2016, 11, 30), date(2020, 3, 31))]
    assert found.download.prices.index.equals(sessions(date(2016, 1, 1), date(2016, 11, 30))) and not found.broken


def test_days_that_the_earlier_answer_lacks_are_kept(connect):
    class Halves(NewNumber):
        def days(self, symbol, days, as_of):
            return days[days < "2016-10-06"] if as_of < date(2016, 10, 6) else super().days(symbol, days, as_of)
    source = connect(Halves())
    found = ask(source, ["HWM"], date(2016, 1, 1), date(2016, 10, 31))["HWM"].download.prices
    assert found.index.equals(sessions(date(2016, 1, 1), date(2016, 10, 31))) and found.notna().all(axis=None)


def test_the_last_days_are_found_as_of_the_end(connect):
    """Twitter left the index on 1 November 2022. Asked as of its last day in it, the invented source ends there."""
    class Short(Source):
        def days(self, symbol, days, as_of):
            return days[days <= pd.Timestamp(as_of)]
    source, first, last = connect(Short()), date(2022, 10, 3), date(2022, 11, 30)
    found = ask(source, ["TWTR-2022"], first, last)["TWTR-2022"].download.prices
    assert found.index.equals(sessions(first, last))
    assert source.asked == [("TWTR", first, last, date(2022, 10, 31)), ("TWTR", date(2022, 11, 1), last, last)]


def test_the_search_for_a_lost_past_ends(connect):
    class Late(Source):
        def days(self, symbol, days, as_of):
            return days[days >= "2022-06-06"]
    source = connect(Late())
    assert len(ask(source, ["AAPL"], FIRST, LAST)["AAPL"].download.prices) == 8 and len(source.asked) == 2


def test_the_command(connect, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(pipeline, "download", lambda *args: download(*args, folder=tmp_path))
    connect(Source(gone=["TWTR"]))
    assert cli.main(["download", "alpaca", "AAPL", "META", "TWTR-2022"]) == 0
    out = capsys.readouterr().out
    assert "saved as alpaca-20" in out and "2 companies, 5,028 daily prices, 3 corporate actions" in out
    assert "alpaca has nothing on TWTR-2022" in out
    connect(Source(broken={"GE": BROKEN["a day twice"][0]}))
    assert cli.main(["download", "alpaca", "AAPL", "GE"]) == 1
    assert "kept out: GE. The reasons are in data/quarantine/alpaca-20" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["download", "alpaca", "FB"])
    assert "no company has the ID FB" in capsys.readouterr().err


def test_without_a_name_the_command_takes_every_company(monkeypatch):
    asked = []
    monkeypatch.setattr(pipeline, "download", lambda source, companies, *days: asked.extend(companies) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        cli.main(["download", "alpaca"])
    assert set(asked) == securities.known() and len(asked) == 753
