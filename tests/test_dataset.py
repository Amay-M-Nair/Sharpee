"""Building the data again gives exactly the same files, and nothing unfit gets in. All prices are invented."""

import shutil
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from invented import DAYS, SPLIT, adjusted, answer, listed, snapshots

from sharpee import cli
from sharpee.config import load_settings
from sharpee.ingestion import Download
from sharpee.ingestion.provider import AUCTIONS
from sharpee.ingestion.snapshots import SnapshotError, save
from sharpee.preprocessing import dataset
from sharpee.preprocessing.dataset import build, open_dataset
from sharpee.validation.calendar import sessions
from sharpee.validation.validate import require_pair


@pytest.fixture(autouse=True)
def committed(monkeypatch):
    monkeypatch.setattr(dataset, "uncommitted", lambda: "")
    monkeypatch.setattr(dataset, "commit", lambda: "c" * 40)


@pytest.fixture
def pair(tmp_path):
    """The IDs of two downloads. Yahoo lacks TWTR-2022."""
    wrong = Download(answer().prices.assign(auction_close=lambda p: p["auction_close"].mask(p.index == DAYS[20], 90.0)),
                     answer().actions)
    found = snapshots(tmp_path, alpaca={"AAPL": answer(), "META": wrong, "TWTR-2022": answer()},
                      yfinance={"AAPL": adjusted(), "META": adjusted(), "TWTR-2022": None})
    return [snapshot.manifest["id"] for snapshot in found]


def contents(folder) -> dict:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_a_rebuild_gives_exactly_the_same_files(pair, tmp_path):
    first, known = build(*pair, tmp_path)
    before = contents(tmp_path)
    shutil.rmtree(tmp_path / "processed")
    second, again = build(*pair, tmp_path)
    assert (known, again) == (False, True) and first.manifest == second.manifest
    assert contents(tmp_path) == before and len(before) == 6 + 2 + 3 + 1


def test_the_data_after_the_rules(pair, tmp_path):
    found, _ = build(*pair, tmp_path)
    assert list(found.prices.columns) == ["security", "date", "open", "high", "low", "close", "volume", "source"]
    apple = found.prices[found.prices["security"] == "AAPL"].set_index("date")
    assert apple["open"].tolist() == answer().prices["auction_open"].tolist() and set(apple["source"]) == {"alpaca"}
    assert found.actions.groupby("security")["kind"].agg(list).to_dict() == dict.fromkeys(
        ["AAPL", "META", "TWTR-2022"], ["dividend", "split"])
    assert "difference" in found.doubts["check"].tolist() and set(found.doubts["security"]) == {"META"}
    about = found.manifest
    assert list(about["from"]) == pair and about["code"] == "c" * 40 and about["companies"] == 3
    assert (about["first"], about["last"]) == (str(DAYS[0].date()), str(DAYS[-1].date()))
    assert about["doubts_in_index"] == found.doubts["in_index"].sum() > 0


def test_yahoo_gives_the_years_before_alpaca(tmp_path):
    early = sessions(date(2015, 11, 2), date(2016, 2, 29))
    good, since, spin_off = answer(early), early >= "2016-01-01", early[60]
    close = good.prices["close"].where(early < spin_off, good.prices["close"] / 1.054).round(2)           # as traded
    daily = {"open": close, "high": close * 1.02, "low": close * 0.98, "close": close}
    whole = close.where(early >= spin_off, close / 1.054) * np.where(early < early[5], 1 - 0.4 / close.iloc[4], 1)
    prices = good.prices.assign(**daily, auction_open=close, auction_close=close, adj_close=whole)
    adjusted = prices.assign(**{name: price.where(early >= spin_off, price / 1.054) for name, price in daily.items()},
                             **dict.fromkeys(AUCTIONS, np.nan))
    pair = snapshots(
        tmp_path, alpaca={"AAPL": Download(prices[since], listed((spin_off, "split", 1.054)))},
        yfinance={"AAPL": Download(adjusted, listed((early[5], "dividend", 0.4 / 1.054), (spin_off, "split", 1.054)))})
    found, _ = build(*(snapshot.manifest["id"] for snapshot in pair), tmp_path)
    table = found.prices.set_index("date")
    assert table.index.equals(early) and table["open"].notna().tolist() == since.tolist()
    assert np.allclose(table["close"], close, atol=0.01)
    assert table["source"].tolist() == ["alpaca" if new else "yfinance" for new in since]
    assert found.actions["kind"].tolist() == ["dividend", "spin_off"] and found.doubts.empty
    assert found.actions["value"].tolist() == pytest.approx([0.4, close.iloc[59] * (1 - 1 / 1.054)], abs=0.01)
    assert found.actions["source"].tolist() == ["yfinance", "yfinance"]


def test_a_damaged_dataset_is_refused_and_a_rebuild_repairs_it(pair, tmp_path):
    name = build(*pair, tmp_path)[0].manifest["id"]
    path = tmp_path / "processed" / name / "prices.parquet"
    good = path.read_bytes()
    path.write_bytes(good[:500] + bytes([good[500] ^ 1]) + good[501:])
    with pytest.raises(SnapshotError, match=f"{name}: prices.parquet has changed since it was saved"):
        open_dataset(name, tmp_path)
    assert build(*pair, tmp_path)[1] and path.read_bytes() == good
    assert [p.name for p in (tmp_path / "processed").iterdir()] == [name]


def test_other_rules_give_another_name_and_leave_the_first_alone(pair, tmp_path, monkeypatch):
    first = build(*pair, tmp_path)[0].manifest["id"]
    settings = load_settings()
    stricter = replace(settings, validation=replace(settings.validation, min_auction=1e6))
    monkeypatch.setattr(dataset, "load_settings", lambda: stricter)
    second, known = build(*pair, tmp_path)
    assert not known and second.manifest["id"] != first and second.prices["open"].isna().any()
    assert open_dataset(first, tmp_path).prices["open"].notna().all()


def test_uncommitted_code_builds_nothing(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "uncommitted", lambda: " M src/sharpee/validation/rules.py")
    with pytest.raises(SnapshotError, match="commit the code first"):
        build(*pair, tmp_path)
    assert not (tmp_path / "processed").exists()


def test_two_downloads_that_do_not_belong_together_are_refused(pair, tmp_path):
    with pytest.raises(SnapshotError, match=f"{pair[1]} is not from alpaca"):
        build(*pair[::-1], tmp_path)
    fewer = snapshots(tmp_path / "other", alpaca={"AAPL": answer()}, yfinance={"AAPL": adjusted(), "GE": adjusted()})
    with pytest.raises(SnapshotError, match="only one of the downloads was asked for GE"):
        require_pair(*(snapshot.manifest for snapshot in fewer))
    with pytest.raises(SnapshotError, match="cover different days"):
        require_pair(fewer[0].manifest, {**fewer[1].manifest, "last": "2021-05-27"})
    assert not (tmp_path / "processed").exists()


def test_a_company_in_alpacas_quarantine_is_left_out(tmp_path):
    early = sessions(date(2015, 11, 2), date(2016, 2, 29))
    good = answer(early)
    yahoo = Download(good.prices.assign(**dict.fromkeys(AUCTIONS, np.nan)), listed((SPLIT, "split", 2)).iloc[:0])
    one, other = snapshots(tmp_path, alpaca={"AAPL": good}, yfinance={"AAPL": yahoo, "GE": yahoo})
    tables = {"prices": one.prices, "actions": one.actions, "tickers": one.tickers}
    about = {key: one.manifest[key] for key in ("first", "last", "companies", "no_data")}
    broken = save("alpaca", tables, {"GE": (good, ["a day appears twice"])}, about, tmp_path)
    found, _ = build(broken.manifest["id"], other.manifest["id"], tmp_path)
    assert set(found.prices["security"]) == {"AAPL"} and found.manifest["left_out"] == ["GE"]


def test_the_command(pair, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dataset, "build", lambda *args: build(*args, folder=tmp_path))
    assert cli.main(["build", *pair]) == cli.main(["build", *pair]) == 0
    out = capsys.readouterr().out
    name = next((tmp_path / "processed").iterdir()).name
    assert f"built: {name}, 3 companies, {3 * len(DAYS)} daily prices, 6 corporate actions" in out
    assert f"the same as before: {name}, 3 companies" in out and "doubts on days in the index" in out
    assert cli.main(["build", *pair[::-1]]) == 1 and "is not from alpaca" in capsys.readouterr().err


def test_every_public_manifest_is_intact():
    from sharpee.config import DATA
    from sharpee.ingestion.snapshots import read_manifest
    for path in (DATA / "manifests").glob("*.json"):
        assert read_manifest(path.stem, DATA)["id"] == path.stem
        assert not {"tickers", "reasons", "values"} & set(pd.read_json(path, typ="series").index)
