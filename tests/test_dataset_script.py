"""The numbers for Gate 2 are counted right, and the report shows what is wrong. All data is invented."""

from types import SimpleNamespace

import pandas as pd
import pytest
from conftest import load

from sharpee.validation.calendar import sessions

script = load("dataset")
DAYS = sessions(pd.Timestamp("2014-01-02"), pd.Timestamp("2016-03-31"))


@pytest.fixture
def found(monkeypatch):
    """Two companies without a gap. One of them leaves the market, and one of three doubts has no explanation."""
    prices = pd.concat([pd.DataFrame({"security": security, "date": DAYS, "close": 50.0, "volume": 1e6})
                        for security in ("AAPL", "MSFT")])
    actions = pd.DataFrame({"security": ["AAPL", "MSFT"], "kind": ["dividend", "final"],
                            "source": ["alpaca", "assumed"]})
    doubts = pd.DataFrame({"security": ["AAPL", "AAPL", "MSFT", "MSFT"], "date": DAYS[:4],
                           "check": ["jump", "jump", "reversal", "jump"], "used": [True, True, True, False]})
    data = SimpleNamespace(manifest={"id": "clean-1", "companies": 2}, prices=prices, actions=actions, doubts=doubts)
    monkeypatch.setattr(script, "read_manifest", lambda name, folder: {"from": {"alpaca-1": "x", "yfinance-1": "y"}})
    monkeypatch.setattr(script, "build", lambda *ids: (data, ids == ("alpaca-1", "yfinance-1")))
    monkeypatch.setattr(script, "explain", lambda table: pd.Series(["real", "", "real"], table.index))
    return script.measure


def test_the_numbers_for_the_gate(found):
    result = found("clean-1")
    assert result["rebuilt"] and not found("clean-2")["rebuilt"]                # another name means other checksums
    assert result["doubts"] == {"jump": 2, "reversal": 1} and result["other_doubts"] == 1
    assert result["unexplained"] == ["AAPL 2014-01-03 jump"]
    assert result["chosen"] == {"per_month": [2], "months": 3, "companies": 2, "left_since": 1, "new": 0.0}
    assert (result["left"], result["left_unknown"]) == (1, 1) and result["coverage"].keys() == {"2016"}


def test_the_report_names_what_is_wrong(found):
    good, bad = found("clean-1"), found("clean-2")
    assert "All of them, except AAPL 2014-01-03 jump, are explained" in script.report("clean-1", good)
    assert "The same checksums" in script.report("clean-1", good) and "**Different**" in script.report("clean-2", bad)
    assert "| 1, 1 of them unknown |" in script.report("clean-1", good)
