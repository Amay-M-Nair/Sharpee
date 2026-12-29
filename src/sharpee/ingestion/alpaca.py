"""Alpaca's free market data. docs/data_sources.md lists its known errors."""

import os
import time
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from threading import Lock

import pandas as pd
import requests

from ..config import LAST_OPEN_DATE, ROOT, require_open
from .provider import (
    AUCTIONS,
    CLIENT,
    PRICES,
    BrokenAnswer,
    Download,
    NoData,
    Provider,
    ProviderError,
    by_day,
    list_actions,
)

URL = "https://data.alpaca.markets"
PAUSE = 0.32                             # seconds between requests. The free plan allows 200 a minute
WAITS = (5, 20, 60, 120, 300)
TRY_AGAIN = {429, 500, 502, 503, 504}
COLUMNS = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
GROUPS = {"cash_dividends", "stock_dividends", "forward_splits", "reverse_splits", "spin_offs"}


def read_key(name: str, folder: Path = ROOT) -> str:
    if value := os.environ.get(name, "").strip():
        return value
    file = folder / ".env"
    for line in file.read_text(encoding="utf-8-sig").splitlines() if file.exists() else []:
        left, _, right = line.partition("=")
        if left.strip() == name and (value := right.strip().strip("\"'")):
            return value
    raise ProviderError(f"no key yet: fill in {name} in the file .env (docs/data_sources.md)")


class Alpaca(Provider):
    name = "alpaca"
    adjustment = "none, as traded"
    old_tickers = True
    first_day = date(2016, 1, 1)
    at_once = 6

    def __init__(self):
        self.lock, self.turn = Lock(), 0.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": CLIENT, "APCA-API-KEY-ID": read_key("ALPACA_KEY_ID"),
                                     "APCA-API-SECRET-KEY": read_key("ALPACA_SECRET_KEY")})

    def _request(self, symbol: str, first: date, last: date, as_of: date) -> Download:
        prices = self._bars(symbol, first, last, as_of, "raw")
        if prices.empty:
            raise NoData(f"{self.name} has no prices of {symbol} from {first} to {last}")
        adjusted = self._bars(symbol, first, last, as_of, "all")["close"].rename("adj_close")
        prices = prices.join(self._auctions(symbol, first, last, as_of))
        actions = self._actions(symbol, first, last)
        if not adjusted.index.equals(prices.index):
            raise BrokenAnswer(f"{self.name}, {symbol}: the adjusted prices cover other days than the prices",
                               Download(prices.join(adjusted, how="outer"), actions))
        return Download(prices.assign(adj_close=adjusted)[PRICES], actions)

    def _bars(self, symbol: str, first: date, last: date, as_of: date, adjustment: str) -> pd.DataFrame:
        # Daily bars carry the time of midnight in New York, so noon in UTC includes the last day and not the next.
        pages = self._pages(f"/v2/stocks/{symbol}/bars", {
            "timeframe": "1Day", "start": f"{first}T00:00:00Z", "end": f"{last}T12:00:00Z", "adjustment": adjustment,
            "feed": "sip", "asof": as_of.isoformat(), "limit": 10000})
        bars = [bar for page in pages for bar in page.get("bars") or []]
        table = pd.DataFrame(bars, columns=["t", *COLUMNS]).rename(columns=COLUMNS)
        return table.set_axis(by_day(pd.to_datetime(table.pop("t"), utc=True))).astype(float)

    def _auctions(self, symbol: str, first: date, last: date, as_of: date) -> pd.DataFrame:
        """The largest opening and closing auction of each day, which is the one on the main exchange."""
        found = {}
        for page in self._pages("/v2/stocks/auctions", {
                "symbols": symbol, "start": f"{first}T00:00:00Z", "end": f"{last}T23:59:00Z", "feed": "sip",
                "asof": as_of.isoformat(), "limit": 10000}):
            for day in (day for days in (page.get("auctions") or {}).values() for day in days):
                row = found.setdefault(day["d"], {})                  # two pages can share a day
                for side, kind in (("open", "O"), ("close", "6")):
                    for auction in day.get(side[0]) or []:
                        if auction["c"] == kind and auction["s"] > row.get(f"auction_{side}_size", 0):
                            row |= {f"auction_{side}": auction["p"], f"auction_{side}_size": auction["s"]}
        return pd.DataFrame(list(found.values()), pd.DatetimeIndex(found).as_unit("us"), AUCTIONS, dtype=float)

    def _actions(self, symbol: str, first: date, last: date) -> pd.DataFrame:
        # Listed by the day of processing, often weeks later. So we ask for longer, but never for closed days.
        found = {"dividend": [], "split": [], "spin_off": []}
        for page in self._pages("/v1/corporate-actions", {
                "symbols": symbol, "types": "cash_dividend,forward_split,reverse_split,stock_dividend,spin_off",
                "start": first.isoformat(), "end": min(last + timedelta(days=100), LAST_OPEN_DATE).isoformat(),
                "limit": 1000}):
            listed = page.get("corporate_actions") or {}
            if unknown := {group for group, actions in listed.items() if actions} - GROUPS:
                raise ProviderError(f"{self.name}, {symbol}: unknown actions, {', '.join(sorted(unknown))}")
            found["dividend"] += [(a["ex_date"], a["rate"]) for a in listed.get("cash_dividends", [])]
            found["split"] += [(a["ex_date"], a["rate"]) for a in listed.get("stock_dividends", [])]
            for kind in ("forward_splits", "reverse_splits"):
                found["split"] += [(a["ex_date"], a["new_rate"] / a["old_rate"]) for a in listed.get(kind, [])]
            found["spin_off"] += [(a["ex_date"], a["new_rate"] / a["source_rate"]) for a in listed.get("spin_offs", [])
                                  if a["source_symbol"] == symbol]
        series = {kind: pd.Series([value for _, value in rows], index=pd.DatetimeIndex([day for day, _ in rows]),
                                  dtype=float) for kind, rows in found.items()}
        table = list_actions(**series)
        return table[(table.index >= pd.Timestamp(first)) & (table.index <= pd.Timestamp(last))]

    def _pages(self, path: str, params: dict) -> Iterator[dict]:
        require_open(date.fromisoformat(params["end"][:10]))         # without an end, Alpaca answers until today
        while True:
            page = self._get(path, params)
            yield page
            if not page.get("next_page_token"):
                return
            params = {**params, "page_token": page["next_page_token"]}

    def _get(self, path: str, params: dict) -> dict:
        for wait in (*WAITS, None):
            self._wait_for_turn()
            try:
                answer = self.session.get(URL + path, params=params, timeout=30)
                if answer.ok:
                    return answer.json()
                problem = f"HTTP {answer.status_code}, {answer.text[:200]}"
                if answer.status_code in (401, 403):
                    problem = f"the key was refused ({problem})"
                if answer.status_code not in TRY_AGAIN:
                    break
            except requests.RequestException as error:       # also an answer that is not JSON
                problem = f"no usable answer ({type(error).__name__})"
            if wait:
                time.sleep(wait)
        raise ProviderError(f"{self.name}: {problem}")

    def _wait_for_turn(self):
        with self.lock:
            turn = self.turn = max(self.turn + PAUSE, time.monotonic())
        time.sleep(max(turn - time.monotonic(), 0))
