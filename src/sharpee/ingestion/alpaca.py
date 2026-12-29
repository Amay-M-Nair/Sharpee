"""Alpaca's free market data, from January 2016 on. docs/data_sources.md lists its known errors.

A ticker means the company that had it on the last day asked for. Alpaca does not know every ticker change, so each
ticker in configs/index_members.csv has to be asked for on its own.
"""

import time
from collections.abc import Iterator
from datetime import date, timedelta

import pandas as pd
import requests

from ..config import LAST_OPEN_DATE, require_open
from .keys import read_key
from .provider import CLIENT, PRICES, Download, NoData, Provider, ProviderError, by_day, list_actions

URL = "https://data.alpaca.markets"
WAITS = (5, 20, 60)                      # seconds before each new try. The free plan allows 200 requests a minute
TRY_AGAIN = {429, 500, 502, 503, 504}
COLUMNS = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
GROUPS = {"cash_dividends", "stock_dividends", "forward_splits", "reverse_splits", "spin_offs"}


class Alpaca(Provider):
    name = "alpaca"
    split_adjusted = False

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": CLIENT, "APCA-API-KEY-ID": read_key("ALPACA_KEY_ID"),
                                     "APCA-API-SECRET-KEY": read_key("ALPACA_SECRET_KEY")})

    def _request(self, symbol: str, first: date, last: date) -> Download:
        prices = self._bars(symbol, first, last, "raw")
        if prices.empty:
            raise NoData(f"{self.name} has no prices of {symbol} from {first} to {last}")
        adjusted = self._bars(symbol, first, last, "all")
        if not adjusted.index.equals(prices.index):
            raise ProviderError(f"{self.name}, {symbol}: the adjusted prices cover other days than the prices")
        return Download(prices.assign(adj_close=adjusted["close"])[PRICES], self._actions(symbol, first, last))

    def daily(self, symbols: list[str], first: date, last: date) -> dict[str, pd.DataFrame]:
        """Daily prices as traded, for many companies at once. Those without prices are left out."""
        require_open(last)
        found = {}
        for page in self._pages("/v2/stocks/bars", {"symbols": ",".join(symbols), **self._days(first, last, "raw")}):
            for symbol, bars in (page.get("bars") or {}).items():
                found.setdefault(symbol, []).extend(bars)
        return {symbol: self._table(bars) for symbol, bars in found.items()}

    def _bars(self, symbol: str, first: date, last: date, adjustment: str) -> pd.DataFrame:
        pages = self._pages(f"/v2/stocks/{symbol}/bars", self._days(first, last, adjustment))
        return self._table([bar for page in pages for bar in page.get("bars") or []])

    @staticmethod
    def _days(first: date, last: date, adjustment: str) -> dict:
        # Daily bars carry the time of midnight in New York, so noon in UTC includes the last day and not the next.
        return {"timeframe": "1Day", "start": f"{first}T00:00:00Z", "end": f"{last}T12:00:00Z",
                "adjustment": adjustment, "feed": "sip", "asof": last.isoformat(), "limit": 10000}

    @staticmethod
    def _table(bars: list[dict]) -> pd.DataFrame:
        table = pd.DataFrame(bars, columns=["t", *COLUMNS]).rename(columns=COLUMNS)
        return table.set_axis(by_day(pd.to_datetime(table.pop("t"), utc=True))).astype(float)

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
        while True:
            page = self._get(path, params)
            yield page
            if not page.get("next_page_token"):
                return
            params = {**params, "page_token": page["next_page_token"]}

    def _get(self, path: str, params: dict) -> dict:
        for wait in (*WAITS, None):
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
