"""Alpaca's free market data, which starts in January 2016.

Prices are as traded. adj_close is adjusted for splits and dividends, but not always for spin-offs. The open is the
day's first regular trade on any exchange, so it can differ a little from the official one. On a few days, the close is
not the official one either. Days without trading can carry the last price, with a volume of 0. Spin-offs before about
2020 are listed as splits with odd ratios.

A ticker means the company that carried it on the last day asked for. FB until 2021 is therefore Facebook, and META
until 2025 is the same company, with its years as FB. But Alpaca does not know every ticker change, and it joins two
companies into one series where a ticker was taken over, such as FOXA in 2019. So each ticker of a company has to be
asked for on its own, for the days that configs/index_members.csv gives.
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
        """Daily prices of many companies at once, as traded, without adj_close and without corporate actions.

        A symbol means the company that had it on the last day. One without prices is left out.
        """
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
        # A daily bar carries the time of midnight in New York, which is 4 or 5 o'clock in UTC. Noon therefore includes
        # the last day and leaves out the next.
        return {"timeframe": "1Day", "start": f"{first}T00:00:00Z", "end": f"{last}T12:00:00Z",
                "adjustment": adjustment, "feed": "sip", "asof": last.isoformat(), "limit": 10000}

    @staticmethod
    def _table(bars: list[dict]) -> pd.DataFrame:
        table = pd.DataFrame(bars, columns=["t", *COLUMNS]).rename(columns=COLUMNS)
        return table.set_axis(by_day(pd.to_datetime(table.pop("t"), utc=True))).astype(float)

    def _actions(self, symbol: str, first: date, last: date) -> pd.DataFrame:
        # Alpaca lists an action under the day it was processed, which is often weeks after the first day without the
        # right to it. So we ask for longer, but never for closed days. A dividend processed after them is missing here,
        # while adj_close contains it.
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
        """Every page of an answer. A long answer comes in parts, each with a token for the next one."""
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
