"""Yahoo Finance, through yfinance. docs/data_sources.md lists its known errors.

By default, yfinance hides failed requests, gives up on lost ones, asks for today's price, and poses as a browser. All
of that is changed here. Yahoo's answers still contain today's price, but it is never read.
"""

import logging
import time
from datetime import date, timedelta

import pandas as pd
import requests
import yfinance as yf
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError

from .provider import CLIENT, DAILY, PRICES, Download, NoData, Provider, ProviderError, by_day, list_actions

yf.config.debug.hide_exceptions = False
yf.config.network.retries = 3        # after a lost connection
logging.getLogger("yfinance").setLevel(logging.ERROR)
NOTHING = ("No data found", "Data doesn't exist")          # how Yahoo says that it has nothing
WAITS = (30, 60, 120)                                      # seconds, after too many requests


class Yahoo(Provider):
    name = "yfinance"
    adjustment = "for later splits and spin-offs"
    old_tickers = False
    first_day = date.min
    at_once = 4

    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = CLIENT

    def _request(self, symbol: str, first: date, last: date, as_of: date) -> Download:
        ticker = yf.Ticker(symbol.replace(".", "-"), session=self.session)
        ticker._tz = "America/New_York"                 # or yfinance asks for today's price to find out
        try:
            table = self._history(ticker, first, last)
        except YFPricesMissingError as error:
            reason = error.yahoo_reason or ""
            if "status_code" in error.debug_info or (reason and not reason.startswith(NOTHING)):
                raise ProviderError(f"{self.name}, {symbol}: {error}") from error
            raise NoData(f"{self.name} has no prices of {symbol} from {first} to {last}") from error
        except Exception as error:
            raise ProviderError(f"{self.name}, {symbol}: {type(error).__name__}: {error}") from error
        table.index = by_day(table.index)
        table.columns = [c.lower().replace(" ", "_") for c in table.columns]
        paid = table["dividends"] + table.get("capital_gains", 0.0)          # funds can pay both
        return Download(table[DAILY].astype(float).reindex(columns=PRICES),
                        list_actions(dividend=paid, split=table["stock_splits"]))

    @staticmethod
    def _history(ticker: yf.Ticker, first: date, last: date) -> pd.DataFrame:
        for wait in (*WAITS, None):
            try:
                return ticker.history(start=first.isoformat(), end=(last + timedelta(days=1)).isoformat(),
                                      auto_adjust=False, actions=True)
            except YFRateLimitError:
                if wait is None:
                    raise
                time.sleep(wait)
