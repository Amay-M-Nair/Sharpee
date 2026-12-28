"""Yahoo Finance, through yfinance.

Four of yfinance's habits are changed here:
- It hides a failed request behind an empty table. Here a failure raises an error.
- It gives up when one request gets lost. Here it asks again.
- It asks for today's price before every download, only to learn the time zone. Days after 2025 are closed.
- It presents itself to Yahoo as the Chrome browser. Here it says that it is a program.

Yahoo's answers still contain today's price among other details. This code never reads or returns that part.

Yahoo adjusts every price for all splits up to today, and for spin-offs, which it lists as splits such as 1.281. It
keeps only few companies that left the market, and gives their old tickers to others without saying so.
"""

import logging
import time
from datetime import date, timedelta

import pandas as pd
import requests
import yfinance as yf
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError

from .provider import CLIENT, PRICES, Download, NoData, Provider, ProviderError, by_day, list_actions

yf.config.debug.hide_exceptions = False
yf.config.network.retries = 3        # after a timeout or a lost connection, with waits of 1, 2 and 4 seconds
logging.getLogger("yfinance").setLevel(logging.ERROR)     # its warnings are about steps that prices do not need
NOTHING = ("No data found", "Data doesn't exist")          # how Yahoo says that it has nothing
WAITS = (30, 60, 120)                                      # seconds before each new try, after too many requests


class Yahoo(Provider):
    name = "yfinance"
    split_adjusted = True

    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = CLIENT

    def _request(self, symbol: str, first: date, last: date) -> Download:
        ticker = yf.Ticker(symbol.replace(".", "-"), session=self.session)
        ticker._tz = "America/New_York"                 # known, so yfinance does not ask for today's price to find out
        try:
            table = self._history(ticker, first, last)
        except YFPricesMissingError as error:
            reason = error.yahoo_reason or ""
            if "status_code" in error.debug_info or (reason and not reason.startswith(NOTHING)):
                raise ProviderError(f"{self.name}, {symbol}: {error}") from error
            raise NoData(f"{self.name} has no prices of {symbol} from {first} to {last}") from error
        except Exception as error:                      # too many requests, no connection, an answer nobody can read
            raise ProviderError(f"{self.name}, {symbol}: {type(error).__name__}: {error}") from error
        table.index = by_day(table.index)
        table.columns = [c.lower().replace(" ", "_") for c in table.columns]
        paid = table["dividends"] + table.get("capital_gains", 0.0)          # funds such as SPY can pay both
        return Download(table[PRICES].astype(float), list_actions(dividend=paid, split=table["stock_splits"]))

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
