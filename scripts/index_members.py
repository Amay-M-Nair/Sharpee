"""Build and prove configs/index_members.csv: which company was behind each ticker of the S&P 500 (1.3 in the plan).

    python scripts/index_members.py            # build the table from two public lists, and say what would change
    python scripts/index_members.py --write    # and save it
    python scripts/index_members.py --prove    # compare every ticker change since 2016 with prices, in under a minute
    python scripts/index_members.py --prove --log

The list of members knows tickers, but not companies. Sharadar's list of securities knows which tickers a company has
had, but not when. Together they settle nearly every entry, and the rest is settled by hand below. Sharadar's list is
for personal use only, so what is taken from it alone stays in data/, which is never committed.
"""

import io
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
import requests

from sharpee.config import LAST_OPEN_DATE, ROOT, load_settings
from sharpee.ingestion import NoData, open_provider
from sharpee.ingestion.provider import CLIENT
from sharpee.ingestion.securities import TABLE, members
from sharpee.registry import new_run
from sharpee.validation.calendar import sessions

MEMBERS_URL = ("https://raw.githubusercontent.com/fja05680/sp500/5c34a7e3f7b70f274bbe097c8693875fb215bc35/"
               "S%26P%20500%20Ticker%20Intervals.csv")
SECURITIES_URL = "https://api.sharadar.com/v1.0/data/tickers"
SAMPLE_KEY = "test-api-key"                      # public, from https://sharadar.com/docs/tickers
LOCAL = ROOT / "data" / "reference" / "securities.csv"

DAY = pd.Timedelta(days=1)
NEAR = 12 * DAY                                  # the list drops a company up to this long after its last trading day
FIRST = pd.Timestamp(load_settings().data.first_price_date)
END = pd.Timestamp(LAST_OPEN_DATE) + DAY         # nothing after 2025 is looked at


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


# Entries that the two lists cannot settle: (ticker, first day of the entry) -> [(last ticker, first day, day after)]
BY_HAND = {
    # In March 2019, Disney bought the old Fox. The new Fox took over its tickers two days earlier.
    ("FOXA", day("2013-10-01")): [("TFCFA", day("2013-10-01"), day("2019-03-19")), ("FOXA", day("2019-03-19"), END)],
    ("FOX", day("2015-09-21")): [("TFCF", day("2015-09-21"), day("2019-03-19")), ("FOX", day("2019-03-19"), END)],
    # Under Armour's class C began as UA.C, and got the ticker UA when class A moved to UAA.
    ("UA.C", day("2016-04-08")): [("UA", day("2016-04-08"), day("2016-12-07"))],
    # ViacomCBS and Paramount had a class A as well, but only class B was in the index.
    ("VIAC", day("2019-12-05")): [("SKYD", day("2019-12-05"), day("2022-02-17"))],
    ("PARA", day("2022-02-17")): [("SKYD", day("2022-02-17"), day("2025-08-08"))],
}
# First days under a new ticker, where the list is a day off: (new ticker, day in the list) -> real day. From --prove.
DATES = {("CBRE", day("2018-03-19")): day("2018-03-20"), ("GL", day("2019-08-08")): day("2019-08-09"),
         ("TT", day("2020-03-03")): day("2020-03-02"), ("PSKY", day("2025-08-08")): day("2025-08-07")}
# Changes that prices cannot prove, because no source has both sides, and the notices that announced them
NOTICES = {
    "ARNC": "https://www.sec.gov/Archives/edgar/data/0000004281/000119312516755445/d273759dex991.htm",
    "TFCF": "https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-26",
    "TFCFA": "https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-26",
    "WBD": "https://www.sec.gov/Archives/edgar/data/1437107/000119312522103051/d328161dex991.htm"}
# Companies that took over a ticker, while the list goes on with the name of the one before
NAMES = {"CB-2016": "Chubb Corporation", "FOX": "Fox Corporation (Class B)", "FOXA": "Fox Corporation (Class A)",
         "FTI-2021": "TechnipFMC", "GOOG": "Google (Class C)", "IR": "Ingersoll Rand (before, Gardner Denver)",
         "UA-2022": "Under Armour (Class C)"}


# ---------------------------------------------------------------- the two lists


def plain(ticker: str) -> str:
    """Share classes are written BRK.B, BRK-B or BRK/B."""
    return ticker.replace("-", ".").replace("/", ".").upper()


def read_entries(text: str) -> pd.DataFrame:
    """The list of members: ticker, company, first day, and the day after the last. Cut to the years we use."""
    table = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    first = pd.to_datetime(table["start_date"]).clip(lower=FIRST)
    after = pd.to_datetime(table["end_date"].replace("", None)).fillna(END).clip(upper=END)
    entries = table[["ticker", "company"]].assign(first=first, after=after)
    entries["ticker"] = entries["ticker"].map(plain)
    return entries[entries["first"] < entries["after"]].reset_index(drop=True)


def read_securities(text: str) -> list[SimpleNamespace]:
    """Sharadar's list. It ends the tickers of earlier users with a number, such as DD1 for the old DuPont."""
    table = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    table = table[(table["firstpricedate"] != "") & ~table["category"].str.contains("Preferred|Warrant")]
    found = []
    for row in table.itertuples():
        base = re.sub(r"\d+$", "", plain(row.ticker))
        found.append(SimpleNamespace(
            id=row.permaticker, ticker=row.ticker, base=base, tickers={
                plain(row.ticker), base, *map(plain, row.relatedtickers.split())},
            first=day(row.firstpricedate), last=day(row.lastpricedate)))
    return found


def download() -> tuple[str, str]:
    session = requests.Session()
    session.headers["User-Agent"] = CLIENT
    answer = session.get(MEMBERS_URL, timeout=60)
    answer.raise_for_status()
    parts, skip = [], 0
    while True:                                  # in parts, one after the other, because the public key allows no hurry
        for wait in (15, 45, None):
            part = session.get(SECURITIES_URL, timeout=90, params={
                "api_key": SAMPLE_KEY, "format": "csv", "table": "stocks", "sort": "ticker.asc", "limit": 10000,
                "skip": skip, "fields": "ticker,category,relatedtickers,firstpricedate,lastpricedate,permaticker"})
            if part.status_code != 429 or wait is None:
                break
            time.sleep(wait)
        part.raise_for_status()
        parts.append(part.text.splitlines())
        if len(parts[-1]) <= 10000:              # the header is one of the lines
            rows = [row for lines in parts for row in lines[1:]]
            return answer.content.decode("utf-8"), "\n".join([parts[0][0], *rows])
        skip += 10000
        time.sleep(3)


# ---------------------------------------------------------------- matching


def owners(entry, users: dict, entries: pd.DataFrame) -> list[tuple]:
    """Who had a ticker during one entry of the list: [(security, first day, day after the last)]."""
    ticker, first, after = entry.ticker, entry.first, entry.after
    pieces, rivals = [], [s for s in users[ticker] if s.first < after and s.last >= first]

    # An earlier user keeps the ticker until it stops trading. The rest of the entry belongs to someone else.
    early = [s for s in rivals if s.base == ticker and s.last + NEAR < after]
    for s in sorted(early, key=lambda s: s.last):
        pieces.append((s, first, s.last + DAY))
        first = s.last + DAY
    rivals = [s for s in rivals if s.last + NEAR >= after and s.last >= first]

    # A company that stopped trading as the entry ended
    same = [s for s in rivals if s.base == ticker]
    if gone := [s for s in same if after < END and s.last <= after + NEAR and s.first <= first + NEAR]:
        return [*pieces, (min(gone, key=lambda s: plain(s.ticker) != ticker), first, after)]

    # A company that moved to another ticker during the entry, which made room for a younger one
    own = entries[(entries["first"] > first) & (entries["first"] < after) & (entries["ticker"] != ticker)]
    for s in (s for s in rivals if s.base != ticker):
        moved = own[own["ticker"].isin(s.tickers)]["first"].min()                     # not a time if it never moved
        if young := [y for y in same if first + NEAR < y.first <= moved]:
            return [*pieces, (s, first, moved), (young[0], moved, after)]

    # Otherwise: one that goes on under another ticker the next day, then today's user, then a former one
    next_day = set(entries[entries["first"] == after]["ticker"]) - {ticker}

    def rank(s) -> tuple:
        return (s.first > first + NEAR, s.base not in next_day, not s.tickers & next_day, plain(s.ticker) != ticker,
                s.base != ticker, s.ticker)
    return [*pieces, (min(rivals, key=rank), first, after)] if rivals else [*pieces, (None, first, after)]


def build(members_text: str, securities_text: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The table for configs/, and the private one with each company's ticker of today and its trading days."""
    entries, listed = read_entries(members_text), read_securities(securities_text)
    users, last_ticker = defaultdict(list), {s.ticker: s for s in listed}
    for s in listed:
        for ticker in s.tickers:
            users[ticker].append(s)
    rows = []
    for entry in entries.itertuples():
        by_hand = BY_HAND.get((entry.ticker, entry.first))
        found = [(last_ticker[t], a, b) for t, a, b in by_hand] if by_hand else owners(entry, users, entries)
        rows += [(s and s.id, entry.ticker, entry.company, a, b) for s, a, b in found]
    table = pd.DataFrame(rows, columns=["id", "ticker", "company", "first", "after"])
    if len(lost := table[table["id"].isna()]):
        raise SystemExit(f"nobody found for {', '.join(lost['ticker'])}")
    table = table.sort_values(["id", "first"], kind="stable").reset_index(drop=True)
    for (ticker, listed_day), real in DATES.items():
        i = table.index[(table["ticker"] == ticker) & (table["first"] == listed_day)].item()
        table.loc[i, "first"] = table.loc[i - 1, "after"] = real             # the row before is the old ticker
    newest = table.groupby("id").tail(1).set_index("id")
    year = (newest["after"] - DAY).dt.year.astype(str)
    names = newest["ticker"].where(newest["after"] == END, newest["ticker"] + "-" + year)
    if names.duplicated().any():
        raise SystemExit(f"one ID for two companies: {', '.join(names[names.duplicated()])}")
    security = table["id"].map(names)
    table = pd.DataFrame({"security": security, "ticker": table["ticker"],
                          "company": security.map(NAMES).fillna(table["company"]),
                          "first_day": table["first"], "last_day": table["after"] - DAY})
    private = pd.DataFrame(
        [(names[s.id], plain(s.ticker), s.first, min(s.last, END - DAY)) for s in listed if s.id in names],
        columns=["security", "ticker_today", "first_trade", "last_trade"])
    return (t.sort_values(list(t.columns[[0, -2]])).reset_index(drop=True) for t in (table, private))


# ---------------------------------------------------------------- proving


def closes(ticker: str, as_of, days: pd.DatetimeIndex) -> pd.Series:
    """Alpaca's closing prices on these days, for the company that had the ticker on the day as_of."""
    pages = open_provider("alpaca")._pages(f"/v2/stocks/{ticker}/bars", {
        "timeframe": "1Day", "start": f"{days[0]:%Y-%m-%d}T00:00:00Z", "end": f"{days[-1]:%Y-%m-%d}T12:00:00Z",
        "adjustment": "raw", "feed": "sip", "asof": f"{as_of:%Y-%m-%d}", "limit": 1000})
    return pd.Series({day(bar["t"][:10]): bar["c"] for page in pages for bar in page.get("bars") or []}, dtype=float)


def changes(table: pd.DataFrame) -> pd.DataFrame:
    """Every company that had another ticker the last time it was in the index, since Alpaca's prices begin in 2016."""
    table = table.sort_values(["security", "first_day"])
    before = table.groupby("security").shift()
    found = table.assign(old=before["ticker"], old_last_day=before["last_day"])
    found = found[found["old"].notna() & (found["old"] != found["ticker"])]
    return found[found["old_last_day"] > "2016-01-12"].sort_values("first_day")


def prove(change, ticker_today: dict) -> dict:
    """Is it one company? Then the new ticker's history has the old ticker's prices from before the change."""
    start, end = change.first_day, change.old_last_day
    before = sessions((end - 14 * DAY).date(), end.date())[-6:]
    old, new = closes(change.old, before[-1], before), closes(change.ticker, change.last_day, before)
    # The date is right if the old ticker was still in use on the last day before, and no longer on the first one after.
    # A company that came back later changed its ticker outside the index, so there is no date to check.
    right = before[-1] in old
    if start == end + DAY:
        first = pd.DatetimeIndex([start])
        now, still = closes(change.ticker, start, first), closes(change.old, start, first)
        right = right and len(now) and not now.equals(still)
    result = {"security": change.security, "old": change.old, "new": change.ticker, "first_day": f"{start:%Y-%m-%d}",
              "date": bool(right), "proof": "notice" if change.ticker in NOTICES else "none"}
    if len(old) and old.equals(new):
        return result | {"proof": "alpaca"}
    try:                                         # Yahoo knows a company by its ticker of today
        found = open_provider("yfinance").fetch(ticker_today[change.security], before[0].date(), LAST_OPEN_DATE)
    except NoData:
        return result
    # It may have adjusted these days for something that it does not list, but then for all of them alike
    ratio = (found.prices["close"].reindex(old.index) / old).to_numpy()
    return result | {"proof": "yfinance"} if len(ratio) and ratio.max() / ratio.min() - 1 < 0.002 else result


def prove_all() -> dict:
    ticker_today = pd.read_csv(LOCAL, keep_default_na=False).set_index("security")["ticker_today"].to_dict()
    with ThreadPoolExecutor(4) as pool:
        proofs = list(pool.map(lambda change: prove(change, ticker_today), changes(members()).itertuples()))
    for p in proofs:
        if p["proof"] != "alpaca" or not p["date"]:
            print(f"  {p['old']} > {p['new']} on {p['first_day']}: proof {p['proof']}, "
                  f"date {'right' if p['date'] else 'WRONG'}")
    count = {name: sum(p["proof"] == name for p in proofs) for name in ("alpaca", "yfinance", "notice", "none")}
    right = sum(p["date"] for p in proofs)
    print(f"{len(proofs)} ticker changes since 2016, {right} dates right, proved by: {count}")
    return {"changes": len(proofs), "dates_right": right, **count, "proofs": proofs}


def main(args: list[str]):
    if "--prove" in args and "--log" in args:
        with new_run("check", model="company-ids", dataset=f"tickers-{datetime.now(UTC):%Y%m%d}",
                     universe="index_members", first=FIRST.date(), last=LAST_OPEN_DATE,
                     note="Does every ticker change in configs/index_members.csv agree with prices?") as run:
            run.metrics(**prove_all())
        print(f"logged as run {run.name}")
        return
    if "--prove" in args:
        prove_all()
        return
    table, private = build(*download())
    print(f"{table['security'].nunique()} companies in {len(table)} rows, {len(changes(table))} changes since 2016")
    if TABLE.exists():
        both = members().merge(table, how="outer", indicator=True)
        for row in both[both["_merge"] != "both"].itertuples():
            print(f"  {'only in the file' if row._merge == 'left_only' else 'new'}: {row.security}, {row.ticker}, "
                  f"{row.first_day:%Y-%m-%d} to {row.last_day:%Y-%m-%d}")
    if "--write" in args:
        table.to_csv(TABLE, index=False, encoding="utf-8", lineterminator="\n", date_format="%Y-%m-%d")
        LOCAL.parent.mkdir(parents=True, exist_ok=True)
        private.to_csv(LOCAL, index=False, encoding="utf-8", lineterminator="\n", date_format="%Y-%m-%d")
        print(f"saved {TABLE.relative_to(ROOT)} and, on this computer only, {LOCAL.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
