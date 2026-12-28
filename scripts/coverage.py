"""How much of the index do the free sources cover? (1.4 in the plan, for Gate 1)

    python scripts/coverage.py          # ask both sources for every member since 2016, in about three minutes
    python scripts/coverage.py --log    # and record the run, with reports/coverage.md

A member-day is one company on one trading day on which it was in the index. It is covered if a source has the opening
and the closing price of that company, and shares were really traded. Where both sources have a day, their prices are
compared as well. Only counts are kept. The dataset itself is downloaded in 2.5, once Gate 1 is passed.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from sharpee.config import LAST_OPEN_DATE, ROOT, load_settings
from sharpee.ingestion import Download, NoData, open_provider
from sharpee.ingestion.securities import members, members_on
from sharpee.ingestion.tables import as_traded, later_splits
from sharpee.registry import new_run
from sharpee.validation.calendar import sessions

SETTINGS = load_settings()
FIRST = SETTINGS.data.first_decision_date
FAILED = SETTINGS.gates.coverage.failed                            # with their last day of trading
PRIVATE = ROOT / "data" / "reference" / "securities.csv"           # today's tickers, from scripts/index_members.py
AT_ONCE = {"yfinance": 4, "alpaca": 6}                             # requests at the same time
IN_ONE_REQUEST = 20                                                # companies, for Alpaca
NOTICEABLE, LARGE = 0.001, 0.01                                    # differences between two prices
WEEKS = 21                                                         # trading days
DISPUTED, CONTROL = 40, 10                                         # prices that the referee looks at, of each kind
AUCTION = {"open": ("09:30", "09:40"), "close": ("15:59", "16:05")}             # in New York
NOT_FAILED = {"RTN-2020"}       # lost half in the crash of March 2020, and then merged with United Technologies


def entries() -> pd.DataFrame:
    """Every ticker that a company had in the index since 2016, on which days."""
    table = members()
    table = table[table["last_day"] >= pd.Timestamp(FIRST)].copy()
    table["first_day"] = table["first_day"].clip(lower=pd.Timestamp(FIRST))
    return table


def member_days(table: pd.DataFrame) -> dict[str, pd.DatetimeIndex]:
    """The trading days on which each company was in the index."""
    days = sessions(FIRST, LAST_OPEN_DATE)
    found = {}
    for row in table.itertuples():
        mine = days[(days >= row.first_day) & (days <= row.last_day)]
        found[row.security] = found[row.security].union(mine) if row.security in found else mine
    return found


def ask_alpaca(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Each ticker is asked for as of its last day in the index, and only its own days are used. So it does not matter
    which ticker changes Alpaca knows."""
    batches = []
    for last, rows in table.sort_values("first_day").groupby("last_day"):
        for start in range(0, len(rows), IN_ONE_REQUEST):
            batches.append((last, rows.iloc[start:start + IN_ONE_REQUEST]))

    def ask(batch) -> list[tuple[str, pd.DataFrame]]:
        last, rows = batch
        prices = open_provider("alpaca").daily(list(rows["ticker"]), rows["first_day"].min().date(), last.date())
        return [(row.security, prices[row.ticker].loc[row.first_day:row.last_day]) for row in rows.itertuples()
                if row.ticker in prices]
    with ThreadPoolExecutor(AT_ONCE["alpaca"]) as pool:
        parts = [part for answer in pool.map(ask, batches) for part in answer]
    found = {}
    for security, prices in parts:
        found.setdefault(security, []).append(prices)
    return {security: pd.concat(prices).sort_index() for security, prices in found.items()}


def fill_alpaca(table: pd.DataFrame, found: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Alpaca loses a company's past when its shares get a new number, as in a reverse split. Asked as of a day before
    that, it still has it."""
    source, days = open_provider("alpaca"), sessions(FIRST, LAST_OPEN_DATE)

    def fill(row) -> tuple[str, list[pd.DataFrame]]:
        more, have = [], found[row.security].index if row.security in found else days[:0]
        missing = days[(days >= row.first_day) & (days <= row.last_day)].difference(have)
        while len(missing):
            answer = source.daily([row.ticker], missing[0].date(), missing[-1].date()).get(row.ticker)
            new = answer[answer.index.isin(missing)] if answer is not None else []
            if not len(new):
                break
            more.append(new)
            missing = missing.difference(new.index)
        return row.security, more
    with ThreadPoolExecutor(AT_ONCE["alpaca"]) as pool:
        for security, more in pool.map(fill, table.itertuples()):
            if more:
                found[security] = pd.concat([found[security], *more] if security in found else more).sort_index()
    return found


def ask_yahoo(securities: list[str]) -> dict[str, Download]:
    """Yahoo knows a company only by its ticker of today."""
    today = pd.read_csv(PRIVATE, keep_default_na=False).set_index("security")["ticker_today"]
    source = open_provider("yfinance")

    def ask(security: str) -> Download | None:
        try:
            return source.fetch(today[security], FIRST, LAST_OPEN_DATE)
        except NoData:
            return None
    with ThreadPoolExecutor(AT_ONCE["yfinance"]) as pool:
        answers = pool.map(ask, securities)
        return {security: download for security, download in zip(securities, answers, strict=True) if download}


# ---------------------------------------------------------------- counting


def traded_days(prices: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The member-days that count. Sources fill some days without trading with the price of the day before."""
    return prices.index[(prices["volume"] > 0) & prices[["open", "close"]].notna().all(axis=1)].intersection(days)


def ratio(yahoo: Download, alpaca: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Alpaca's opening and closing prices divided by Yahoo's, as traded, on the member-days that both have.

    kind says what Yahoo's prices are on that day:
        same       the same company
        unlisted   the same, but adjusted for a spin-off that Yahoo does not list: apart by one factor for a long time
        other      another company: apart by something that changes from week to week
    """
    traded = as_traded(yahoo)
    later = later_splits(traded, Download(alpaca, yahoo.actions.iloc[:0]))
    both = traded_days(yahoo.prices, days).intersection(traded_days(alpaca, days))
    result = (alpaca[["open", "close"]] / traded.prices[["open", "close"]] / later).loc[both]
    level = result["close"].rolling(WEEKS, center=True, min_periods=1).median()
    run = (level.round(3) != level.round(3).shift()).cumsum()
    steady = run.map(run.value_counts()) >= WEEKS
    result["kind"] = np.where((level - 1).abs() < 0.003, "same", np.where(steady, "unlisted", "other"))
    result[["open", "close"]] = result[["open", "close"]].div(level.where(result["kind"] == "unlisted", 1), axis=0)
    return result


def by_year(days: list[pd.DatetimeIndex]) -> dict[str, int]:
    count = pd.Series(np.concatenate([d.year for d in days])).value_counts().sort_index()
    return {str(year): int(n) for year, n in count.items()}


def fallen(alpaca: dict, days: dict) -> dict[str, float]:
    """Companies that left the index and stopped trading after losing more than 40% in their last 60 days."""
    last_trade = pd.read_csv(PRIVATE, parse_dates=["last_trade"]).set_index("security")["last_trade"]
    found = {}
    for security, mine in days.items():
        gone = mine[-1] < pd.Timestamp(LAST_OPEN_DATE) and last_trade[security] <= mine[-1] + pd.Timedelta(days=20)
        closes = alpaca[security]["close"].dropna().tail(60)
        if gone and closes.iloc[-1] / closes.max() < 0.6:
            found[security] = round(float(closes.iloc[-1] / closes.max() - 1), 3)
    return found


# ---------------------------------------------------------------- the referee


def busiest_minute(ticker: str, day: pd.Timestamp, kind: str) -> float:
    """The average price in the busiest minute around the opening or the closing auction. It is nearly always the
    auction itself, which sets the official price."""
    first, last = (pd.Timestamp(f"{day:%Y-%m-%d} {time}", tz="America/New_York").isoformat() for time in AUCTION[kind])
    pages = open_provider("alpaca")._pages(f"/v2/stocks/{ticker}/bars", {
        "timeframe": "1Min", "start": first, "end": last, "adjustment": "raw", "feed": "sip",
        "asof": f"{day:%Y-%m-%d}", "limit": 100})
    bars = [bar for page in pages for bar in page.get("bars") or []]
    return max(bars, key=lambda bar: bar["v"])["vw"] if bars else np.nan


def judge(ratios: pd.DataFrame, alpaca: dict) -> dict:
    """Who is nearer to the referee where the two sources are more than 1% apart? And how near is the referee to both on
    ordinary days?"""
    pick, result = np.random.default_rng(0), {}
    for kind in AUCTION:
        apart = (ratios[kind] - 1).abs()
        disputed, normal = ratios[apart > LARGE], ratios[apart < 0.0001]
        jobs = [group.iloc[np.sort(pick.permutation(len(group))[:size])]
                for group, size in ((disputed, DISPUTED), (normal, CONTROL))]
        rows = pd.concat(jobs).reset_index()

        def distance(row, kind=kind) -> tuple[float, float]:
            ticker = members_on(row.date).set_index("security")["ticker"][row.security]
            price, real = float(alpaca[row.security].loc[row.date, kind]), busiest_minute(ticker, row.date, kind)
            return abs(price / getattr(row, kind) / real - 1), abs(price / real - 1)
        with ThreadPoolExecutor(AT_ONCE["alpaca"]) as pool:
            found = pd.DataFrame(list(pool.map(distance, rows.itertuples())), columns=["yfinance", "alpaca"])
        ours, control = found.iloc[:len(jobs[0])].dropna(), found.iloc[len(jobs[0]):].dropna()
        result[kind] = {"disputed": len(disputed), "looked_at": len(ours),
                        "yfinance_nearer": int((ours["yfinance"] < ours["alpaca"]).sum()),
                        "alpaca_nearer": int((ours["alpaca"] < ours["yfinance"]).sum()),
                        "ordinary_distance": round(float(control.max(axis=1).median()), 5)}
    return result


# ---------------------------------------------------------------- reporting


def measure() -> dict:
    table = entries()
    days = member_days(table)
    with ThreadPoolExecutor(2) as pool:
        alpaca, yahoo = pool.submit(ask_alpaca, table), pool.submit(ask_yahoo, sorted(days))
        alpaca, yahoo = fill_alpaca(table, alpaca.result()), yahoo.result()
    have = {"yfinance": {}, "alpaca": {s: traded_days(prices, days[s]) for s, prices in alpaca.items()}}
    ratios = []
    for security, download in yahoo.items():
        if not len(traded_days(download.prices, days[security])):
            continue                             # only what was left of its shares after it had failed
        found = ratio(download, alpaca[security], days[security])
        ratios.append(found.assign(security=security))
        other = found.index[found["kind"] == "other"]
        have["yfinance"][security] = traded_days(download.prices, days[security]).difference(other)
    ratios = pd.concat(ratios)
    same = ratios[ratios["kind"] != "other"]
    nothing = pd.DatetimeIndex([])
    missing = {source: {s: len(d.difference(have[source].get(s, nothing))) for s, d in days.items()} for source in have}
    either = [have["alpaca"].get(s, nothing).union(have["yfinance"].get(s, nothing)) for s in days]
    lost = {}
    for security, last in FAILED.items():
        until = days[security][days[security] <= pd.Timestamp(last)]
        lost[security] = {source: len(until.difference(have[source].get(security, nothing))) for source in have}

    def share(rows: pd.DataFrame, kind: str, limit: float) -> float:
        return round(float(((rows[kind] - 1).abs() > limit).mean()), 6)
    years = {str(year): rows for year, rows in same.groupby(same.index.year)}
    large = {kind: ((same[kind] - 1).abs() > LARGE).groupby(level=0).sum().nlargest(4) for kind in AUCTION}
    return {
        "companies": len(days), "days": len(sessions(FIRST, LAST_OPEN_DATE)),
        "member_days": by_year(list(days.values())),
        "covered": {**{source: by_year(list(found.values())) for source, found in have.items()},
                    "either": by_year(either)},
        "missing": {source: {s: n for s, n in sorted(found.items()) if n} for source, found in missing.items()},
        "member_days_of": {s: len(days[s]) for s in sorted(days) if missing["yfinance"][s] or missing["alpaca"][s]},
        "failed": lost, "fallen": {s: loss for s, loss in fallen(alpaca, days).items() if s not in NOT_FAILED},
        "compared": len(same),
        "apart": {year: {f"{kind}_{name}": share(rows, kind, limit) for kind in AUCTION
                         for name, limit in (("noticeable", NOTICEABLE), ("large", LARGE))}
                  for year, rows in years.items()},
        "worst_days": {kind: {f"{day:%Y-%m-%d}": int(n) for day, n in worst.items()} for kind, worst in large.items()},
        "unlisted": {s: len(rows) for s, rows in ratios[ratios["kind"] == "unlisted"].groupby("security")},
        "other_company": {s: len(rows) for s, rows in ratios[ratios["kind"] == "other"].groupby("security")},
        "referee": judge(same.rename_axis("date"), alpaca)}


def lines(header: list[str], rows: list[list]) -> str:
    return "\n".join(f"| {' | '.join(map(str, row))} |" for row in [header, ["---"] * len(header), *rows])


def report(found: dict) -> str:
    """The whole page from the logged numbers alone."""
    names = members().groupby("security")["company"].last()
    member_days, covered = found["member_days"], found["covered"]
    total = sum(member_days.values())
    gone = [s for s, n in found["missing"]["yfinance"].items() if n == found["member_days_of"][s]]
    partly = {s: n for s, n in found["missing"]["yfinance"].items() if s not in gone and n > 5}
    few = len(found["missing"]["yfinance"]) - len(gone) - len(partly)
    alpaca = found["missing"]["alpaca"]
    limit = SETTINGS.gates.coverage.min_share

    def percent(source: str, year: str) -> str:
        share = covered[source].get(year, 0) / member_days[year]
        return f"{share:.1%}" if share >= limit else f"**{share:.1%}**"

    def judged(kind: str) -> list:
        r = found["referee"][kind]
        return [f"{'Opening' if kind == 'open' else 'Closing'} prices", f"{r['disputed']:,}", r["looked_at"],
                f"{r['yfinance_nearer'] / r['looked_at']:.0%}", f"{r['alpaca_nearer'] / r['looked_at']:.0%}",
                f"{r['ordinary_distance']:.2%}"]
    return "\n\n".join([
        "# How much of the index do free sources cover?",
        "Counted for step 1.4 in the [plan](../docs/overhaul_plan.md): every company that was in the S&P 500 on each "
        f"of the {found['days']:,} trading days from 2016 to 2025. That is {found['companies']} companies and "
        f"{total:,} member-days. A member-day is covered if the source has the opening and the closing price, and "
        "shares were really traded.",
        "## Share of member-days with prices",
        lines(["Year", "Member-days", "yfinance", "alpaca", "Either of them"],
              [[year, f"{n:,}", *(percent(source, year) for source in covered)] for year, n in member_days.items()]),
        f"Gate 1 asks for {limit:.0%} in every year. Shares below that are bold.",
        "## Companies that failed while in the index",
        "Gate 1 does not pass without their prices.",
        lines(["Company", "Last day of trading", "Days missing at yfinance", "Days missing at alpaca"],
              [[names[s], f"{FAILED[s]}", n["yfinance"], n["alpaca"]] for s, n in found["failed"].items()]),
        "## What is missing",
        f"**alpaca:** {sum(alpaca.values())} member-days in {len(alpaca)} companies. There was no regular trading on "
        "these days. Nearly all lie between a company's last trading day and the day it left the index, and the others "
        "are halts.",
        f"**yfinance:** {len(gone)} companies are missing entirely. They have left the market since, and Yahoo drops "
        f"such companies: {', '.join(f'{names[s]} ({s})' for s in gone)}.",
        f"Another {len(partly)} are missing in part, and {few} on single days:",
        lines(["Company", "Member-days missing", "Why"], [
            [f"{names[s]} ({s})", f"{n:,} of {found['member_days_of'][s]:,}",
             "Yahoo has another company's prices" if s in found["other_company"] else "Yahoo's prices begin later"]
            for s, n in partly.items()]),
        "## Do the two sources agree?",
        f"Compared on {found['compared']:,} member-days, as traded. The numbers are shares of days.",
        lines(["Year", "Close more than 0.1% apart", "Close more than 1% apart", "Open more than 0.1% apart",
               "Open more than 1% apart"], [
            [year, *(f"{found['apart'][year][f'{kind}_{name}']:.2%}" for kind in ("close", "open")
                     for name in ("noticeable", "large"))] for year in found["apart"]]),
        "Large differences come in clusters. Most companies more than 1% apart: " + "; ".join(
            f"{'opening' if kind == 'open' else 'closing'} prices on " + ", ".join(
                f"{day} ({n})" for day, n in found["worst_days"][kind].items()) for kind in ("close", "open")) + ".",
        f"Yahoo has adjusted {', '.join(names[s] for s in found['unlisted'])} for a spin-off that it does not list.",
        "## Who is right when they disagree?",
        "Alpaca also has prices minute by minute. The busiest minute around the opening and the closing auction shows "
        "the official price, so it can act as a referee. It looked at a random sample of the prices that are more than "
        "1% apart.",
        lines(["Price", "Disputed", "Looked at", "yfinance is nearer", "alpaca is nearer",
               "Referee's distance on ordinary days"], [judged("close"), judged("open")]),
        "Repeat it with `python scripts/coverage.py`.",
    ])


def main(args: list[str]):
    if "--log" not in args:
        print(report(measure()))
        return
    with new_run("check", model="coverage", dataset=f"index-{datetime.now(UTC):%Y%m%d}", universe="index_members",
                 first=FIRST, last=LAST_OPEN_DATE,
                 note="Share of the index with prices, per year and source, for Gate 1") as run:
        found = measure()
        run.metrics(**found)
        path = run.write_report("coverage.md", report(found))
    print(f"logged as run {run.name}, see {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
