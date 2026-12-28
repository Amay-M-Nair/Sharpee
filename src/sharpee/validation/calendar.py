"""The days on which US stocks trade, from the holidays of the New York Stock Exchange.

Everywhere else, SPY defines the trading calendar. This one comes from no price source, so it can show that a source,
or SPY itself, misses a day.
"""

from datetime import date

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)


class Holidays(AbstractHolidayCalendar):
    """Days without trading since 2013. Days on which the exchange closes early are trading days."""

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),       # on a Saturday, it is not moved
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
        Holiday("In honour of George H. W. Bush", year=2018, month=12, day=5),
        Holiday("In honour of Jimmy Carter", year=2025, month=1, day=9),
    ]


def sessions(first: date, last: date) -> pd.DatetimeIndex:
    """Every trading day from first to last, both included."""
    return pd.bdate_range(first, last).difference(Holidays().holidays(first, last)).rename("date")
