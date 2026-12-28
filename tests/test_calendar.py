"""The trading calendar follows the exchange's holidays, without asking a price source."""

from datetime import date

import pytest

from sharpee.ingestion.provider import DAY
from sharpee.validation.calendar import sessions

# Trading days per year, as the New York Stock Exchange had them
YEARS = {2014: 252, 2015: 252, 2016: 252, 2017: 251, 2018: 251, 2019: 252, 2020: 253, 2021: 252, 2022: 251, 2023: 250,
         2024: 252, 2025: 250}


def test_every_year_has_the_right_number_of_days():
    assert {year: len(sessions(date(year, 1, 1), date(year, 12, 31))) for year in YEARS} == YEARS


@pytest.mark.parametrize("day, traded", [
    (date(2018, 12, 5), False),        # in honour of George H. W. Bush
    (date(2025, 1, 9), False),         # in honour of Jimmy Carter
    (date(2021, 6, 18), True),         # Juneteenth became a holiday of the exchange one year later
    (date(2022, 6, 20), False),
    (date(2021, 12, 31), True),        # New Year's Day was a Saturday, and is not moved
    (date(2023, 1, 2), False),         # New Year's Day was a Sunday
    (date(2021, 12, 24), False),       # Christmas Day was a Saturday
    (date(2024, 3, 29), False),        # Good Friday
    (date(2024, 11, 29), True),        # closes early
    (date(2024, 6, 1), False),         # a Saturday
])
def test_single_days(day, traded):
    assert len(sessions(day, day)) == traded


def test_the_days_have_the_same_form_as_those_of_every_source():
    days = sessions(date(2021, 3, 1), date(2021, 3, 3))
    assert days.dtype == DAY and days.name == "date" and [d.day for d in days] == [1, 2, 3]
