"""Time to expiry in trading years.

Volatility is measured per trading day and annualised over 252 trading days (Hull), so time to
expiry counts trading days too: weekdays on which the option's exchange is open. Counting
exchange holidays as well would lengthen T by one to three days over a year-end.

    US       NYSE holiday rules. CME settles no energy futures or options on these days either,
             so WTI and the ETFs (USO, BNO) share the calendar.
    ICE      ICE Futures Europe, Brent: closed on Christmas Day and New Year's Day, open on
             Boxing Day and on US holidays (ICE holiday schedule, 2025). Good Friday is
             assumed closed, as for the US exchanges; ICE has not been checked for it.
"""

import numpy as np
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

from aoo.vol import TRADING_DAYS


class USExchangeCalendar(AbstractHolidayCalendar):
    rules = [
        # NYSE does not close on Friday 31 December when New Year's Day is a Saturday.
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


class ICEFuturesEuropeCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1),
        GoodFriday,
        Holiday("Christmas Day", month=12, day=25),
    ]


CALENDARS = {"US": USExchangeCalendar(), "ICE": ICEFuturesEuropeCalendar()}


def exchange_holidays(calendar: str, start, end) -> np.ndarray:
    """Holidays of calendar ('US' or 'ICE') from start to end, as numpy dates."""
    days = CALENDARS[calendar].holidays(pd.Timestamp(start), pd.Timestamp(end))
    return days.values.astype("datetime64[D]")


def trading_years(start, end, holidays=()) -> float:
    """Trading days from start (counted) to end (not counted), over 252."""
    days = np.busday_count(pd.Timestamp(start).date(), pd.Timestamp(end).date(), holidays=holidays)
    return days / TRADING_DAYS
