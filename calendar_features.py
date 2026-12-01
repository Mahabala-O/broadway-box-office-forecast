"""Calendar and holiday features shared by train_and_save.py and app.py.

Broadway reports run Monday through Sunday, labeled by the Sunday "week ending" date.
A week is tagged with a holiday when the holiday falls inside that Monday-Sunday week.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dateutil.easter import easter

WEEKS_PER_YEAR = 365.25 / 7       # period for the week-of-year sin/cos

# Holiday weeks, grouped by how they behave at the box office
HOLIDAY_GROUPS = {
    "Holiday peaks": ["Thanksgiving", "Christmas", "New Year's"],
    "School breaks": ["Presidents' Day", "Easter & spring break"],
    "Summer long weekends": ["Memorial Day", "July 4", "Labor Day"],
}
HOLIDAYS = [h for group in HOLIDAY_GROUPS.values() for h in group]
HOLIDAY_NOTES = {
    "Thanksgiving": "Week containing Thanksgiving Day",
    "Christmas": "Week containing December 25",
    "New Year's": "Week containing January 1 (the week after Christmas week)",
    "Presidents' Day": "Two weeks: the long weekend (week ending the Sunday before) and the "
                       "midwinter school break (week containing the holiday Monday)",
    "Easter & spring break": "Two weeks: Holy Week (week ending Easter Sunday) and the week after",
    "Memorial Day": "Week containing Memorial Day (last Monday in May)",
    "July 4": "Week containing July 4",
    "Labor Day": "Week containing Labor Day (first Monday in September)",
}

# Flags used by the original SARIMAX (as in the notebook and slides)
BASE_HOLIDAY_FLAGS = ["christmas", "new_year", "thanksgiving"]
# Extra flags for the "SARIMAX + all holidays" variant
EXTRA_HOLIDAY_FLAGS = {"presidents_day": "Presidents' Day", "easter_break": "Easter & spring break",
                       "memorial_day": "Memorial Day", "july_4": "July 4", "labor_day": "Labor Day"}
CALENDAR_EXOG = ["week_sin", "week_cos", "month_sin", "month_cos"]


def _week_end(d: pd.Timestamp) -> pd.Timestamp:
    """Sunday that ends the Monday-Sunday week containing d."""
    return (d + pd.Timedelta(days=6 - d.dayofweek)).normalize()


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    days = pd.date_range(pd.Timestamp(year, month, 1), pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0))
    hits = [d for d in days if d.dayofweek == weekday]
    return hits[n - 1] if n > 0 else hits[-1]


def holiday_weeks(years) -> dict[pd.Timestamp, str]:
    """Map each holiday week-ending date to its holiday name."""
    out: dict[pd.Timestamp, str] = {}
    week = pd.Timedelta(weeks=1)
    for y in years:
        out[_week_end(_nth_weekday(y, 11, 3, 4))] = "Thanksgiving"
        out[_week_end(pd.Timestamp(y, 12, 25))] = "Christmas"
        out[_week_end(pd.Timestamp(y, 1, 1))] = "New Year's"
        presidents = _week_end(_nth_weekday(y, 2, 0, 3))
        out[presidents - week] = "Presidents' Day"
        out[presidents] = "Presidents' Day"
        easter_sunday = pd.Timestamp(easter(y))
        out[easter_sunday] = "Easter & spring break"
        out[easter_sunday + week] = "Easter & spring break"
        out[_week_end(_nth_weekday(y, 5, 0, -1))] = "Memorial Day"
        out[_week_end(pd.Timestamp(y, 7, 4))] = "July 4"
        out[_week_end(_nth_weekday(y, 9, 0, 1))] = "Labor Day"
    return out


def holiday_labels(idx: pd.DatetimeIndex) -> pd.Series:
    """Holiday name for each week-ending date, or NaN for a regular week."""
    years = range(idx.min().year - 1, idx.max().year + 2)
    lookup = holiday_weeks(years)
    return pd.Series([lookup.get(pd.Timestamp(d).normalize()) for d in idx], index=idx, dtype="object")


def calendar_features(idx: pd.DatetimeIndex, origin: pd.Timestamp) -> pd.DataFrame:
    out = pd.DataFrame(index=idx)
    week = idx.isocalendar().week.to_numpy().astype(float)
    out["week_sin"] = np.sin(2 * np.pi * week / WEEKS_PER_YEAR)
    out["week_cos"] = np.cos(2 * np.pi * week / WEEKS_PER_YEAR)
    out["month_sin"] = np.sin(2 * np.pi * idx.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * idx.month / 12)
    out["time_years"] = (idx - origin).days / 365.25
    return out


def holiday_flags(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """0/1 columns: the three original flags plus the five extra holidays."""
    labels = holiday_labels(idx)
    out = pd.DataFrame(index=idx)
    out["christmas"] = (labels == "Christmas").astype(int)
    out["new_year"] = (labels == "New Year's").astype(int)
    out["thanksgiving"] = (labels == "Thanksgiving").astype(int)
    for col, name in EXTRA_HOLIDAY_FLAGS.items():
        out[col] = (labels == name).astype(int)
    return out


def sarimax_exog(idx: pd.DatetimeIndex, origin: pd.Timestamp, columns: list[str]) -> pd.DataFrame:
    return calendar_features(idx, origin).join(holiday_flags(idx))[columns]
