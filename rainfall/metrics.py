"""Rainfall insight metrics: weekly binning, thresholds, dry spells, scoring.

All rainfall inputs are DAILY TOTALS in mm (block-mean already applied).

Definitions (as specified by the field team):
    * season      : Sep 1 - Dec 31
    * week        : fixed 7-day bins from Sep 1 (Week 1 = Sep 1-7, ...).
                    The final bin (Dec 29-31) is a 3-day partial week and is
                    flagged n_days<7 and excluded from the plantation ranking.
    * rainy day   : daily rainfall  > 1 mm
    * extreme day : daily rainfall  > 5 mm
    * dry day     : daily rainfall  < 1 mm
    * dry spell   : reported two ways per week -- count of dry days, and the
                    longest run of consecutive dry days within the week.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

SEASON_START_MONTH = 9   # September
SEASON_END_MONTH = 12    # December
RAINY_MM = 1.0
EXTREME_MM = 5.0
DRY_MM = 1.0
FULL_WEEK_DAYS = 7


# Named seasons (start/end month, inclusive). Weeks are fixed 7-day bins from
# the 1st of the start month.
SEASONS = {
    "planting": {"start_month": 9, "end_month": 12, "label": "Sep–Dec"},   # 5-yr analysis
    "monsoon": {"start_month": 5, "end_month": 8, "label": "May–Aug"},      # current-year actual
}
_LAST_DAY = {5: 31, 8: 31, 9: 30, 12: 31}


def season_dates(year: int, start_month: int = SEASON_START_MONTH,
                 end_month: int = SEASON_END_MONTH) -> list[date]:
    """All calendar dates from ``start_month`` 1 to ``end_month`` end of ``year``."""
    d = date(year, start_month, 1)
    end = date(year, end_month, _LAST_DAY[end_month])
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=1)
    return out


def week_of(d: date, start_month: int = SEASON_START_MONTH) -> int:
    """1-based fixed-7-day week index counted from ``start_month`` 1 of that year."""
    offset = (d - date(d.year, start_month, 1)).days
    return offset // FULL_WEEK_DAYS + 1


def longest_dry_run(daily_mm, dry_mm: float = DRY_MM) -> int:
    """Longest run of consecutive dry days (rainfall < ``dry_mm``) in a sequence."""
    best = run = 0
    for v in daily_mm:
        if v is not None and not (isinstance(v, float) and np.isnan(v)) and v < dry_mm:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def weekly_by_year(daily: pd.DataFrame, start_month: int = SEASON_START_MONTH,
                   rainy_mm: float = RAINY_MM, extreme_mm: float = EXTREME_MM,
                   dry_mm: float | None = None, min_valid_days: int = 0) -> pd.DataFrame:
    """Per (block, year, week) metrics from a daily block-rainfall table.

    ``daily`` columns: block, date (datetime), rain_mm (daily total mm).
    ``rainy_mm`` is the (user-configurable) rainy-day threshold; a dry day is
    below ``dry_mm`` (defaults to the same threshold, so rainy/dry are
    complementary). ``extreme_mm`` stays a fixed heavy-rain marker. Weeks with
    fewer than ``min_valid_days`` days of data get NaN metrics, so a source gap
    reads as blank rather than as no rain.
    """
    if dry_mm is None:
        dry_mm = rainy_mm
    # vectorised: a region has 300k+ block-weeks, too many to loop over in Python
    df = daily[["block", "date", "rain_mm"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    starts = pd.to_datetime(pd.DataFrame({"year": df["year"], "month": start_month, "day": 1}))
    df["week"] = (df["date"].dt.normalize() - starts).dt.days // FULL_WEEK_DAYS + 1
    keys = ["block", "year", "week"]
    df = df.sort_values(keys + ["date"], kind="stable").reset_index(drop=True)

    v = df["rain_mm"].astype("float64")
    df["valid"] = v.notna()
    df["rainy_days"] = v > rainy_mm
    df["extreme_days"] = v > extreme_mm
    df["dry_days"] = v < dry_mm
    df["total_mm"] = v.fillna(0.0)
    # a dry run restarts at every non-dry (or missing) day within its week
    broken = (~df["dry_days"]).astype("int64").groupby([df[k] for k in keys]).cumsum()
    df["run"] = df["dry_days"].astype("int64").groupby([df[k] for k in keys] + [broken]).cumsum()

    g = df.groupby(keys, sort=True)
    out = g.agg(n_days=("date", "size"), valid=("valid", "sum"),
                rainy_days=("rainy_days", "sum"), extreme_days=("extreme_days", "sum"),
                dry_days=("dry_days", "sum"), longest_dry_run=("run", "max"),
                total_mm=("total_mm", "sum")).reset_index()
    values = ["rainy_days", "extreme_days", "dry_days", "longest_dry_run", "total_mm"]
    short = out["valid"] < min_valid_days
    if short.any():
        out[values] = out[values].astype("float64")
        out.loc[short, values] = np.nan
    return out.drop(columns="valid")


def climatology(wby: pd.DataFrame) -> pd.DataFrame:
    """5-year averages per (block, week). Plain descriptive statistics only --
    no scoring or 'suitability' judgement; the raw weekly data speaks for itself.
    """
    g = wby.groupby(["block", "week"], sort=True)
    out = g.agg(n_days=("n_days", "max"), n_years=("year", "size"),
                mean_rainy_days=("rainy_days", "mean"),
                mean_extreme_days=("extreme_days", "mean"),
                mean_dry_days=("dry_days", "mean"),
                mean_longest_dry_run=("longest_dry_run", "mean"),
                mean_total_mm=("total_mm", "mean"))
    out["std_total_mm"] = g["total_mm"].std(ddof=0)
    out.insert(1, "is_full_week", out["n_days"] >= FULL_WEEK_DAYS)
    return out.reset_index()


def week_label(week: int, start_month: int = SEASON_START_MONTH,
               end_month: int = SEASON_END_MONTH, year: int = 2001) -> str:
    """Human date range for a week index, e.g. 'Sep 1-7' or 'May 1-7'."""
    start = date(year, start_month, 1) + timedelta(days=(week - 1) * FULL_WEEK_DAYS)
    end = min(start + timedelta(days=FULL_WEEK_DAYS - 1), date(year, end_month, _LAST_DAY[end_month]))
    if start.month == end.month:
        return f"{start:%b} {start.day}-{end.day}"
    return f"{start:%b %d}-{end:%b %d}"
