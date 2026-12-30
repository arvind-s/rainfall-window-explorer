import numpy as np
import pandas as pd

from rainfall import metrics


def test_week_with_too_few_days_is_blank_not_dry():
    daily = pd.DataFrame({"block": "a", "date": pd.date_range("2024-05-01", periods=14),
                          "rain_mm": [2.0] * 7 + [np.nan] * 4 + [2.0] * 3})
    w = metrics.weekly_by_year(daily, start_month=5, min_valid_days=5)
    assert w["total_mm"].iloc[0] == 14.0
    assert np.isnan(w["total_mm"].iloc[1]) and np.isnan(w["rainy_days"].iloc[1])
