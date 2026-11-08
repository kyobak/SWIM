import pandas as pd
from pandas.testing import assert_frame_equal

from src.operators import rank, ts_delay, ts_delta, ts_mean


NAN = float("nan")


def _panel():
    return pd.DataFrame(
        {"A": [10.0, 12.0, 15.0], "B": [20.0, NAN, 18.0]},
        index=pd.to_datetime(["2023-01-05", "2023-01-06", "2023-01-09"]),
    )


def test_rank_compares_stocks_on_each_date():
    x = pd.DataFrame({"A": [3, 5], "B": [1, 5], "C": [2, NAN]})
    expected = pd.DataFrame(
        {"A": [1.0, 0.75], "B": [1 / 3, 0.75], "C": [2 / 3, NAN]}
    )
    assert_frame_equal(rank(x), expected)


def test_ts_delay_returns_previous_trading_row():
    x = _panel()
    expected = pd.DataFrame(
        {"A": [NAN, 10.0, 12.0], "B": [NAN, 20.0, NAN]}, index=x.index
    )
    assert_frame_equal(ts_delay(x, 1), expected)


def test_ts_delta_subtracts_previous_value():
    x = _panel()
    expected = pd.DataFrame(
        {"A": [NAN, 2.0, 3.0], "B": [NAN, NAN, NAN]}, index=x.index
    )
    assert_frame_equal(ts_delta(x, 1), expected)


def test_ts_mean_requires_a_full_window():
    x = _panel()
    expected = pd.DataFrame(
        {"A": [NAN, 11.0, 13.5], "B": [NAN, NAN, NAN]}, index=x.index
    )
    assert_frame_equal(ts_mean(x, 2), expected)