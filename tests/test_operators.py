import pandas as pd
from pandas.testing import assert_frame_equal
from src.operators import ts_decay_linear

from src.operators import rank, ts_delay, ts_delta, ts_mean, ts_std, ts_corr, group_neutralize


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


def test_ts_std_calculates_sample_std_per_stock():
    x = pd.DataFrame({"A": [1.0, 3.0, 5.0], "B": [7.0, 7.0, 7.0]})
    expected = pd.DataFrame(
        {"A": [NAN, NAN, 2.0], "B": [NAN, NAN, 0.0]}
    )
    assert_frame_equal(ts_std(x, 3), expected)


def test_ts_corr_compares_matching_stocks():
    x = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0]})
    y = pd.DataFrame({"B": [6.0, 4.0, 2.0], "A": [2.0, 4.0, 6.0]})
    expected = pd.DataFrame(
        {"A": [NAN, NAN, 1.0], "B": [NAN, NAN, -1.0]}
    )
    result = ts_corr(x, y, 3)
    assert_frame_equal(result, expected, check_like=True)


def test_group_neutralize_subtracts_each_dates_group_mean():
    x = pd.DataFrame(
        {"A": [10.0, 20.0], "B": [14.0, 16.0], "C": [30.0, 40.0]}
    )
    groups = pd.Series({"C": "금융", "B": "IT", "A": "IT"})
    expected = pd.DataFrame(
        {"A": [-2.0, 2.0], "B": [2.0, -2.0], "C": [0.0, 0.0]}
    )
    assert_frame_equal(group_neutralize(x, groups), expected)


def test_group_neutralize_accepts_dataframe_groups():
    dates = pd.to_datetime(["2023-01-05", "2023-01-06"])

    x = pd.DataFrame(
        {"A": [10.0, 20.0], "B": [14.0, 16.0], "C": [30.0, 40.0]},
        index=dates,
    )

    # 실제 sector 데이터처럼 날짜 × 종목 형태로 업종 정보를 전달한다.
    groups = pd.DataFrame(
        {"C": ["금융", "금융"], "B": ["IT", "IT"], "A": ["IT", "IT"]},
        index=dates,
    )

    expected = pd.DataFrame(
        {"A": [-2.0, 2.0], "B": [2.0, -2.0], "C": [0.0, 0.0]},
        index=dates,
    )

    assert_frame_equal(group_neutralize(x, groups), expected)


def test_ts_decay_linear_weights_recent_values_more():
    dates = pd.date_range("2023-01-02", periods=4)

    x = pd.DataFrame(
        {
            "A": [10.0, 20.0, 30.0, 40.0],
            "B": [40.0, 30.0, 20.0, 10.0],
        },
        index=dates,
    )

    expected = pd.DataFrame(
        {
            "A": [NAN, NAN, 140 / 6, 200 / 6],
            "B": [NAN, NAN, 160 / 6, 100 / 6],
        },
        index=dates,
    )

    assert_frame_equal(ts_decay_linear(x, 3), expected)


def test_ts_decay_linear_requires_a_complete_window():
    x = pd.DataFrame({"A": [10.0, NAN, 30.0, 40.0, 50.0]})

    expected = pd.DataFrame(
        {"A": [NAN, NAN, NAN, NAN, 260 / 6]}
    )

    assert_frame_equal(ts_decay_linear(x, 3), expected)


def test_ts_decay_linear_window_one_preserves_values():
    x = pd.DataFrame({"A": [10.0, NAN, 30.0]})

    assert_frame_equal(ts_decay_linear(x, 1), x)