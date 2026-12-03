import numpy as np
import pandas as pd
import pytest

from src.ml_dataset import (
    build_dataset,
    make_forward_target,
    split_period,
)


def sample_tables():
    dates = pd.to_datetime([
        "2021-12-29",
        "2021-12-30",
        "2022-01-03",
        "2022-01-04",
    ])
    returns = pd.DataFrame(
        {"A": [0.0, 0.10, 0.20, -0.10]},
        index=dates,
    )
    score = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0, 4.0]},
        index=dates,
    )
    mask = pd.DataFrame(True, index=dates, columns=["A"])
    return returns, score, mask


def build_sample(horizon=1):
    returns, score, mask = sample_tables()
    return build_dataset(
        alphas={"alpha_example": score},
        returns=returns,
        mask=mask,
        horizon=horizon,
        research_end="2023-12-31",
    )


def test_target_uses_next_day_not_today():
    returns, _, _ = sample_tables()
    target = make_forward_target(returns, 1)

    assert target.iloc[0, 0] == pytest.approx(0.10)
    assert target.iloc[1, 0] == pytest.approx(0.20)
    assert pd.isna(target.iloc[-1, 0])


def test_two_day_target_is_compounded():
    returns, _, _ = sample_tables()
    target = make_forward_target(returns, 2)

    # 10% 오른 뒤 20% 오르면 합계는 30%가 아닌 32%.
    assert target.iloc[0, 0] == pytest.approx(0.32)
    assert pd.isna(target.iloc[-2, 0])


def test_missing_future_return_is_not_filled():
    returns, _, _ = sample_tables()
    returns.iloc[1, 0] = np.nan

    target = make_forward_target(returns, 2)

    assert pd.isna(target.iloc[0, 0])


def test_mask_and_feature_values_are_preserved():
    returns, score, mask = sample_tables()
    mask.iloc[0, 0] = False
    score.iloc[1, 0] = np.nan

    frame = build_dataset(
        alphas={"alpha_example": score},
        returns=returns,
        mask=mask,
        horizon=1,
        research_end="2023-12-31",
    )

    assert len(frame) == 3
    assert frame.iloc[0]["date"] == pd.Timestamp("2021-12-30")
    assert pd.isna(frame.iloc[0]["alpha_example"])
    assert frame.iloc[0]["target_return"] == pytest.approx(0.20)


def test_train_excludes_labels_crossing_into_validation():
    frame = build_sample()

    train = split_period(frame, "2021-01-01", "2021-12-31")
    valid = split_period(frame, "2022-01-01", "2022-12-31")

    # 12/30의 정답은 1/3 수익률이므로 학습에서 제외.
    assert train["date"].tolist() == [pd.Timestamp("2021-12-29")]
    assert valid["date"].tolist() == [pd.Timestamp("2022-01-03")]
    assert train["label_end"].max() < valid["date"].min()


def test_misaligned_alpha_is_rejected():
    returns, score, mask = sample_tables()

    with pytest.raises(ValueError, match="날짜·종목"):
        build_dataset(
            alphas={"alpha_example": score.iloc[::-1]},
            returns=returns,
            mask=mask,
            horizon=1,
            research_end="2023-12-31",
        )


def test_data_after_research_end_is_rejected():
    returns, score, mask = sample_tables()

    with pytest.raises(ValueError, match="연구 종료일"):
        build_dataset(
            alphas={"alpha_example": score},
            returns=returns,
            mask=mask,
            horizon=1,
            research_end="2021-12-31",
        )


@pytest.mark.parametrize("horizon", [0, -1, 1.5, True])
def test_invalid_horizon_is_rejected(horizon):
    returns, _, _ = sample_tables()

    with pytest.raises(ValueError):
        make_forward_target(returns, horizon)


def test_exclude_affects_only_future_window_and_same_ticker():
    dates = pd.date_range("2020-01-01", periods=6)
    returns = pd.DataFrame(
        {"A": [0.01] * 6, "B": [0.02] * 6},
        index=dates,
    )
    original = returns.copy(deep=True)
    exclusions = [
        ("A", "2020-01-03", "2020-01-03", "테스트 제외일")
    ]

    target = make_forward_target(
        returns, 2, exclude=exclusions
    )

    # 1/1과 1/2의 향후 2일 정답에는 A의 1/3 수익률이 포함된다.
    assert pd.isna(target.loc["2020-01-01", "A"])
    assert pd.isna(target.loc["2020-01-02", "A"])

    # 1/3 신호의 정답은 1/4·1/5이므로 제외일을 포함하지 않는다.
    assert target.loc["2020-01-03", "A"] == pytest.approx(
        1.01 ** 2 - 1
    )

    # A의 제외일 때문에 B까지 제외하면 안 된다.
    assert target.loc["2020-01-01", "B"] == pytest.approx(
        1.02 ** 2 - 1
    )

    # 입력으로 받은 원본 수익률은 바뀌지 않는다.
    pd.testing.assert_frame_equal(returns, original)


def test_exclude_period_covers_all_dates_in_interval():
    dates = pd.date_range("2020-01-01", periods=6)
    returns = pd.DataFrame({"A": [0.01] * 6}, index=dates)
    exclusions = [
        ("A", "2020-01-03", "2020-01-04", "테스트 제외 기간")
    ]

    target = make_forward_target(
        returns, 1, exclude=exclusions
    )

    assert pd.isna(target.loc["2020-01-02", "A"])
    assert pd.isna(target.loc["2020-01-03", "A"])
    assert target.loc["2020-01-04", "A"] == pytest.approx(0.01)


def test_dataset_split_removes_excluded_labels():
    dates = pd.date_range("2020-01-01", periods=6)
    returns = pd.DataFrame({"A": [0.01] * 6}, index=dates)
    score = pd.DataFrame({"A": [1.0] * 6}, index=dates)
    mask = pd.DataFrame(True, index=dates, columns=["A"])

    frame = build_dataset(
        alphas={"example": score},
        returns=returns,
        mask=mask,
        horizon=2,
        research_end="2023-12-31",
        exclude=[
            ("A", "2020-01-03", "2020-01-03", "테스트 제외일")
        ],
    )
    usable = split_period(frame, "2020-01-01", "2020-01-06")

    # 1/1·1/2는 제외일 포함, 1/5·1/6은 미래 정답 부족.
    assert usable["date"].tolist() == [
        pd.Timestamp("2020-01-03"),
        pd.Timestamp("2020-01-04"),
    ]