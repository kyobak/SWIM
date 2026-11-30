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