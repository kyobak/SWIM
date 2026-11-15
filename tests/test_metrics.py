"""지표 함수 테스트: 손으로 답을 계산할 수 있는 작은 예제로 확인한다."""
import numpy as np
import pandas as pd

from src import metrics


def test_sharpe_by_hand():
    # 평균 0.02, 표본 표준편차 0.01414... → 0.02 / 0.014142 × √252
    daily = pd.Series([0.01, 0.03])
    expected = 0.02 / np.std([0.01, 0.03], ddof=1) * np.sqrt(252)
    assert np.isclose(metrics.sharpe(daily), expected)


def test_sharpe_no_variation_is_nan():
    assert np.isnan(metrics.sharpe(pd.Series([0.01] * 10)))


def test_annual_return_one_year():
    # 252일 동안 매일 0.1% → 1.001^252 - 1
    daily = pd.Series([0.001] * 252)
    assert np.isclose(metrics.annual_return(daily), 1.001 ** 252 - 1)


def test_mdd_by_hand():
    # 자산 1 → 1.1 → 0.55 → 0.66 : 최고 1.1에서 0.55까지 -50%
    daily = pd.Series([0.1, -0.5, 0.2])
    assert np.isclose(metrics.mdd(daily), -0.5)


def test_rank_ic_perfect_foresight_is_one():
    # 알파가 '내일 수익률' 그 자체면 IC는 1이어야 한다
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=30)
    ret = pd.DataFrame(rng.normal(0, 0.02, (30, 8)), idx, [f"{i:06d}" for i in range(8)])
    mask = pd.DataFrame(True, idx, ret.columns)
    ic = metrics.rank_ic(ret.shift(-1), ret, mask)
    assert np.allclose(ic, 1.0)


def test_turnover_by_hand():
    w = pd.DataFrame({"A": [0.5, 0.5, -0.5], "B": [-0.5, -0.5, 0.5]})
    # 첫날 0 → 첫 포지션(1.0), 둘째 날 변화 없음, 셋째 날 A·B 각각 1.0 변화
    assert list(metrics.turnover(w)) == [1.0, 0.0, 2.0]
