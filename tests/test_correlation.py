"""상관관계 분석 테스트: IC 계산이 검증 구간 정보를 쓰지 않고, 결측 종목을 올바르게 빼는지 확인한다."""
import numpy as np
import pandas as pd

from src import config
from experiments.correlation import ic_forward, train_ic_dates


def test_train_ic_dates_keep_label_inside_train():
    # 정답 종료일(21거래일 뒤)이 학습 종료일을 넘는 신호 날짜는 빠져야 한다
    idx = pd.bdate_range("2021-10-01", "2022-03-31")
    dates = train_ic_dates(idx, horizon=21)
    end = pd.Timestamp(config.TRAIN[1])
    pos = {d: i for i, d in enumerate(idx)}
    assert all(idx[pos[d] + 21] <= end for d in dates)
    assert dates.max() < end - pd.Timedelta(25, "D")       # 마지막 약 한 달은 제외


def test_ic_ranks_only_pairs_with_both_values():
    # 미래 수익률이 없는 종목은 알파 순위에서도 빠져야 한다
    idx = pd.bdate_range("2020-01-01", periods=1)
    cols = list("abcd")
    mask = pd.DataFrame(True, idx, cols)
    alpha = pd.DataFrame([[1.0, 2.0, 3.0, 100.0]], idx, cols)
    fwd = pd.DataFrame([[0.01, 0.02, 0.03, np.nan]], idx, cols)
    ic = ic_forward(alpha, fwd, mask)
    assert np.isclose(ic.iloc[0], 1.0)                      # a<b<c 순서가 그대로 맞음


def test_ic_respects_mask():
    idx = pd.bdate_range("2020-01-01", periods=1)
    cols = list("abc")
    mask = pd.DataFrame([[True, True, False]], idx, cols)
    alpha = pd.DataFrame([[1.0, 2.0, 3.0]], idx, cols)
    fwd = pd.DataFrame([[0.02, 0.01, 0.03]], idx, cols)
    assert np.isclose(ic_forward(alpha, fwd, mask).iloc[0], -1.0)
