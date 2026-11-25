"""워크포워드 검증 테스트: 창이 올바르게 나뉘고, 테스트 구간을 쓰지 않는지 확인한다."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.validation import make_windows, walk_forward, walk_forward_select


def make(start="2015-01-01", end="2023-12-31", n_stocks=20, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    cols = [f"{i:06d}" for i in range(n_stocks)]
    ret = pd.DataFrame(rng.normal(0, 0.02, (len(idx), n_stocks)), idx, cols)
    mask = pd.DataFrame(True, idx, cols)
    return ret, mask


def test_windows_are_3y_train_6m_test():
    wins = make_windows()
    first = wins[0]
    assert first["train_start"] == pd.Timestamp("2015-02-01")
    assert first["test_start"] == pd.Timestamp("2018-02-01")
    assert first["test_end"] == pd.Timestamp("2018-07-31")


def test_test_periods_do_not_overlap_and_stay_in_research():
    wins = make_windows()
    for a, b in zip(wins, wins[1:]):
        assert a["test_end"] < b["test_start"]           # 시험 기간끼리 겹치지 않음
    assert wins[-1]["test_end"] <= pd.Timestamp(config.RESEARCH_END)


def test_cannot_use_test_period():
    with pytest.raises(ValueError):
        make_windows(end="2024-06-30")


def test_walk_forward_returns_one_row_per_window():
    ret, mask = make()
    wins = make_windows()
    table, summary, oos = walk_forward(ret.rolling(20).mean(), ret=ret, mask=mask, windows=wins)
    assert len(table) == len(wins) == summary["windows"]
    assert oos.index.is_monotonic_increasing
    assert oos.index.max() <= pd.Timestamp(config.RESEARCH_END)


def test_select_picks_best_train_candidate():
    # 'good'은 학습 기간 내내 내일 수익률을 아는 알파 → 매 창에서 골라져야 한다
    ret, mask = make()
    candidates = {"good": ret.shift(-1), "noise": -ret.shift(-1)}
    table, _, _ = walk_forward_select(candidates, rebalance=1, band=None, cost=0,
                                      ret=ret, mask=mask)
    assert (table["chosen"] == "good").all()
