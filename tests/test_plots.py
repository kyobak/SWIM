"""그래프 함수가 오류 없이 그림을 만드는지 확인한다 (가짜 데이터 사용, 실제 데이터 불필요)."""
import matplotlib
matplotlib.use("Agg")                     # 창을 띄우지 않고 그림만 만든다

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import plots


def fake_returns(n=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", "2023-12-29")
    return {f"A30{i}": pd.Series(rng.normal(0.0003, 0.01, len(idx)), idx) for i in range(1, n + 1)}


def fake_log():
    return pd.DataFrame({
        "id": ["A301", "A301", "A302", "A305"],
        "settings": ["longshort, cost=0.0025, rebalance=1", "longshort, cost=0.0025, rebalance=1",
                     "longshort, cost=0.0025, rebalance=21", "longshort, cost=0.002, rebalance=21, band=0.2"],
        "train_sharpe": [1.0, 1.2, 0.5, 0.3],
        "valid_sharpe": [0.3, 0.4, 0.1, -0.2],
    })


def test_cumulative_draws_every_series():
    alphas = fake_returns()
    fig, ax = plots.plot_cumulative(alphas, baselines={"KOSPI": alphas["A301"] * 0.5})
    assert len(ax.get_lines()) >= 4              # 알파 3개 + 베이스라인 1개
    plt.close(fig)


def test_cumulative_rejects_too_many_alphas():
    with pytest.raises(ValueError):
        plots.plot_cumulative(fake_returns(len(plots.SERIES) + 1))


def test_load_log_keeps_last_duplicate(tmp_path):
    path = tmp_path / "log.csv"
    fake_log().to_csv(path, index=False)
    log = plots.load_log(path)
    assert list(log["id"]) == ["A301", "A302", "A305"]
    assert log.loc[log["id"] == "A301", "train_sharpe"].item() == 1.2     # 마지막 줄이 남는다


def test_sharpe_bars_count_and_cost_filter():
    log = fake_log().drop_duplicates(subset="id", keep="last")
    fig, ax = plots.plot_sharpe_bars(log)
    assert len(ax.patches) == 6                  # 실험 3개 × (학습, 검증)
    plt.close(fig)

    fig, ax = plots.plot_sharpe_bars(log, cost=0.002)
    assert len(ax.patches) == 2                  # 비용 0.20% 실험(A305)만
    plt.close(fig)


def test_sharpe_bars_empty_raises():
    with pytest.raises(ValueError):
        plots.plot_sharpe_bars(fake_log(), ids=["없는ID"])


def test_corr_heatmap_returns_symmetric_table():
    fig, ax, corr = plots.plot_corr_heatmap(fake_returns(4))
    assert corr.shape == (4, 4)
    assert np.allclose(corr.values, corr.values.T)
    plt.close(fig)
