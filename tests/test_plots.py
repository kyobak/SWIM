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


def test_split_vs_wf_draws_two_lines():
    table = pd.DataFrame({"n": [1, 2, 3], "split_best": [-0.1, 0.2, 0.4], "wf_best": [-0.1, -0.2, -0.1],
                          "wf_p10": [-0.5, -0.4, -0.3], "wf_p90": [0.3, 0.1, 0.1]})
    fig, ax = plots.plot_split_vs_wf(table)
    assert len(ax.get_lines()) >= 2              # 단순 분할 · walk-forward (+ 0 기준선)
    plt.close(fig)


def test_window_compare_bars_per_method_and_window():
    idx = pd.to_datetime(["2018-02-01", "2018-08-01", "2019-02-01"])
    table = pd.DataFrame({"test_start": idx, "test_sharpe": [0.5, -0.3, 1.0]})
    other = table.assign(test_sharpe=[0.2, 0.1, -0.4])
    results = {"동일가중": (table, {"oos_sharpe": 0.1}), "LightGBM": (other, {"oos_sharpe": 0.2})}
    fig, ax = plots.plot_window_compare(results)
    assert len(ax.patches) == 6                  # 방법 2개 × 창 3개
    plt.close(fig)


def test_cost_sensitivity_one_line_per_strategy():
    table = pd.DataFrame({"A": [0.5, 0.2, -0.1], "B": [0.3, 0.1, 0.0]}, index=[0.0, 0.001, 0.002])
    fig, ax = plots.plot_cost_sensitivity(table)
    assert len([l for l in ax.get_lines() if len(l.get_xdata()) == 3]) == 2
    plt.close(fig)


def test_sharpe_bars_adds_walk_forward_bar():
    log = fake_log().drop_duplicates(subset="id", keep="last").assign(wf_sharpe=[0.1, -0.1, 0.0])
    fig, ax = plots.plot_sharpe_bars(log)
    assert len(ax.patches) == 9                  # 실험 3개 × (학습, 검증, walk-forward)
    plt.close(fig)


def test_band_sensitivity_two_panels():
    idx = [0, 0.1, 0.2, 0.3]
    sharpe = pd.DataFrame({"A": [0.1, 0.2, 0.3, 0.2], "B": [-0.1, 0.0, 0.1, 0.0]}, index=idx)
    fig, axes = plots.plot_band_sensitivity(sharpe, sharpe.abs() / 10)
    assert len(axes) == 2
    plt.close(fig)


def test_selection_bias_two_panels_share_y():
    t = pd.DataFrame({"n": [1, 2, 3], "picked": [0.0, 0.5, 0.8], "after": [0.0, -0.1, 0.0]})
    fig, axes = plots.plot_selection_bias(t, t)
    assert len(axes) == 2 and axes[0].get_ylim() == axes[1].get_ylim()
    plt.close(fig)


def test_prediction_check_two_methods_share_y():
    table = pd.DataFrame({"method": ["단순 분할"] * 2 + ["walk-forward"] * 2, "n": [3, 5, 3, 5],
                          "reported": [0.8, 1.0, -0.1, 0.0], "realized": [-0.2, -0.3, 0.0, -0.1]})
    fig, axes = plots.plot_prediction_check(table)
    assert len(axes) == 2 and axes[0].get_ylim() == axes[1].get_ylim()
    assert len(axes[0].patches) == 4             # 후보 수 2개 × (보고, 실제)
    plt.close(fig)


def test_test_summary_reads_result_dict():
    s = {"sharpe": -0.3, "annual_return": -0.02, "mdd": -0.1, "days": 10}
    result = {"strategy": s, "baselines": {"KOSPI 보유": dict(s, annual_return=0.4), "동일가중(롱온리)": s},
              "short_ban_part": s, "after_ban_part": s}
    fig, axes = plots.plot_test_summary(result)
    assert len(axes[0].patches) == 3 and len(axes[1].patches) == 2
    plt.close(fig)


def test_importance_one_bar_group_per_model():
    share = pd.DataFrame({"m1": [0.6, 0.4], "m2": [0.5, 0.5]}, index=["A", "B"])
    fig, ax = plots.plot_importance(share)
    assert len(ax.patches) == 4
    plt.close(fig)


def test_forecast_gap_adds_average_group():
    table = pd.DataFrame({
        "method": ["단순 분할"] * 2 + ["워크포워드"] * 2,
        "year": [2021, 2022, 2021, 2022],
        "reported": [1.0, 0.5, 0.0, 0.1],
        "realized": [-0.2, -0.1, -0.2, -0.1],
    })
    fig, axes = plots.plot_forecast_gap(table)
    assert len(axes) == 2
    labels = [t.get_text() for t in axes[0].get_xticklabels()]
    assert labels == ["2021년", "2022년", "평균"]
    assert axes[0].get_ylim() == axes[1].get_ylim()
