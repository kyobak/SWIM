"""엔진 테스트: 엔진이 '정직한지'(미래를 보지 않는지) 증명한다."""
import numpy as np
import pandas as pd

from src.backtest import backtest, build_mask


def make(n_days=50, n_stocks=10, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    cols = [f"{i:06d}" for i in range(n_stocks)]
    ret = pd.DataFrame(rng.normal(0, 0.02, (n_days, n_stocks)), idx, cols)
    mask = pd.DataFrame(True, idx, cols)
    return ret, mask


def test_constant_alpha_earns_zero():
    # 모든 종목에 같은 점수 → 시장중립화하면 비중 0 → 수익 0
    ret, mask = make()
    net, w, _ = backtest(ret * 0 + 1, ret, mask, cost=0)
    assert np.allclose(net, 0)
    assert np.allclose(w, 0)


def test_no_lookahead():
    # 내일 수익률을 미리 아는 알파(cheat)는 엄청난 수익이,
    # 오늘 수익률만 아는 알파(honest)는 거의 0이 나와야 정직한 엔진이다.
    ret, mask = make(n_days=500)
    cheat, _, _ = backtest(ret.shift(-1), ret, mask, cost=0)
    honest, _, _ = backtest(ret, ret, mask, cost=0)
    assert cheat.mean() > 10 * abs(honest.mean())


def test_weights_market_neutral_and_gross_one():
    ret, mask = make()
    _, w, _ = backtest(ret.rank(axis=1), ret, mask)
    assert np.allclose(w.sum(axis=1), 0)            # 산 금액 = 판 금액
    assert np.allclose(w.abs().sum(axis=1), 1)      # 총 투자 금액 1


def test_cost_reduces_return():
    ret, mask = make()
    alpha = ret.rank(axis=1)
    a, _, _ = backtest(alpha, ret, mask, cost=0)
    b, _, _ = backtest(alpha, ret, mask, cost=0.01)
    assert b.sum() < a.sum()


def test_masked_stock_gets_no_weight():
    ret, mask = make()
    mask["000000"] = False
    _, w, _ = backtest(ret.rank(axis=1), ret, mask)
    assert (w["000000"] == 0).all()


def test_universe_applies_from_next_trading_day():
    # 1/31(월말) 목록은 2/1부터 적용, 1/31 당일은 아직 이전 목록이어야 한다
    idx = pd.bdate_range("2020-01-27", "2020-02-07")
    close = pd.DataFrame(1.0, idx, ["000001", "000002"])
    universe = {"20200131": ["000001"]}
    mask = build_mask(close, universe, exclude=[])
    assert not mask.loc["2020-01-31", "000001"]
    assert mask.loc["2020-02-03", "000001"]
    assert not mask.loc["2020-02-03", "000002"]


def test_suspended_day_excluded():
    idx = pd.bdate_range("2020-01-27", "2020-02-07")
    close = pd.DataFrame(1.0, idx, ["000001"])
    close.loc["2020-02-04", "000001"] = np.nan      # 거래정지
    mask = build_mask(close, {"20200131": ["000001"]}, exclude=[])
    assert not mask.loc["2020-02-04", "000001"]


def test_exclude_starts_previous_trading_day():
    # 2/5 수익률을 받지 않으려면 2/4 비중부터 0이어야 한다
    idx = pd.bdate_range("2020-01-27", "2020-02-07")
    close = pd.DataFrame(1.0, idx, ["000001"])
    mask = build_mask(close, {"20200131": ["000001"]},
                      exclude=[("000001", "2020-02-05", "2020-02-05", "test")])
    assert not mask.loc["2020-02-04", "000001"]
    assert not mask.loc["2020-02-05", "000001"]
    assert mask.loc["2020-02-06", "000001"]


def test_first_day_entry_cost_charged():
    # 첫날부터 포지션을 잡으면 그날 진입 비용이 빠져야 한다 (리뷰 반영)
    ret, mask = make()
    ret.iloc[0] = 0.0
    net, w, _ = backtest(ret.rank(axis=1), ret, mask, cost=0.01)
    assert np.isclose(net.iloc[0], -0.01 * w.iloc[0].abs().sum())


def test_rebalance_1_is_same_as_daily():
    ret, mask = make()
    alpha = ret.rank(axis=1)
    a, wa, _ = backtest(alpha, ret, mask)
    b, wb, _ = backtest(alpha, ret, mask, rebalance=1)
    assert np.allclose(a, b) and np.allclose(wa, wb)


def test_weights_change_only_on_rebalance_days():
    ret, mask = make(n_days=30)
    _, w, to = backtest(ret.rank(axis=1), ret, mask, rebalance=5)
    changed_days = np.flatnonzero(to.values > 1e-12)
    assert set(changed_days) <= set(range(0, 30, 5))


def test_rebalance_exits_masked_stock_immediately():
    ret, mask = make(n_days=30)
    mask.iloc[2:, 0] = False                         # 3번째 날부터 첫 종목이 투자 대상에서 빠짐
    _, w, _ = backtest(ret.rank(axis=1), ret, mask, rebalance=10)
    assert (w.iloc[2:, 0] == 0).all()


def test_rebalance_lowers_turnover():
    ret, mask = make(n_days=200)
    alpha = ret.rank(axis=1)
    _, _, daily = backtest(alpha, ret, mask, rebalance=1)
    _, _, weekly = backtest(alpha, ret, mask, rebalance=5)
    assert weekly.mean() < daily.mean()


# ── 밴드(band) 옵션: 11/22 회의 결정 (월 1회 + 밴드 0.2) ──────────────

def test_band_none_is_same_as_before():
    # band를 쓰지 않으면 기존 결과와 완전히 같아야 한다
    ret, mask = make(n_days=100)
    alpha = ret.rank(axis=1)
    a, wa, _ = backtest(alpha, ret, mask, rebalance=21)
    b, wb, _ = backtest(alpha, ret, mask, rebalance=21, band=None)
    assert np.allclose(a, b) and np.allclose(wa, wb)


def test_band_keeps_market_neutral_and_gross_one():
    # 밴드 때문에 일부 종목만 거래해도 산 금액 = 판 금액, 총 투자 금액 1이 유지돼야 한다
    ret, mask = make(n_days=200, n_stocks=50)
    _, w, _ = backtest(ret.rolling(5).mean().rank(axis=1), ret, mask, rebalance=21, band=0.2)
    live = w.abs().sum(axis=1) > 0
    assert np.allclose(w[live].sum(axis=1), 0)
    assert np.allclose(w[live].abs().sum(axis=1), 1)


def test_band_lowers_turnover():
    ret, mask = make(n_days=300, n_stocks=50)
    alpha = ret.rolling(5).mean().rank(axis=1)
    _, _, plain = backtest(alpha, ret, mask, rebalance=21)
    _, _, banded = backtest(alpha, ret, mask, rebalance=21, band=0.2)
    assert banded.mean() < plain.mean()


def test_band_trades_only_big_rank_moves():
    # 종목 10개, band=0.2 → 순위가 2등 이상 바뀐 종목만 거래
    idx = pd.bdate_range("2020-01-01", periods=2)
    cols = [f"{i:06d}" for i in range(10)]
    ret = pd.DataFrame(0.0, idx, cols)
    mask = pd.DataFrame(True, idx, cols)
    alpha = pd.DataFrame([list(range(10)), list(range(10))], idx, cols, dtype=float)
    alpha.iloc[1, 0], alpha.iloc[1, 1] = 1, 0          # 0번·1번 종목 순위가 1등씩만 바뀜 → 거래 안 함
    _, w, _ = backtest(alpha, ret, mask, rebalance=1, band=0.2)
    assert np.allclose(w.iloc[1], w.iloc[0])


def test_band_exits_masked_stock_immediately():
    ret, mask = make(n_days=60)
    mask.iloc[30:, 0] = False
    _, w, _ = backtest(ret.rank(axis=1), ret, mask, rebalance=21, band=0.2)
    assert (w.iloc[30:, 0] == 0).all()
