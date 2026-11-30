"""워크포워드 검증: 좋은 결과가 '특정 기간에만 우연히' 나온 것인지 확인한다.

방법 (계획서 · 11/22 회의)
- 연구 구간(2015~2023)을 '3년 학습 → 6개월 시험' 창(window)으로 나누고,
  창을 6개월씩 뒤로 밀면서 반복한다.
- 시험 6개월들은 서로 겹치지 않는다 → 이어 붙이면 '미리 보지 않은 기간'만의 성적이 된다.
- 테스트 구간(2024~)은 절대 쓰지 않는다 (config.load()가 자르고, 여기서도 한 번 더 확인).

두 가지를 제공한다.
1. walk_forward(alpha)          : 알파 하나가 창마다 꾸준히 통하는지
2. walk_forward_select(후보들)   : '학습 3년 성적이 가장 좋은 후보'를 골라 다음 6개월에 쓰면
                                   실제로도 좋은지 (= 고르는 과정까지 포함한 정직한 성적)

실행 예) python -m src.validation
"""
import pandas as pd

from src import config, metrics
from src.backtest import _research_data, backtest

TRAIN_YEARS = 3
TEST_MONTHS = 6
START = "2015-02-01"          # 2015년 1월은 투자 대상 목록이 없어 제외 (11/22 회의 결정)


def make_windows(start=START, end=config.RESEARCH_END,
                 train_years=TRAIN_YEARS, test_months=TEST_MONTHS) -> list[dict]:
    """(학습 시작, 시험 시작, 시험 끝) 창 목록을 만든다. 시험 끝은 end를 넘지 않는다."""
    end = pd.Timestamp(end)
    if end > pd.Timestamp(config.RESEARCH_END):
        raise ValueError("테스트 구간(2024~)은 워크포워드에 쓸 수 없습니다.")

    windows = []
    train_start = pd.Timestamp(start)
    while True:
        test_start = train_start + pd.DateOffset(years=train_years)
        test_end = test_start + pd.DateOffset(months=test_months) - pd.Timedelta(1, "D")
        if test_end > end:
            break
        windows.append({"train_start": train_start, "test_start": test_start, "test_end": test_end})
        train_start += pd.DateOffset(months=test_months)
    return windows


def _window_scores(net: pd.Series, to: pd.Series, win: dict) -> dict:
    train = net.loc[win["train_start"]:win["test_start"] - pd.Timedelta(1, "D")]
    test = net.loc[win["test_start"]:win["test_end"]]
    return {
        "train_sharpe": metrics.sharpe(train),
        "test_sharpe": metrics.sharpe(test),
        "test_return": float((1 + test).prod() - 1),
        "test_turnover": float(to.loc[win["test_start"]:win["test_end"]].mean()),
    }


def _summary(table: pd.DataFrame, oos: pd.Series) -> dict:
    return {
        "windows": len(table),
        "positive_share": float((table["test_sharpe"] > 0).mean()),     # 시험 창 중 플러스 비율
        "median_test_sharpe": float(table["test_sharpe"].median()),
        "oos_sharpe": metrics.sharpe(oos),                              # 시험 기간만 이어 붙인 Sharpe
        "oos_annual_return": metrics.annual_return(oos),
    }


def walk_forward(alpha, rebalance=21, band=0.2, cost=config.COST, ret=None, mask=None,
                 windows=None):
    """알파 하나를 창마다 평가한다.

    수식형 알파는 학습으로 바뀌는 값이 없으므로, 전체를 한 번 백테스트한 뒤 창별로 잘라 본다.
    반환: (창별 표, 요약 dict, 시험 기간만 이어 붙인 하루 수익률)
    """
    if ret is None or mask is None:
        _, ret, mask = _research_data()
    windows = windows or make_windows()
    net, _, to = backtest(alpha, ret, mask, cost, rebalance, band)

    rows = [{**win, **_window_scores(net, to, win)} for win in windows]
    table = pd.DataFrame(rows)
    oos = pd.concat([net.loc[w["test_start"]:w["test_end"]] for w in windows])
    return table, _summary(table, oos), oos


def walk_forward_select(candidates: dict, rebalance=21, band=0.2, cost=config.COST,
                        ret=None, mask=None, windows=None):
    """창마다 '학습 3년 Sharpe가 가장 높은 후보'를 골라 다음 6개월에 쓴다.

    candidates: {"이름": 알파 표, ...}
    반환: (창별 표 — 고른 후보와 그 시험 성적, 요약 dict, 이어 붙인 하루 수익률)
    """
    if ret is None or mask is None:
        _, ret, mask = _research_data()
    windows = windows or make_windows()
    runs = {name: backtest(a, ret, mask, cost, rebalance, band) for name, a in candidates.items()}

    rows, pieces = [], []
    for win in windows:
        scores = {name: _window_scores(net, to, win) for name, (net, _, to) in runs.items()}
        best = max(scores, key=lambda n: -float("inf") if pd.isna(scores[n]["train_sharpe"])
                   else scores[n]["train_sharpe"])
        rows.append({**win, "chosen": best, **scores[best]})
        pieces.append(runs[best][0].loc[win["test_start"]:win["test_end"]])

    table = pd.DataFrame(rows)
    oos = pd.concat(pieces)
    return table, _summary(table, oos), oos


def print_report(name, table, summary):
    print(f"\n[{name}] 창 {summary['windows']}개 | 시험 플러스 비율 {summary['positive_share']:.0%}"
          f" | 시험 Sharpe 중앙값 {summary['median_test_sharpe']:.2f}"
          f" | 이어 붙인 Sharpe {summary['oos_sharpe']:.2f} (연 {summary['oos_annual_return']:+.1%})")
    cols = ["test_start", "test_end", "train_sharpe", "test_sharpe", "test_turnover"]
    if "chosen" in table:
        cols.insert(2, "chosen")
    view = table[cols].copy()
    view["test_start"] = view["test_start"].dt.strftime("%Y-%m")
    view["test_end"] = view["test_end"].dt.strftime("%Y-%m")
    print(view.round(3).to_string(index=False))


if __name__ == "__main__":
    close, ret, _ = _research_data()
    pbr = config.load("pbr")
    candidates = {
        "저PBR": -pbr,
        "저변동성60": -ret.rolling(60).std(),
        "모멘텀12-1": close.shift(21) / close.shift(252) - 1,
    }
    for name, alpha in candidates.items():
        table, summary, _ = walk_forward(alpha)
        print_report(name, table, summary)

    table, summary, _ = walk_forward_select(candidates)
    print_report("학습 성적으로 매번 고르기", table, summary)
