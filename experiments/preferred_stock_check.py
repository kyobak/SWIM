"""A201~A221 우선주 제외 사후 점검. 실행: python -m experiments.preferred_stock_check

2015~2023년 연구 구간만 사용한다. 원 실험과 우선주 제외 결과를 ID별로
나란히 저장한다. 상관계수는 각 조건의 A207 대비 일별 순수익률 기준이며,
워크포워드는 보고서에 실은 3개만 계산한다. 빈칸은 비교 대상이 아닌 항목이다.
회전율과 연환산 수익률은 비율로 표시한다(0.01 = 1%).
"""
from pathlib import Path

import pandas as pd

from experiments.low_vol_pbr_comparison import remove_pbr_exposure
from src import config, metrics
from src.backtest import _research_data, backtest
from src.operators import rank, ts_delay, ts_mean, ts_std
from src.validation import walk_forward

HERE = Path(__file__).parent
OUTPUT = HERE / "results" / "yongtae" / "preferred_stock_check.csv"
# 보고서 사후 점검에 사용한 고정 목록. 종목코드 끝자리로 새로 판별하지 않는다.
PREFERRED = [
    "000155", "000815", "005385", "005387", "005935", "006405",
    "00680K", "009155", "051905", "051915", "066575", "090435",
]


def signals(close, ret, pbr):
    """원 실험의 수식, 편도 비용, 리밸런싱 주기, 밴드를 순서대로 반환한다."""
    for name, days in (("A201", 5), ("A202", 10)):
        yield name, rank(-(close / ts_delay(close, days) - 1)), 0.0025, 1, None

    low = {n: rank(-ts_std(ret, n)) for n in (20, 60, 120, 252)}
    yield "A203", low[20], 0.0025, 1, None

    value = rank(-pbr.where(pbr > 0))
    smooth = ts_mean(value, 20)
    for first, days, band in [(204, 1, None), (206, 21, 0.2), (208, 21, None)]:
        yield f"A{first}", value, 0.002, days, band
        yield f"A{first + 1}", smooth, 0.002, days, band

    for i, days in enumerate((20, 60, 120, 252), 210):
        yield f"A{i}", low[days], 0.002, 21, 0.2

    for i, (days, strength) in enumerate(
        [(20, 1.0), (60, 1.0), (120, 1.0), (60, 0.5), (60, 0.75), (60, 0.85)], 214
    ):
        yield f"A{i}", remove_pbr_exposure(low[days], smooth, strength), 0.002, 21, 0.2

    smooth_first = remove_pbr_exposure(ts_mean(low[60], 20), smooth, 0.85)
    neutralize_first = ts_mean(remove_pbr_exposure(low[60], smooth, 0.85), 20)
    yield "A220", smooth_first, 0.002, 21, 0.2
    yield "A221", neutralize_first, 0.002, 21, 0.2


def evaluate(close, ret, mask, pbr):
    rows = []
    for name, alpha, cost, days, band in signals(close, ret, pbr):
        settings = dict(cost=cost, rebalance=days, band=band)
        net, _, turnover = backtest(alpha, ret, mask, **settings)
        if name == "A207":
            reference = net

        row = {"id": name, **settings, "turnover": turnover.mean()}
        for label, dates in (("train", config.TRAIN), ("valid", config.VALID)):
            period = slice(*dates)
            row[f"{label}_sharpe"] = metrics.sharpe(net.loc[period])
            if name >= "A210":
                row[f"{label}_corr_a207"] = net.loc[period].corr(reference.loc[period])

        if name in {"A207", "A211", "A220"}:
            table, summary, _ = walk_forward(alpha, ret=ret, mask=mask, **settings)
            row.update(
                wf_sharpe=summary["oos_sharpe"],
                wf_annual_return=summary["oos_annual_return"],
                wf_positive_windows=int((table["test_sharpe"] > 0).sum()),
                wf_windows=len(table),
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("id", verify_integrity=True).astype(
        {"wf_positive_windows": "Int64", "wf_windows": "Int64"}
    )


def run():
    close, ret, mask = _research_data()
    pbr = config.load("pbr")
    inputs = (close, ret, mask, pbr)
    if any(frame.index.max() >= pd.Timestamp("2024-01-01") for frame in inputs):
        raise ValueError("연구 구간을 벗어난 데이터가 있습니다.")

    original = evaluate(*inputs)
    # 원 실험을 재현하지 못하면 비교 파일을 덮어쓰지 않는다.
    log = pd.read_csv(HERE / "log.csv").set_index("id")
    ids = [f"A{i}" for i in range(201, 222)]
    checks = ["train_sharpe", "valid_sharpe", "turnover"]
    pd.testing.assert_frame_equal(
        original[checks].round(3), log.loc[ids, checks], check_exact=True
    )

    # 투자 대상뿐 아니라 순위·회귀 계산 전의 입력에서도 제거한다. 차순위 편입은 없다.
    excluded = evaluate(*(frame.drop(columns=PREFERRED) for frame in inputs))
    keys = ["cost", "rebalance", "band"]
    result = original[keys].copy()
    for column in ("train_sharpe", "valid_sharpe", "turnover", "train_corr_a207",
                   "valid_corr_a207", "wf_sharpe", "wf_annual_return",
                   "wf_positive_windows", "wf_windows"):
        result[f"{column}_original"] = original[column]
        result[f"{column}_excluded"] = excluded[column]
    return result


if __name__ == "__main__":
    comparison = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT, float_format="%.6f")
    print(f"원 실험 로그 대조 완료: {len(comparison)}개 → {OUTPUT}")
