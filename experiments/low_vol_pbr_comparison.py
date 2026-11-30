"""
저변동성 실험과 저PBR(A207)의 비용 차감 일별 수익률 비교

실행: python -m experiments.low_vol_pbr_comparison
--log는 새 실험 ID만 experiments/log.csv에 기록
--returns는 2023년까지의 A207, A220 일별 수익률을 지정한 CSV에 저장
"""

import argparse
import csv
from pathlib import Path

import pandas as pd

from src import config
from src.backtest import report
from src.operators import rank, ts_mean, ts_std
from src.validation import walk_forward


COMPARISON_ID = "A220"
SETTINGS = {"cost": config.COST, "rebalance": 21, "band": 0.2}


def remove_pbr_exposure(score, pbr_score, strength):
    """매일 두 점수가 있는 종목에서 저PBR 점수의 선형 성분을 추정한다."""
    pbr = pbr_score.reindex_like(score).where(score.notna())
    score = score.where(pbr.notna())
    pbr = pbr.sub(pbr.mean(axis=1), axis=0)
    score = score.sub(score.mean(axis=1), axis=0)
    variance = pbr.pow(2).sum(axis=1).replace(0, float("nan"))
    beta = score.mul(pbr).sum(axis=1).div(variance)
    return score.sub(pbr.mul(strength * beta, axis=0))


def run():
    returns = config.load("ret")
    pbr = config.load("pbr")
    pbr_score = ts_mean(rank(-pbr.where(pbr.gt(0))), 20)
    reference = report(
        pbr_score, id="A207", formula="ts_mean(rank(-positive_pbr),20)",
        owner="김용태", log=False, verbose=False, **SETTINGS,
    )["daily_returns"]

    scores = {window: rank(-ts_std(returns, window)) for window in (20, 60, 120, 252)}
    results = []

    def evaluate(experiment_id, score, formula, changed):
        result = report(
            score, id=experiment_id, formula=formula, owner="김용태", changed=changed,
            log=False, verbose=False, **SETTINGS,
        )
        daily_returns = result["daily_returns"]
        train = slice(*config.TRAIN)
        valid = slice(*config.VALID)
        train_corr = daily_returns.loc[train].corr(reference.loc[train])
        valid_corr = daily_returns.loc[valid].corr(reference.loc[valid])
        result["adopted"] = "보류" if experiment_id == COMPARISON_ID else "비교용"
        result["note"] = f"A207과 일별 순수익률 Pearson 상관 학습 {train_corr:.6f} / 검증 {valid_corr:.6f}"
        if experiment_id == COMPARISON_ID:
            windows, summary, _ = walk_forward(score, **SETTINGS)
            positive_windows = (windows["test_sharpe"] > 0).sum()
            result["note"] += (
                ". 검증 결과로 고른 탐색 설정. 워크포워드 연결 Sharpe "
                f"{summary['oos_sharpe']:+.2f}, 연환산 수익률 {summary['oos_annual_return']:+.1%}, "
                f"양수 창 {positive_windows}/{summary['windows']}"
            )
        results.append(result)
        print(f"[{experiment_id}] 학습 Sharpe {result['train_sharpe']:+.3f} | "
              f"검증 Sharpe {result['valid_sharpe']:+.3f} | 검증 상관 {valid_corr:.6f}")

    for experiment_id, window in (("A210", 20), ("A211", 60), ("A212", 120), ("A213", 252)):
        evaluate(experiment_id, scores[window], f"rank(-ts_std(ret,{window}))",
                 f"저변동성 기본형 {window}거래일, A207과 거래 조건 통일")

    for experiment_id, window in (("A214", 20), ("A215", 60), ("A216", 120)):
        evaluate(experiment_id, remove_pbr_exposure(scores[window], pbr_score, 1.0),
                 f"neutralize(rank(-ts_std(ret,{window})),A207,1.0)",
                 "저변동성 점수에서 저PBR 점수의 선형 성분 전부 제거")

    score = scores[60]
    for experiment_id, strength in (("A217", 0.5), ("A218", 0.75), ("A219", 0.85)):
        evaluate(experiment_id, remove_pbr_exposure(score, pbr_score, strength),
                 f"neutralize(rank(-ts_std(ret,60)),A207,{strength})",
                 f"A211에서 저PBR 점수의 선형 성분을 {strength:.0%} 제거")

    evaluate(COMPARISON_ID, remove_pbr_exposure(ts_mean(score, 20), pbr_score, 0.85),
             "neutralize(ts_mean(rank(-ts_std(ret,60)),20),A207,0.85)",
             "A219에서 저PBR 성분을 제거하기 전에 저변동성 점수를 20거래일 평균")
    evaluate("A221", ts_mean(remove_pbr_exposure(score, pbr_score, 0.85), 20),
             "ts_mean(neutralize(rank(-ts_std(ret,60)),A207,0.85),20)",
             "A220의 계산 순서를 바꿔 저PBR 성분을 먼저 제거한 뒤 20거래일 평균")

    comparison = next(result["daily_returns"] for result in results if result["id"] == COMPARISON_ID)
    return results, pd.DataFrame({"A207": reference, COMPARISON_ID: comparison})


def append_new_results(results):
    path = config.ROOT / "experiments" / "log.csv"
    with path.open("r+", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        existing = {row["id"] for row in reader}
        file.seek(0, 2)
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        for result in results:
            if result["id"] not in existing:
                writer.writerow({field: result[field] for field in fields})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", action="store_true", help="새 실험 결과를 log.csv에 기록")
    parser.add_argument("--returns", type=Path, help="A207과 A220의 일별 순수익률 CSV 경로")
    args = parser.parse_args()
    results, daily_returns = run()
    if args.log:
        append_new_results(results)
    if args.returns:
        daily_returns.to_csv(args.returns, index_label="date", float_format="%.12g")
