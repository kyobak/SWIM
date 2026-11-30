"""저PBR 기본형과 20거래일 평균형 비교. 실행: python -m experiments.low_pbr

실험 로그에 새 ID를 기록하려면 --log를 추가한다.
"""

import argparse
import csv

from src import config, metrics
from src.backtest import report
from src.operators import rank, ts_mean


def run():
    pbr = config.load("pbr")
    score = rank(-pbr.where(pbr > 0))
    smooth_score = ts_mean(score, 20)
    results = []
    for base_id, smooth_id, band_args in [
        ("A206", "A207", {"band": 0.2}),
        ("A208", "A209", {}),
    ]:
        base = report(score, id=base_id, formula="rank(-positive_pbr)", owner="김용태",
                      changed="양수 PBR의 당일 순위", rebalance=21, log=False, **band_args)
        smooth = report(smooth_score, id=smooth_id, formula="ts_mean(rank(-positive_pbr),20)",
                        owner="김용태", changed=f"{base_id}의 점수를 20거래일 평균으로 변경",
                        rebalance=21, log=False, **band_args)
        valid = slice(*config.VALID)
        smoother_wins = (metrics.sharpe(smooth["daily_returns"].loc[valid])
                         > metrics.sharpe(base["daily_returns"].loc[valid]))
        base["adopted"] = "기본형 유지" if band_args and not smoother_wins else "비교 기준"
        if band_args:
            smooth["adopted"] = "채택" if smoother_wins else "미채택"
        else:
            smooth["adopted"] = "비교용"
        base["note"] = "월 1회, 밴드 적용" if band_args else "월 1회, 밴드 없음 대조군"
        smooth["note"] = f"{base_id} 대비 검증 Sharpe {base['valid_sharpe']} → {smooth['valid_sharpe']}"
        results.extend([base, smooth])
    return results


def append_new_results(results):
    path = config.ROOT / "experiments" / "log.csv"
    with path.open("r+", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        existing = {row["id"] for row in reader}
        file.seek(0, 2)
        writer = csv.DictWriter(file, fieldnames=reader.fieldnames, lineterminator="\n")
        for result in results:
            if result["id"] not in existing:
                writer.writerow({field: result[field] for field in reader.fieldnames})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", action="store_true", help="새 실험 결과를 log.csv에 기록")
    args = parser.parse_args()
    results = run()
    if args.log:
        append_new_results(results)
