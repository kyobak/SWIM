"""60거래일 수익률·상대 거래량 상관 알파 실험."""

import csv

import numpy as np
import pandas as pd

from src import config
from src.backtest import report
from src.operators import ts_corr, ts_delay, ts_mean
from src.validation import walk_forward, print_report


FORMULA = (
    "ts_corr(close/ts_delay(close,1)-1,"
    "volume/ts_mean(volume,20),60)"
)
COST = 0.002
RUNS = [
    ("A103", None),
    ("A104", 0.2),
]


def main():
    # 이미 기록한 실험을 실수로 중복 실행하지 않는다.
    log_path = config.ROOT / "experiments" / "log.csv"
    with log_path.open(encoding="utf-8-sig", newline="") as f:
        used_ids = {row["id"] for row in csv.DictReader(f)}

    duplicates = used_ids & {run_id for run_id, _ in RUNS}
    if duplicates:
        raise ValueError(
            f"이미 기록된 ID입니다: {sorted(duplicates)}. "
            "기존 로그를 확인하세요."
        )

    # 반드시 공통 로딩 함수를 사용한다.
    close = config.load("close")
    volume = config.load("volume").reindex_like(close)

    if close.index.max() > pd.Timestamp(config.RESEARCH_END):
        raise ValueError("연구 종료일 이후 데이터가 포함됐습니다.")

    # 수익률: 오늘 종가 / 전 거래일 종가 - 1
    previous_close = ts_delay(close, 1)
    daily_return = close / previous_close.where(previous_close > 0) - 1

    # 상대 거래량: 오늘 거래량 / 최근 20거래일 평균 거래량
    volume_mean = ts_mean(volume, 20)
    relative_volume = volume / volume_mean.where(volume_mean > 0)

    # 계산 불가능한 값은 결측으로 유지한다.
    daily_return = daily_return.replace([np.inf, -np.inf], np.nan)
    relative_volume = relative_volume.replace([np.inf, -np.inf], np.nan)

    # 최근 60거래일 동안 수익률과 상대 거래량의 상관관계
    alpha = ts_corr(daily_return, relative_volume, 60)
    alpha = alpha.replace([np.inf, -np.inf], np.nan)

    if not alpha.notna().any().any():
        raise ValueError("계산 가능한 알파가 없습니다.")

    output_dir = config.ROOT / "experiments" / "results" / "jisu"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 먼저 두 조건의 walk-forward 계산을 확인한다.
    wf_results = {}
    for run_id, band in RUNS:
        table, summary, _ = walk_forward(
            alpha,
            rebalance=21,
            band=band,
            cost=COST,
        )
        wf_results[run_id] = (table, summary)
        print_report(f"{run_id}: band={band}", table, summary)

    # 성적표와 실험 로그를 기록하고 walk-forward 결과도 저장한다.
    for run_id, band in RUNS:
        options = {"rebalance": 21, "cost": COST}
        if band is not None:
            options["band"] = band

        result = report(
            alpha,
            id=run_id,
            formula=FORMULA,
            owner="박지수",
            changed=(
                "신규 가설: 60거래일 수익률·상대 거래량의 양의 상관"
                if band is None
                else "A103 대비 band만 없음에서 0.2로 변경"
            ),
            settings=f"longshort, cost={COST}, rebalance=21, band={band}",
            note=(
                "상관기간 60일, 상대 거래량 평균기간 20일 고정. "
                "최종 채택 보류. walk-forward 결과 별도 저장."
            ),
            **options,
        )

        table, summary = wf_results[run_id]
        table.to_csv(
            output_dir / f"{run_id}_walk_forward.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame([summary]).to_csv(
            output_dir / f"{run_id}_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"\n{run_id} 기록 완료 | "
            f"검증 Sharpe={result['valid_sharpe']} | "
            f"회전율={result['turnover']}"
        )


if __name__ == "__main__":
    main()