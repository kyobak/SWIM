"""장기 거래량 알파의 업종 중립화 전후 비교."""

import csv

import numpy as np
import pandas as pd

from src import config
from src.backtest import _research_data, report
from src.operators import (
    group_neutralize,
    ts_corr,
    ts_delay,
    ts_mean,
)
from src.validation import walk_forward, print_report


COST = 0.002
BASE_FORMULA = (
    "ts_corr(close/ts_delay(close,1)-1,"
    "volume/ts_mean(volume,20),60)"
)


def main():
    log_path = config.ROOT / "experiments" / "log.csv"
    with log_path.open(encoding="utf-8-sig", newline="") as f:
        used_ids = {row["id"] for row in csv.DictReader(f)}

    duplicates = used_ids & {"A105", "A106"}
    if duplicates:
        raise ValueError(f"이미 기록된 실험 ID입니다: {sorted(duplicates)}")

    close, ret, mask = _research_data()
    volume = config.load("volume").reindex_like(close)
    sector = config.load("sector")

    if close.index.max() > pd.Timestamp(config.RESEARCH_END):
        raise ValueError("연구 종료일 이후 데이터가 포함됐습니다.")

    # 기존 A104와 같은 수식
    previous_close = ts_delay(close, 1)
    daily_return = close / previous_close.where(previous_close > 0) - 1

    volume_mean = ts_mean(volume, 20)
    relative_volume = volume / volume_mean.where(volume_mean > 0)

    daily_return = daily_return.replace([np.inf, -np.inf], np.nan)
    relative_volume = relative_volume.replace([np.inf, -np.inf], np.nan)

    base = ts_corr(daily_return, relative_volume, 60)
    base = base.replace([np.inf, -np.inf], np.nan)

    # 업종 평균에는 그날 투자 가능한 종목만 포함한다.
    # 두 비교 조건 모두 같은 mask를 적용한다.
    base = base.where(mask)

    if not base.notna().any().any():
        raise ValueError("계산 가능한 알파가 없습니다.")

    # 기존 연산자와 동일하게 업종은 기간 내 고정으로 취급한다.
    groups = sector.iloc[-1] if isinstance(sector, pd.DataFrame) else sector
    groups = groups.reindex(base.columns)

    # 업종 누락 종목이 중립화 조건에서만 빠지는 비교 오류를 방지한다.
    active_columns = base.notna().any(axis=0)
    missing_sector = groups.index[groups.isna() & active_columns]
    if len(missing_sector):
        raise ValueError(
            "투자 대상 중 업종이 없는 종목이 있습니다: "
            f"{missing_sector.tolist()[:20]}"
        )

    neutral = group_neutralize(base, groups)

    # 중립화 후 각 날짜·업종의 알파 평균이 0인지 확인한다.
    sector_means = neutral.T.groupby(groups).mean().T
    values = sector_means.to_numpy()
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        raise ValueError("중립화 후 유효한 값이 없습니다.")
    if not np.allclose(finite_values, 0.0, atol=1e-10):
        raise ValueError("업종별 알파 평균이 0이 아닙니다.")

    print("업종 중립화 계산 확인: 업종별 알파 평균 0")

    runs = [
        (
            "A105",
            base,
            BASE_FORMULA,
            "A104 재현: 업종 중립화 비교 기준",
        ),
        (
            "A106",
            neutral,
            f"group_neutralize({BASE_FORMULA},sector)",
            "A105 대비 투자 대상 내 업종 평균 차감만 추가",
        ),
    ]

    output_dir = config.ROOT / "experiments" / "results" / "jisu"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 두 조건의 검증 계산이 끝난 뒤 로그를 기록한다.
    wf_results = {}
    for run_id, alpha, _, _ in runs:
        table, summary, _ = walk_forward(
            alpha,
            rebalance=21,
            band=0.2,
            cost=COST,
            ret=ret,
            mask=mask,
        )
        wf_results[run_id] = (table, summary)
        print_report(run_id, table, summary)

    for run_id, alpha, formula, changed in runs:
        result = report(
            alpha,
            id=run_id,
            formula=formula,
            owner="박지수",
            changed=changed,
            settings=(
                "longshort, cost=0.002, rebalance=21, band=0.2, "
                f"sector_neutral={run_id == 'A106'}"
            ),
            note=(
                "업종은 기간 내 고정으로 가정. "
                "양 조건에 동일 mask 적용. 채택 보류. "
                "walk-forward 결과 별도 저장."
            ),
            cost=COST,
            rebalance=21,
            band=0.2,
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