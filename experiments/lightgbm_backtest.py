"""LightGBM 두 모델과 동일가중을 공통 조건으로 검증 백테스트한다.

실행: python -m experiments.lightgbm_backtest
최종 테스트 구간은 사용하지 않는다.
"""

import json

import numpy as np
import pandas as pd

from src import config, metrics
from src.backtest import _research_data, backtest


DATA = config.ROOT / "data" / "ml" / "selected5_h21"
OUT = config.ROOT / "experiments" / "results" / "jisu" / "lightgbm"

SCORES = [
    "equal_weight_score",
    "lgbm_return_score",
    "lgbm_rank_score",
]
SETTINGS = {"cost": 0.002, "rebalance": 21, "band": 0.2}


def main():
    predictions = pd.read_parquet(
        DATA / "validation_predictions.parquet"
    )
    _, ret, mask = _research_data()

    if predictions.duplicated(["date", "ticker"]).any():
        raise ValueError("예측 데이터에 날짜·종목 중복이 있습니다.")

    start, end = map(pd.Timestamp, config.VALID)
    if not predictions["date"].between(start, end).all():
        raise ValueError("예측 날짜가 검증 구간 밖에 있습니다.")

    if not np.isfinite(
        predictions[SCORES].to_numpy(dtype=float)
    ).all():
        raise ValueError("예측 점수에 결측 또는 무한값이 있습니다.")

    panels = {
        name: predictions.pivot(
            index="date", columns="ticker", values=name
        ).reindex(index=ret.index, columns=ret.columns)
        for name in SCORES
    }

    # 세 방식 모두 동일한 날짜·종목에서만 거래한다.
    # 미래 정답 유무는 거래 대상 선정에 사용하지 않는다.
    common_mask = mask.copy()
    for panel in panels.values():
        common_mask &= panel.notna()

    rows = []
    daily_returns = {}

    for name, alpha in panels.items():
        net, _, turnover = backtest(
            alpha, ret, common_mask, **SETTINGS
        )
        gross, _, _ = backtest(
            alpha,
            ret,
            common_mask,
            cost=0,
            rebalance=21,
            band=0.2,
        )

        part = net.loc[config.VALID[0]:config.VALID[1]]
        gross_part = gross.loc[config.VALID[0]:config.VALID[1]]
        to_part = turnover.loc[config.VALID[0]:config.VALID[1]]

        rows.append({
            "strategy": name,
            "valid_sharpe": metrics.sharpe(part),
            "valid_annual_return": metrics.annual_return(part),
            "valid_mdd": metrics.mdd(part),
            "valid_turnover": float(to_part.mean()),
            "valid_sharpe_cost0": metrics.sharpe(gross_part),
        })
        daily_returns[name] = part

    summary = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        OUT / "validation_backtest.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(daily_returns).to_csv(
        OUT / "validation_daily_returns.csv",
        index_label="date",
        encoding="utf-8-sig",
    )
    (OUT / "backtest_settings.json").write_text(
        json.dumps({
            **SETTINGS,
            "period": list(config.VALID),
            "coverage": "5개 입력이 모두 있는 공통 종목",
            "initial_position": "검증 시작 전 현금, 기존 엔진의 주기 적용",
            "note": "기존 전체 유니버스 동일가중 결과와 직접 비교하지 않음",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(summary.round(4).to_string(index=False))
    print("\n저장 위치:", OUT)


if __name__ == "__main__":
    main()