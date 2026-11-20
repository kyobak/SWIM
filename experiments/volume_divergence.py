"""거래량·가격 괴리 알파: 매일 vs 21거래일 리밸런싱 비교."""

import csv

import numpy as np

from src import config
from src.backtest import report
from src.operators import rank, ts_corr


def main():
    # 실수로 재실행해 같은 ID가 중복 기록되는 것을 방지한다.
    log_path = config.ROOT / "experiments" / "log.csv"
    with log_path.open(encoding="utf-8-sig", newline="") as f:
        used_ids = {row["id"] for row in csv.DictReader(f)}

    duplicate_ids = used_ids & {"A101", "A102"}
    if duplicate_ids:
        raise ValueError(
            f"이미 기록된 실험 ID입니다: {sorted(duplicate_ids)}. "
            "기존 로그를 확인하세요."
        )

    # 팀 공통 로딩 함수 사용: 2023년까지만 연구에 사용한다.
    close = config.load("close")
    volume = config.load("volume").reindex_like(close)

    # 가설: 거래량 순위와 가격 순위의 동행이 약한 종목을 선호한다.
    # 최근 10거래일의 상관관계가 낮을수록 높은 점수를 부여한다.
    alpha = -ts_corr(rank(volume), rank(close), 10)

    # 상관계수를 계산할 수 없는 값은 결측으로 유지한다.
    alpha = alpha.replace([np.inf, -np.inf], np.nan)

    if not alpha.notna().any().any():
        raise ValueError("계산 가능한 알파가 없습니다. 입력 데이터를 확인하세요.")

    formula = "-ts_corr(rank(volume),rank(close),10)"

    daily = report(
        alpha,
        id="A101",
        formula=formula,
        owner="박지수",
        changed="신규 가설: 거래량·가격 순위의 10거래일 상관에 음수 부호",
        rebalance=1,
        note="기본 실험. 매 거래일 비중 조정. A102와 주기 비교.",
    )

    monthly = report(
        alpha,
        id="A102",
        formula=formula,
        owner="박지수",
        changed="A101 대비 rebalance만 1에서 21로 변경",
        rebalance=21,
        note="21거래일마다 비중 조정. 수식과 거래비용 가정은 A101과 동일.",
    )

    print("\n비교 결과")
    for result in (daily, monthly):
        print(
            f"{result['id']} | "
            f"학습 Sharpe {result['train_sharpe']} | "
            f"검증 Sharpe {result['valid_sharpe']} | "
            f"회전율 {result['turnover']}"
        )


if __name__ == "__main__":
    main()