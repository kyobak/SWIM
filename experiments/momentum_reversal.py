"""박지성의 반전·모멘텀 계열 실험 2건 × 리밸런싱 2가지 (매일 / 월 1회).

A301·A302 모멘텀 12-1 (매일 / 월 1회): 지난 1년 동안 오른 종목이 계속 오르는지
                                     (최근 1개월은 단기 반전과 겹치므로 뺀다)
A303·A304 업종 중립 5일 반전 (매일 / 월 1회): 5일 반전에서 업종 전체의 움직임을 빼고,
                                           같은 업종 안에서만 비교

리밸런싱 주기는 log.csv의 settings 칸에 rebalance=1 / rebalance=21로 기록된다.

프로젝트 루트에서 실행: python -m experiments.momentum_reversal
report()가 실행 결과를 experiments/log.csv에 자동으로 기록한다.
"""

import csv

from src import config
from src.backtest import report
from src.operators import group_neutralize, rank, ts_delay


OWNER = "박지성"


def recorded_ids() -> set[str]:
    """이미 기록된 실험은 재실행해도 중복으로 추가하지 않는다."""
    path = config.ROOT / "experiments" / "log.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return {row["id"] for row in csv.DictReader(f)}


def main() -> None:
    existing = recorded_ids()

    # config.load()는 2024년 이후 테스트 구간을 자동으로 제외한다.
    close = config.load("close")
    sector = config.load("sector")

    momentum = rank(ts_delay(close, 21) / ts_delay(close, 252) - 1)
    reversal_ind = rank(group_neutralize(-(close / ts_delay(close, 5) - 1), sector))

    # (id, 알파, 수식, 리밸런싱 주기, 바꾼 것, 메모)
    experiments = (
        (
            "A301", momentum, "rank(ts_delay(close,21) / ts_delay(close,252) - 1)", 1,
            "신규 가설: 12개월 모멘텀(최근 1개월 제외)",
            "회전율 0.083으로 낮아 비용 영향은 작지만, 비용 전에도 학습 -0.17/검증 0.14로 신호가 거의 없음",
        ),
        (
            "A302", momentum, "rank(ts_delay(close,21) / ts_delay(close,252) - 1)", 21,
            "A301을 월 1회 리밸런싱",
            "회전율 0.083→0.020. 비용 후 검증만 겨우 양수(0.03), 비용 전 학습 -0.17로 신호 자체가 약함",
        ),
        (
            "A303", reversal_ind, "rank(group_neutralize(-(close / ts_delay(close,5) - 1), sector))", 1,
            "A201의 5일 반전에서 업종 평균을 뺌 (같은 업종 안에서만 비교)",
            "비용 전 학습 2.70/검증 0.55로 A001(1.72/0.43)보다 신호가 강해짐. 회전율 0.571로 비용에 잠식",
        ),
        (
            "A304", reversal_ind, "rank(group_neutralize(-(close / ts_delay(close,5) - 1), sector))", 21,
            "A303을 월 1회 리밸런싱",
            "회전율 0.571→0.063으로 줄었지만 비용 전 학습 2.70→0.59로 신호도 크게 약해짐. "
            "5일 반전은 효력이 짧아 오래 들고 있으면 신호를 잃음",
        ),
    )

    for experiment_id, alpha, formula, rebalance, changed, note in experiments:
        if experiment_id in existing:
            print(f"[{experiment_id}] 이미 기록돼 있어 건너뜁니다.")
            continue
        report(
            alpha,
            id=experiment_id,
            formula=formula,
            owner=OWNER,
            changed=changed,
            note=note,
            rebalance=rebalance,
        )
        existing.add(experiment_id)


if __name__ == "__main__":
    main()
