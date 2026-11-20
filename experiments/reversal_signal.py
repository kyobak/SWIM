"""김용태의 단기 반전 실험 2건.

프로젝트 루트에서 실행: python -m experiments.reversal_signal
report()가 실행 결과를 experiments/log.csv에 자동으로 기록한다.
"""

import csv

from src import config
from src.backtest import report
from src.operators import rank, ts_delay


OWNER = "김용태"
EXPERIMENTS = (
    (
        "A201",
        5,
        "A001의 5일 원 단위 가격변화를 5일 수익률로 변경",
        "A001 대비 가격 수준에 따른 순위 차이 확인",
    ),
    (
        "A202",
        10,
        "A201의 관찰 기간을 5일에서 10일로 변경",
        "A201 대비 관찰 기간에 따른 신호·회전율 차이 확인",
    ),
)


def recorded_ids() -> set[str]:
    """이미 기록된 실험은 재실행해도 중복으로 추가하지 않는다."""
    path = config.ROOT / "experiments" / "log.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return {row["id"] for row in csv.DictReader(f)}


def main() -> None:
    existing = recorded_ids()
    if all(experiment_id in existing for experiment_id, *_ in EXPERIMENTS):
        print("A201·A202가 이미 log.csv에 기록돼 있습니다.")
        return

    # config.load()는 2024년 이후 테스트 구간을 자동으로 제외한다.
    close = config.load("close")

    for experiment_id, days, changed, note in EXPERIMENTS:
        if experiment_id in existing:
            print(f"[{experiment_id}] 이미 기록돼 있어 건너뜁니다.")
            continue

        formula = f"rank(-(close / ts_delay(close,{days}) - 1))"
        alpha = rank(-(close / ts_delay(close, days) - 1))
        report(
            alpha,
            id=experiment_id,
            formula=formula,
            owner=OWNER,
            changed=changed,
            note=note,
        )
        existing.add(experiment_id)


if __name__ == "__main__":
    main()
