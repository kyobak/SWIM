"""A203: 최근 20거래일 저변동성 신호를 검증한다.

프로젝트 루트에서 실행: python -m experiments.low_volatility
report()가 결과를 experiments/log.csv에 자동으로 기록한다.
"""

import csv

from src import config
from src.backtest import report
from src.operators import rank, ts_std


EXPERIMENT_ID = "A203"
FORMULA = "rank(-ts_std(ret,20))"


def main() -> None:
    log_path = config.ROOT / "experiments" / "log.csv"
    with log_path.open(newline="", encoding="utf-8") as f:
        if EXPERIMENT_ID in {row["id"] for row in csv.DictReader(f)}:
            print(f"[{EXPERIMENT_ID}] 이미 기록돼 있어 건너뜁니다.")
            return

    # config.load()는 2024년 이후 테스트 구간을 자동으로 제외한다.
    ret = config.load("ret")
    alpha = rank(-ts_std(ret, 20))
    report(
        alpha,
        id=EXPERIMENT_ID,
        formula=FORMULA,
        owner="김용태",
        changed="신규 가설: 최근 20거래일 저변동성 종목의 다음 날 성과",
        note="반전 신호와 독립적인 저변동성 효과 검증",
    )


if __name__ == "__main__":
    main()
