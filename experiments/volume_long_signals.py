"""박지성의 5주차 실험: 거래량 기반 장기 신호 3개 × 밴드 유무 2가지 (11/22 회의 역할).

신호 (거래가 적거나 늘어나는 정도로 고르는, 천천히 변하는 신호)
  A305·A306 저회전율 60일      : 최근 60거래일 거래가 적은(회전율 낮은) 주식이 보상을 더 받는다 (유동성 프리미엄)
  A307·A308 아미후드 비유동성 60일: 거래대금에 비해 가격이 크게 움직이는(사고팔기 어려운) 주식이 보상을 더 받는다
  A309·A310 고거래량 프리미엄    : 최근 1개월 거래량이 평소(1년)보다 크게 늘어난 주식이 이후 더 오른다 (관심 증가 효과)

공통 조건 (11/22 회의 · 재원님 공지): 비용 0.20%, rebalance=21(월 1회)
  홀수 ID = 밴드 없음(비교용), 짝수 ID = band=0.2 (기본)
지수님 A103~A106(수익률·거래량 상관 알파)과는 다른 신호이다.

결과 저장
  - experiments/log.csv : report()가 한 줄씩 자동 기록
  - experiments/results/jiseong/{ID}_walk_forward.csv, {ID}_summary.csv : 워크포워드 결과

프로젝트 루트에서 실행: python -m experiments.volume_long_signals
"""

import csv

import numpy as np
import pandas as pd

from src import config
from src.backtest import _research_data, report
from src.operators import rank, ts_mean
from src.validation import print_report, walk_forward


OWNER = "박지성"
REBALANCE = 21


def recorded_ids() -> set[str]:
    """이미 기록된 실험은 재실행해도 중복으로 추가하지 않는다."""
    path = config.ROOT / "experiments" / "log.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return {row["id"] for row in csv.DictReader(f)}


def main() -> None:
    existing = recorded_ids()
    out_dir = config.ROOT / "experiments" / "results" / "jiseong"
    out_dir.mkdir(parents=True, exist_ok=True)

    # config.load()는 2024년 이후 테스트 구간을 자동으로 제외한다.
    close, ret, _ = _research_data()
    volume = config.load("volume")
    mktcap = config.load("mktcap")
    dollar_volume = (close * volume).replace(0, np.nan)   # 거래대금, 0이면 나눗셈 오류를 막기 위해 비움

    low_turnover = rank(-ts_mean(volume * close / mktcap, 60))
    amihud = rank(ts_mean(ret.abs() / dollar_volume, 60))
    abnormal_volume = rank(ts_mean(volume, 21) / ts_mean(volume, 252))

    F_TURN = "rank(-ts_mean(volume*close/mktcap, 60))"
    F_AMI = "rank(ts_mean(abs(ret)/(close*volume), 60))"
    F_ABN = "rank(ts_mean(volume,21) / ts_mean(volume,252))"

    # (id, 알파, 수식, band, 바꾼 것, 메모)
    experiments = (
        ("A305", low_turnover, F_TURN, None,
         "신규 가설: 60일 저회전율(유동성 프리미엄), 월 1회·밴드 없음",
         "비용 전 학습 -0.01/검증 0.09로 신호가 거의 없음. 워크포워드 이어 붙인 Sharpe -0.20(창 64% 플러스)"),
        ("A306", low_turnover, F_TURN, 0.2,
         "A305에 band=0.2 추가",
         "회전율 0.013→0.009. 비용 후 학습 0.01/검증 -0.01로 0 근처. 워크포워드 -0.13(창 64% 플러스)"),
        ("A307", amihud, F_AMI, None,
         "신규 가설: 60일 아미후드 비유동성, 월 1회·밴드 없음",
         "비용 전 검증부터 -0.33으로 신호가 뒤집힘. 워크포워드 -0.22(창 36% 플러스)"),
        ("A308", amihud, F_AMI, 0.2,
         "A307에 band=0.2 추가",
         "비용 후 학습 0.03/검증 -0.21. 워크포워드 -0.01(창 36% 플러스)로 0 근처"),
        ("A309", abnormal_volume, F_ABN, None,
         "신규 가설: 고거래량 프리미엄(1개월/1년 거래량), 월 1회·밴드 없음",
         "비용 전 학습 0.72로 신호는 있으나 검증 -0.11. 단순 분할 검증 -0.49와 달리 워크포워드 +0.25(창 64% 플러스)"),
        ("A310", abnormal_volume, F_ABN, 0.2,
         "A309에 band=0.2 추가",
         "회전율 0.039→0.031, 비용 후 학습 0.44/검증 -0.27. 워크포워드 +0.31(창 64% 플러스): "
         "단순 분할과 워크포워드 판정이 엇갈림(RQ2 사례)"),
    )

    for experiment_id, alpha, formula, band, changed, note in experiments:
        if experiment_id in existing:
            print(f"[{experiment_id}] 이미 기록돼 있어 건너뜁니다.")
            continue

        table, summary, _ = walk_forward(alpha, rebalance=REBALANCE, band=band)
        print_report(experiment_id, table, summary)
        table.to_csv(out_dir / f"{experiment_id}_walk_forward.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([summary]).to_csv(out_dir / f"{experiment_id}_summary.csv", index=False, encoding="utf-8-sig")

        report(
            alpha,
            id=experiment_id,
            formula=formula,
            owner=OWNER,
            changed=changed,
            note=note,
            rebalance=REBALANCE,
            band=band,
        )
        existing.add(experiment_id)


if __name__ == "__main__":
    main()
