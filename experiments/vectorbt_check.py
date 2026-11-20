"""엔진 교차 검증: src/backtest.py의 계산을 공개 라이브러리 vectorbt로 다시 해서 비교한다. (박지성)

PR #8 리뷰 때 한 비교를 다시 실행할 수 있게 정리한 파일이다.
시험 답을 다른 계산기로 검산하는 것과 같다.

방법
  1. 같은 알파 rank(-ts_delta(close,5)) (A001)를 엔진에 넣어 비중 표 w를 얻는다
  2. 그 비중을 vectorbt에 그대로 넣어 매일 장 마감에 같은 비중이 되도록 사고팔게 한다
  3. 두 도구의 하루 수익률과 Sharpe를 학습·검증 구간별로 비교한다

판단 기준
  - 비용 0: 사실상 같아야 한다 (상관 1, 하루 최대 차이 1e-15 수준)
      → 미래 정보 차단, 시장중립, 수익률 계산이 맞다는 뜻
  - 비용 0.25%: 아주 조금 다른 게 정상 (vectorbt 쪽 비용이 약간 더 큼)
      → 엔진은 '어제 비중표 → 오늘 비중표'의 차이만큼만 거래했다고 보고 비용을 매긴다.
        vectorbt는 실제 보유 주식 수와 그날 가격으로 주문을 계산하므로,
        하루 동안 주가가 움직여 틀어진 비중을 다시 맞추는 매매의 비용까지 들어간다.
        (예: 10%로 맞춘 종목이 20% 오르면 장 마감엔 약 12% → 10%로 줄이는 매도 비용 발생)
  (PR #8 당시 비용 차감 시점 차이(엔진 다음 날 / vectorbt 당일)를 발견했고, PR #9에서 당일 차감으로 맞춤)

프로젝트 루트에서 실행: python -m experiments.vectorbt_check
log.csv에는 기록하지 않는다. 결과 표는 experiments/vectorbt_check.csv로 저장한다.
"""

import warnings

import pandas as pd

from src import config, metrics
from src.backtest import _research_data, backtest
from src.operators import rank, ts_delta


def main() -> None:
    import vectorbt as vbt

    warnings.filterwarnings("ignore")  # vectorbt 경고 문구 숨기기

    # config.load()는 2024년 이후 테스트 구간을 자동으로 제외한다.
    close, ret, mask = _research_data()
    alpha = rank(-ts_delta(close, 5))

    # vectorbt가 엔진과 완전히 같은 수익률을 보도록 ret으로 가격을 다시 만든다
    price = (1 + ret.fillna(0)).cumprod()

    rows = []
    for cost in [0.0, config.COST]:
        engine_net, w, _ = backtest(alpha, ret, mask, cost)
        pf = vbt.Portfolio.from_orders(
            price, size=w, size_type="targetpercent", fees=cost,
            group_by=True, cash_sharing=True, call_seq="auto",
            init_cash=1e9, freq="1D",
        )
        both = pd.DataFrame({"engine": engine_net, "vectorbt": pf.returns()})
        for label, (start, end) in [("학습", config.TRAIN), ("검증", config.VALID)]:
            part = both.loc[start:end]
            rows.append({
                "비용": cost,
                "구간": label,
                "엔진 Sharpe": round(metrics.sharpe(part["engine"]), 3),
                "vectorbt Sharpe": round(metrics.sharpe(part["vectorbt"]), 3),
                "상관": round(part.corr().iloc[0, 1], 4),
                "하루 최대 차이": float(f"{(part['engine'] - part['vectorbt']).abs().max():.1e}"),
            })

    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    out = config.ROOT / "experiments" / "vectorbt_check.csv"
    result.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"저장: {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
