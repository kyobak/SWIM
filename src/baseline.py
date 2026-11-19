"""베이스라인: '그냥 시장을 샀을 때'의 성적. 우리 알파를 비교하는 기준선이다.

1. 코스피 지수 보유: 지수를 사서 가만히 들고 있는 경우 (거래비용 없음)
2. 유니버스 동일가중: 그날 투자 대상(mask) 종목을 모두 같은 비중으로 산 경우
   - 종목 수가 바뀔 때만 비중을 다시 맞추며, 그만큼 거래비용을 뺀다

참고: 우리 알파는 롱숏 시장중립(산 금액 = 판 금액)이라 시장 전체가 오르내리는 영향을 받지 않는다.
그래서 알파의 Sharpe는 '0(아무것도 안 함)'과 비교하고, 위 베이스라인은
"시장에 그냥 투자했다면 이 정도였다"는 맥락을 보여 주는 용도로 쓴다.
"""
import pandas as pd

from src import config, metrics
from src.backtest import _research_data


def kospi_buy_hold() -> pd.Series:
    """코스피 지수의 일별 수익률."""
    kospi = config.load("kospi")["KOSPI"]
    return kospi.pct_change(fill_method=None).fillna(0)


def equal_weight_universe(cost: float = config.COST) -> pd.Series:
    """매일 투자 대상 종목을 같은 비중으로 보유했을 때의 일별 수익률 (롱온리)."""
    close, ret, mask = _research_data()
    w = mask.astype(float)
    w = w.div(w.sum(axis=1).replace(0, float("nan")), axis=0).fillna(0)   # 합 = 1
    held = w.shift(1).fillna(0)                                            # 어제 비중으로 오늘 수익
    gross = (held * ret.fillna(0)).sum(axis=1)
    return gross - metrics.turnover(w) * cost


def baseline_table() -> pd.DataFrame:
    """두 베이스라인의 학습·검증 구간 성적표."""
    series = {"코스피 보유": kospi_buy_hold(), "유니버스 동일가중": equal_weight_universe()}
    rows = []
    for name, daily in series.items():
        for label, (start, end) in [("학습", config.TRAIN), ("검증", config.VALID)]:
            part = daily.loc[start:end]
            rows.append({
                "베이스라인": name,
                "구간": label,
                "Sharpe": round(metrics.sharpe(part), 3),
                "연수익률": f"{metrics.annual_return(part):+.1%}",
                "MDD": f"{metrics.mdd(part):.1%}",
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(baseline_table().to_string(index=False))
