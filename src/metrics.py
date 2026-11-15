"""성적표 지표: 일별 수익률(또는 비중)을 받아 숫자 하나로 요약한다.

모든 함수는 '하루 수익률' 단위의 pandas Series를 받는다.
1년 = 252거래일로 계산한다.
"""
import numpy as np
import pandas as pd

DAYS_PER_YEAR = 252


def sharpe(daily: pd.Series) -> float:
    """연율화 Sharpe = 평균 / 표준편차 × √252.

    '위험 한 단위당 얼마나 벌었나'. 1 이상이면 양호, 3 이상이면 버그부터 의심한다.
    """
    daily = daily.dropna()
    if len(daily) < 2 or daily.std(ddof=1) < 1e-12:   # 변동이 사실상 0이면 계산 불가
        return float("nan")
    return float(daily.mean() / daily.std(ddof=1) * np.sqrt(DAYS_PER_YEAR))


def annual_return(daily: pd.Series) -> float:
    """연평균 복리 수익률. 매일 수익을 재투자했다고 보고 1년 기준으로 환산한다."""
    daily = daily.dropna()
    if len(daily) == 0:
        return float("nan")
    growth = float((1 + daily).prod())
    return growth ** (DAYS_PER_YEAR / len(daily)) - 1


def mdd(daily: pd.Series) -> float:
    """최대 낙폭(MDD): 가장 높았던 시점 대비 가장 많이 떨어진 비율 (음수)."""
    daily = daily.dropna()
    if len(daily) == 0:
        return float("nan")
    equity = (1 + daily).cumprod()
    drawdown = equity / equity.cummax() - 1
    return float(drawdown.min())


def rank_ic(alpha: pd.DataFrame, ret: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    """날짜별 Rank IC: 오늘 알파 순위와 '내일' 수익률 순위의 상관계수.

    0보다 크면 알파가 다음 날 수익률 순서를 맞힌 것. 보통 0.02~0.05면 의미 있는 수준이다.
    오늘 알파와 내일 수익률을 짝지어야 하므로 ret을 하루 당겨(shift(-1)) 비교한다.
    """
    a = alpha.where(mask).rank(axis=1)
    r = ret.shift(-1).where(mask).rank(axis=1)
    return a.corrwith(r, axis=1, method="pearson").dropna()


def turnover(weights: pd.DataFrame) -> pd.Series:
    """날짜별 회전율: 어제 대비 비중을 얼마나 바꿨는지 (|변화량|의 합).

    1.0이면 전체 자산의 절반을 팔고 절반을 산 것과 같다. 거래비용은 이 값에 비례한다.
    """
    w = weights.fillna(0)
    change = w.diff()
    change.iloc[0] = w.iloc[0]          # 첫날은 '비중 0 → 첫 포지션'으로 전부 새로 산 것
    return change.abs().sum(axis=1)
