import pandas as pd


def rank(x: pd.DataFrame) -> pd.DataFrame:
    """같은 날짜의 종목들을 비교해 순위를 비율로 반환한다."""
    return x.rank(axis=1, method="average", pct=True)


def ts_delay(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """종목별로 n거래일 전 값을 가져온다."""
    if n < 0:
        raise ValueError("n은 0 이상이어야 합니다.")
    return x.shift(n)


def ts_delta(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """종목별로 오늘 값에서 n거래일 전 값을 뺀다."""
    return x - ts_delay(x, n)


def ts_mean(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """종목별로 오늘을 포함한 최근 n거래일의 평균을 구한다."""
    if n < 1:
        raise ValueError("n은 1 이상이어야 합니다.")
    return x.rolling(window=n, min_periods=n).mean()