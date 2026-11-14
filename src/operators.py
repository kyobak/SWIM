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


def ts_std(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """종목별로 최근 n거래일의 표본 표준편차를 계산한다."""
    if n < 2:
        raise ValueError("n은 2 이상이어야 합니다.")
    return x.rolling(window=n, min_periods=n).std(ddof=1)


def ts_corr(x: pd.DataFrame, y: pd.DataFrame, n: int) -> pd.DataFrame:
    """종목별로 최근 n거래일의 두 값 사이 상관계수를 계산한다."""
    if n < 2:
        raise ValueError("n은 2 이상이어야 합니다.")
    return x.rolling(window=n, min_periods=n).corr(y, pairwise=False)


def group_neutralize(
    x: pd.DataFrame,
    groups: pd.Series | pd.DataFrame,
) -> pd.DataFrame:
    """날짜별로 종목 값에서 업종 평균을 뺀다. 업종은 전 기간 동일하다고 가정한다."""
    if isinstance(groups, pd.DataFrame):
        groups = groups.iloc[-1]

    groups = groups.reindex(x.columns)
    group_means = x.T.groupby(groups).transform("mean").T
    return x - group_means


def ts_decay_linear(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """최근 n거래일에 오래된 값부터 1~n의 가중치를 주어 평균을 구한다."""
    if n < 1:
        raise ValueError("n은 1 이상이어야 합니다.")

    weights = list(range(1, n + 1))
    weight_sum = sum(weights)

    return x.rolling(window=n, min_periods=n).apply(
        lambda values: (values * weights).sum() / weight_sum,
        raw=True,
    )