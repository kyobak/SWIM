"""알파 점수표를 ML 입력 표로 변환하는 공통 함수.

알파 선정·예측 기간 결정·실제 데이터 읽기·파일 저장은 하지 않는다.
입력의 결측값도 임의로 채우거나 제거하지 않는다.
"""

from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd


RESERVED = {"date", "ticker", "target_return", "label_end"}


def make_forward_target(
    returns: pd.DataFrame,
    horizon: int,
    *,
    exclude=(),
) -> pd.DataFrame:
    """t+1부터 t+horizon까지의 복리수익률을 만든다.

    필요한 미래 수익률 중 하나라도 결측이거나
    EXCLUDE 대상이면 정답도 결측이다.
    """
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, Integral)
        or horizon < 1
    ):
        raise ValueError("horizon은 1 이상의 정수여야 합니다.")

    clean = returns.replace([np.inf, -np.inf], np.nan)

    # 원본을 바꾸지 않고 정답 계산용 사본에서만 제외한다.
    for ticker, start, end, _reason in exclude:
        if ticker not in clean.columns:
            continue

        excluded_dates = (
            (clean.index >= pd.Timestamp(start))
            & (clean.index <= pd.Timestamp(end))
        )
        clean.loc[excluded_dates, ticker] = np.nan

    target = pd.DataFrame(
        1.0, index=clean.index, columns=clean.columns
    )

    for step in range(1, horizon + 1):
        target = target * (1 + clean.shift(-step))

    return (target - 1).replace([np.inf, -np.inf], np.nan)


def build_dataset(
    *,
    alphas: Mapping[str, pd.DataFrame],
    returns: pd.DataFrame,
    mask: pd.DataFrame,
    horizon: int,
    research_end: str,
    exclude=(),
) -> pd.DataFrame:
    """날짜×종목별 알파들을 날짜·종목당 한 행으로 합친다."""
    if not alphas:
        raise ValueError("알파 점수표를 하나 이상 전달해야 합니다.")

    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("수익률표의 행은 날짜 인덱스여야 합니다.")
    if returns.empty:
        raise ValueError("수익률표가 비어 있습니다.")
    if returns.index.hasnans:
        raise ValueError("날짜에 결측값이 있습니다.")
    if returns.index.has_duplicates or returns.columns.has_duplicates:
        raise ValueError("날짜 또는 종목이 중복돼 있습니다.")
    if not returns.index.is_monotonic_increasing:
        raise ValueError("날짜는 오름차순이어야 합니다.")
    if returns.index.max() > pd.Timestamp(research_end):
        raise ValueError("연구 종료일 이후 데이터가 포함돼 있습니다.")

    for name, table in [("mask", mask), *alphas.items()]:
        if (
            not table.index.equals(returns.index)
            or not table.columns.equals(returns.columns)
        ):
            raise ValueError(
                f"{name}: 날짜·종목 및 순서가 수익률표와 다릅니다."
            )

    for name in alphas:
        if not isinstance(name, str) or not name or name in RESERVED:
            raise ValueError(f"사용할 수 없는 알파 이름입니다: {name}")

    if mask.isna().any().any():
        raise ValueError("mask에 결측값이 있습니다.")
    if not all(pd.api.types.is_bool_dtype(dtype) for dtype in mask.dtypes):
        raise ValueError("mask는 True/False 표여야 합니다.")

    target = make_forward_target(
        returns, horizon, exclude=exclude
    )
    label_end = pd.Series(
        returns.index, index=returns.index
    ).shift(-horizon)

    # 신호를 만드는 당일의 투자 대상만 행으로 만든다.
    # 미래의 투자 대상 여부로 행을 선택하지 않는다.
    rows, cols = np.nonzero(mask.to_numpy(dtype=bool))

    frame = pd.DataFrame({
        "date": returns.index.to_numpy()[rows],
        "ticker": returns.columns.to_numpy()[cols],
    })

    for name, score in alphas.items():
        clean = score.replace([np.inf, -np.inf], np.nan)
        frame[name] = clean.to_numpy()[rows, cols]

    frame["target_return"] = target.to_numpy()[rows, cols]
    frame["label_end"] = label_end.to_numpy()[rows]

    return frame.sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)


def split_period(
    frame: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    """날짜와 정답 종료일이 모두 기간 안에 있는 행만 선택한다.

    정답을 알 수 없는 행은 제외한다.
    입력 알파의 결측 처리 방식은 여기서 결정하지 않는다.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end:
        raise ValueError("시작일은 종료일보다 늦을 수 없습니다.")

    selected = (
        frame["date"].between(start, end)
        & frame["label_end"].gt(frame["date"])
        & frame["label_end"].le(end)
        & frame["target_return"].notna()
        & np.isfinite(frame["target_return"])
    )
    return frame.loc[selected].copy().reset_index(drop=True)