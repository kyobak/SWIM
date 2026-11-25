"""백테스트 엔진: 알파(날짜×종목 점수표) → 하루 수익률 → 성적표.

핵심 규칙 (계획서 · 킥오프 약속)
1. t일 알파로 정한 비중은 t+1일 수익률에만 적용한다 (shift(1)은 이 파일에서만).
2. 투자 대상(mask) 적용도 이 파일에서만 한다.
3. 데이터는 config.load()로만 읽는다 → 테스트 구간(2024~)은 자동으로 잘린다.
"""
import csv
import json
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from src import config, metrics

# 투자 대상에서 제외할 '수익률 발생일' (11/12 회의 결정, docs: 이상치 점검 보고서)
# 이 날의 수익률을 받지 않도록, 전 거래일부터 해당 종목 비중을 0으로 만든다.
EXCLUDE = [
    # (종목코드, 시작일, 종료일, 사유)
    ("111610", "2016-01-14", "2016-01-22", "승화프리텍 정리매매 기간"),
    ("001440", "2016-03-18", "2016-03-18", "대한전선 수정주가 검증 필요"),
    ("001440", "2020-11-20", "2020-11-20", "대한전선 수정주가 검증 필요"),
]


def build_mask(close: pd.DataFrame, universe: dict, exclude=EXCLUDE) -> pd.DataFrame:
    """그날 투자 대상인지(True/False) 나타내는 날짜×종목 표를 만든다.

    ① 월말 상위 300 목록은 '다음 거래일'부터 다음 목록 전까지 적용한다.
       (월말 종가로 뽑은 목록을 그날 바로 쓰면 미래를 엿보는 셈이 된다)
    ② 그날 종가가 없으면(거래정지 등) 제외한다.
    ③ EXCLUDE의 수익률 발생일은 전 거래일부터 제외한다.
    """
    mask = pd.DataFrame(False, index=close.index, columns=close.columns)
    days = close.index

    for list_date in sorted(universe):
        start_pos = days.searchsorted(pd.Timestamp(list_date), side="right")
        if start_pos >= len(days):
            break
        tickers = [t for t in universe[list_date] if t in mask.columns]
        mask.iloc[start_pos:, :] = False
        mask.iloc[start_pos:, mask.columns.get_indexer(tickers)] = True

    mask &= close.notna()

    for ticker, start, end, _reason in exclude:
        if ticker not in mask.columns:
            continue
        first = days.searchsorted(pd.Timestamp(start))     # 시작일 위치
        last = days.searchsorted(pd.Timestamp(end), side="right")
        first = max(first - 1, 0)                           # 전 거래일부터 비중 0
        mask.iloc[first:last, mask.columns.get_loc(ticker)] = False

    return mask


def backtest(alpha: pd.DataFrame, ret: pd.DataFrame, mask: pd.DataFrame, cost: float = config.COST,
             rebalance: int = 1, band: float | None = None):
    """롱숏 시장중립 백테스트.

    매일 투자 대상 종목의 알파에서 평균을 빼고(시장중립),
    절댓값 합이 1이 되도록 나눠 비중을 만든다 (산 금액 0.5 + 판 금액 0.5).

    rebalance: 며칠마다 비중을 새로 맞출지 (1=매일, 5=주 1회, 21=월 1회).
               그 사이에는 직전 비중을 그대로 유지한다.
               단, 투자 대상에서 빠진 종목(거래정지·정리매매 등)은 그날 바로 비중 0으로 정리한다.
    band: 리밸런싱 날에 '순위가 크게 바뀐 종목만' 사고판다 (None = 사용 안 함, 11/22 회의 결정 0.2).
          예) band=0.2, 투자 대상 300종목 → 마지막으로 거래했을 때보다 순위가 60등 이상 바뀐 종목만 거래.
          - 비교 기준은 '마지막으로 거래했을 때의 순위'다 (조금씩 계속 밀리는 종목도 결국 거래되도록).
          - 새로 들어오거나 비중이 0이던 종목은 밴드와 관계없이 거래한다.
          - 거래 뒤에는 다시 시장중립(평균 0)·절댓값 합 1로 맞춘다
            (안 바꾼 종목 때문에 산 금액과 판 금액이 어긋나 시장 방향에 돈을 거는 것을 막기 위해).

    반환: (net 하루 수익률, 비중 표, 회전율)
    """
    a = alpha.reindex_like(mask).where(mask)
    a = a.sub(a.mean(axis=1), axis=0)                       # 시장중립: 평균 0
    gross_size = a.abs().sum(axis=1).replace(0, float("nan"))
    w = a.div(gross_size, axis=0).fillna(0)                 # 절댓값 합 = 1

    if band is not None:
        rank = a.rank(axis=1, ascending=False)              # 1등 = 알파 점수가 가장 높은 종목
        w = _apply_band(w, rank, mask, rebalance, band)
    elif rebalance > 1:
        is_rebalance_day = (np.arange(len(w)) % rebalance) == 0
        w = w[is_rebalance_day].reindex(w.index).ffill()    # 리밸런싱 날 비중을 다음 리밸런싱까지 유지
        w = w.where(mask, 0.0)                              # 투자 대상에서 빠지면 즉시 정리

    held = w.shift(1).fillna(0)                             # ★ 어제 정한 비중으로 오늘 수익
    gross = (held * ret.reindex_like(held).fillna(0)).sum(axis=1)
    to = metrics.turnover(w)
    net = gross - to * cost                                 # 오늘 종가에 사고판 만큼 오늘 비용 차감
    return net, w, to


def _apply_band(target: pd.DataFrame, rank: pd.DataFrame, mask: pd.DataFrame,
                rebalance: int, band: float) -> pd.DataFrame:
    """밴드 규칙으로 실제 보유 비중을 만든다 (backtest의 band 설명 참고)."""
    T, R, M = target.to_numpy(), rank.to_numpy(), mask.to_numpy()
    W = np.zeros_like(T)
    cur = np.zeros(T.shape[1])                              # 지금 들고 있는 비중
    last_rank = np.full(T.shape[1], np.nan)                 # 마지막으로 거래했을 때의 순위

    for i in range(len(T)):
        cur = np.where(M[i], cur, 0.0)                      # 투자 대상에서 빠지면 즉시 정리
        if i % rebalance == 0:
            threshold = band * M[i].sum()                   # 예) 0.2 × 300 = 60등
            moved = np.abs(R[i] - last_rank) >= threshold
            new = np.isnan(last_rank) | (cur == 0)
            trade = M[i] & (moved | new)
            cur = np.where(trade, T[i], cur)
            last_rank = np.where(trade, R[i], last_rank)
            last_rank = np.where(M[i], last_rank, np.nan)   # 빠진 종목은 기록 초기화

            if M[i].any():                                  # 다시 시장중립 · 절댓값 합 1
                cur[M[i]] -= cur[M[i]].mean()
                size = np.abs(cur).sum()
                cur = cur / size if size > 0 else cur
        W[i] = cur

    return pd.DataFrame(W, index=target.index, columns=target.columns)


@lru_cache(maxsize=1)
def _research_data():
    """연구 구간 데이터와 mask를 한 번만 만들어 재사용한다."""
    close = config.load("close")
    ret = config.load("ret")
    with open(config.DATA_DIR / "universe.json", encoding="utf-8") as f:
        universe = json.load(f)
    return close, ret, build_mask(close, universe)


def _summary(net: pd.Series, period) -> dict:
    part = net.loc[period[0]:period[1]]
    return {
        "sharpe": metrics.sharpe(part),
        "annual_return": metrics.annual_return(part),
        "mdd": metrics.mdd(part),
    }


def report(alpha, id, formula, owner, changed="", settings="", adopted="", note="",
           cost=config.COST, rebalance=1, band=None, log=True, verbose=True):
    """알파 하나를 백테스트해서 성적표를 출력하고 experiments/log.csv에 한 줄 추가한다.

    예) report(rank(-ts_delta(close, 5)), id="A001", formula="rank(-ts_delta(close,5))", owner="박재원")
    """
    close, ret, mask = _research_data()
    net, w, to = backtest(alpha, ret, mask, cost, rebalance, band)
    gross, _, _ = backtest(alpha, ret, mask, cost=0, rebalance=rebalance, band=band)         # 비용 효과를 따로 보기 위해
    ic = metrics.rank_ic(alpha.reindex_like(mask), ret, mask)

    train, valid = _summary(net, config.TRAIN), _summary(net, config.VALID)
    result = {
        "id": id,
        "date": date.today().isoformat(),
        "owner": owner,
        "formula": formula,
        "changed": changed,
        "settings": settings or f"longshort, cost={cost}, rebalance={rebalance}, band={band}",
        "train_sharpe": round(train["sharpe"], 3),
        "valid_sharpe": round(valid["sharpe"], 3),
        "ic": round(float(ic.loc[config.VALID[0]:config.VALID[1]].mean()), 4),
        "turnover": round(float(to.mean()), 3),
        "adopted": adopted,
        "note": note,
    }

    if verbose:
        print(f"[{id}] {formula}")
        print(f"  학습 Sharpe {result['train_sharpe']:>6} | 연수익 {train['annual_return']:+.1%} | MDD {train['mdd']:.1%}")
        print(f"  검증 Sharpe {result['valid_sharpe']:>6} | 연수익 {valid['annual_return']:+.1%} | MDD {valid['mdd']:.1%}")
        print(f"  (비용 0일 때) 학습 Sharpe {metrics.sharpe(gross.loc[config.TRAIN[0]:config.TRAIN[1]]):.3f}"
              f" | 검증 Sharpe {metrics.sharpe(gross.loc[config.VALID[0]:config.VALID[1]]):.3f}")
        print(f"  검증 Rank IC {result['ic']} | 하루 회전율 {result['turnover']}")
        if train["sharpe"] > 3 or valid["sharpe"] > 3:
            print("  ⚠️ Sharpe 3 초과: 기뻐하기 전에 shift·수정주가·테스트 구간 누출부터 확인하세요.")

    if log:
        path = config.ROOT / "experiments" / "log.csv"
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=list(result)).writerow(result)

    result["daily_returns"] = net                           # 그래프용 (로그에는 안 씀)
    return result
