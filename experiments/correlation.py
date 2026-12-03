"""장기 신호 상관관계 표와 LightGBM 입력 알파 선정 (6주차, RQ3 준비).

실행: python -m experiments.correlation
결과: experiments/figures/corr_heatmap.png, experiments/results/correlation/*.csv

선정 규칙 (결과를 보기 전에 정한 규칙, 학습 구간 2015~2021만 사용)
1. 후보: 팀이 기록한 장기 신호를 같은 조건(월 1회 · band 0.2 · 비용 0.20%)으로 다시 계산한다.
2. 정보량: 학습 구간 21일 Rank IC(오늘 점수 순위 vs 다음 21거래일 수익률 순위)의
   절댓값이 큰 순서로 줄 세운다. 정답 기간(21거래일)까지 학습 구간 안에 있는 날짜만 쓴다.
   월 1회 리밸런싱이므로 '다음 날'이 아니라 '다음 한 달'을 맞히는지 본다.
   (LightGBM은 방향을 스스로 배우므로, 단독 성과의 부호보다 '예측 정보가 있는가'를 본다)
3. 다양성: 이미 고른 알파들과 학습 구간 하루 수익률 상관의 절댓값이 0.7 미만일 때만 추가한다.
4. 최대 5개까지 고른다.
검증 구간(2022~2023)과 워크포워드 결과는 고르는 데 쓰지 않고 참고로만 표에 적는다.
"""
import pandas as pd

from src import config, metrics, plots
from src.backtest import _research_data, backtest
from src.ml_dataset import make_forward_target
from src.operators import group_neutralize, rank, ts_corr, ts_mean, ts_std
from src.validation import walk_forward

SETTINGS = {"rebalance": 21, "band": 0.2, "cost": config.COST}
THRESHOLD = 0.7
MAX_PICK = 5
HORIZON = 21
OUT = config.ROOT / "experiments" / "results" / "correlation"


def candidates() -> dict:
    """{이름: 알파 점수표}. 이름 앞 ID는 log.csv의 실험 ID(같은 수식)."""
    close, ret, _ = _research_data()
    volume = config.load("volume")
    mktcap = config.load("mktcap")
    pbr = config.load("pbr")
    sector = config.load("sector")

    return {
        "A207 저PBR(20일 평균)": ts_mean(rank(-pbr.where(pbr > 0)), 20),
        "A211 저변동성 60일": rank(-ts_std(ret, 60)),
        "A213 저변동성 252일": rank(-ts_std(ret, 252)),
        "A302 모멘텀 12-1": rank(close.shift(21) / close.shift(252) - 1),
        "A306 저회전율 60일": rank(-ts_mean(volume * close / mktcap, 60)),
        "A308 아미후드 60일": rank(ts_mean(ret.abs() / (close * volume), 60)),
        "A310 고거래량 프리미엄": rank(ts_mean(volume, 21) / ts_mean(volume, 252)),
        "A104 수익률·거래량 상관": ts_corr(ret, volume / ts_mean(volume, 20), 60),
        "A102 거래량·가격 괴리": -ts_corr(rank(volume), rank(close), 10),
        "A304 업종 중립 5일 반전": rank(group_neutralize(-(close / close.shift(5) - 1), sector)),
    }


def ic_forward(alpha, fwd, mask) -> pd.Series:
    """날짜별 Rank IC: 오늘 알파 순위와 '다음 HORIZON일' 수익률 순위의 상관.

    알파와 미래 수익률이 '둘 다 있는' 종목만 먼저 고른 뒤 순위를 매긴다.
    (한쪽만 있는 종목이 순위에 끼면 다른 쪽 순위가 어긋나기 때문)
    """
    alpha = alpha.reindex_like(mask)
    valid = mask & alpha.notna() & fwd.notna()
    a = alpha.where(valid).rank(axis=1)
    r = fwd.where(valid).rank(axis=1)
    return a.corrwith(r, axis=1).dropna()


def train_ic_dates(index: pd.DatetimeIndex, horizon=HORIZON) -> pd.DatetimeIndex:
    """학습 구간 IC에 쓸 날짜: 신호 날짜와 '정답 종료일'(horizon 거래일 뒤)이 모두 학습 구간 안.

    2021년 말 신호의 정답에 2022년(검증 구간) 수익률이 섞이지 않게 한다.
    """
    label_end = pd.Series(index, index=index).shift(-horizon)
    start, end = pd.Timestamp(config.TRAIN[0]), pd.Timestamp(config.TRAIN[1])
    ok = (index >= start) & (index <= end) & (label_end <= end).to_numpy()
    return index[ok]


def evaluate(alphas: dict):
    """알파별 하루 수익률(비용 후)과 요약 표를 만든다."""
    _, ret, mask = _research_data()
    fwd = make_forward_target(ret, HORIZON)
    train_dates = train_ic_dates(ret.index)
    daily, rows = {}, []
    for name, alpha in alphas.items():
        net, _, to = backtest(alpha, ret, mask, **SETTINGS)
        ic = ic_forward(alpha, fwd, mask)
        _, wf, _ = walk_forward(alpha, ret=ret, mask=mask, **SETTINGS)
        daily[name] = net
        rows.append({
            "alpha": name,
            "train_ic21": float(ic.reindex(train_dates).mean()),
            "train_sharpe": metrics.sharpe(net.loc[config.TRAIN[0]:config.TRAIN[1]]),
            "valid_sharpe": metrics.sharpe(net.loc[config.VALID[0]:config.VALID[1]]),
            "wf_sharpe": wf["oos_sharpe"],
            "turnover": float(to.mean()),
        })
    return daily, pd.DataFrame(rows).set_index("alpha")


def select(summary: pd.DataFrame, corr: pd.DataFrame) -> list:
    """학습 |Rank IC| 순서로 보며, 고른 것들과 |상관| < THRESHOLD일 때만 추가한다."""
    picked = []
    for name in summary["train_ic21"].abs().sort_values(ascending=False).index:
        if all(abs(corr.loc[name, p]) < THRESHOLD for p in picked):
            picked.append(name)
        if len(picked) == MAX_PICK:
            break
    return picked


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    daily, summary = evaluate(candidates())
    _, _, corr = plots.plot_corr_heatmap(daily, period=config.TRAIN, threshold=THRESHOLD,
                                         save="corr_heatmap.png")
    picked = select(summary, corr)
    summary["selected"] = summary.index.isin(picked)

    corr.round(3).to_csv(OUT / "corr_train.csv", encoding="utf-8-sig")
    summary.round(4).sort_values("train_ic21", key=abs, ascending=False).to_csv(
        OUT / "summary.csv", encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print(summary.round(3).sort_values("train_ic21", key=abs, ascending=False).to_string())
    print("\n학습 구간 |상관| ≥ 0.7 인 쌍:")
    for i, a in enumerate(corr.index):
        for b in corr.index[i + 1:]:
            if abs(corr.loc[a, b]) >= THRESHOLD:
                print(f"  {a} ↔ {b}: {corr.loc[a, b]:.2f}")
    print("\nLightGBM 입력 후보:", ", ".join(picked))
