"""그래프 ③ RQ2, ⑧ 선택 편향: 후보 중 1등을 고를 때 생기는 착각. (미래 예측 비교는 fig_wf_reason.py)

질문: 같은 후보 알파들 중에서 '1등'을 골라 보고하면,
      단순 분할(학습 2015~2021 / 검증 2022~2023을 한 번만 나눔)과
      walk-forward(3년 학습 → 6개월 시험을 11번 반복)의 결론이 얼마나 다른가?

방법 (결과를 보기 전에 정한 규칙)
  1. 후보 풀: 팀이 실제로 시험한 실험 39개(log.csv)를 수식 기준으로 묶은 26개.
     모두 같은 조건(월 1회 · 밴드 0.2 · 비용 0.20%)으로 다시 계산한다. ※ 결과를 보고 후보를 빼거나 더하지 않는다.
  2. 풀에서 후보 N개를 무작위로 뽑는다 (N마다 300번, N = 풀 전체면 1번).
  3. 단순 분할: 뽑힌 후보 중 '검증 구간 Sharpe 1등'을 채택 → 그 검증 Sharpe가 보고되는 성적
     walk-forward: 창마다 '학습 3년 Sharpe 1등'을 골라 다음 6개월에 씀 → 이어 붙인 Sharpe
  4. 거래 설정 3가지로 각각 반복한다: ① 월 1회만 ② 밴드 0.2만(매일 확인) ③ 월 1회 + 밴드 0.2
     비용은 모두 0.20%.

⑧ 선택 편향 (같은 후보 풀, 같은 무작위 뽑기 방식)
  선택 편향: 여러 후보 중 성적 1등을 고르는 것만으로, 우연히 운이 좋았던 후보가 뽑혀 성적이 부풀어 보이는 현상
  단순 분할: 뽑힌 후보 중 '학습 7년 Sharpe 1등' → 고를 때 본 학습 Sharpe vs 그 알파의 검증 2년 Sharpe
  walk-forward: 창마다 '학습 3년 Sharpe 1등' → 고를 때 본 학습 Sharpe(창 평균) vs 시험 6개월 이어 붙인 Sharpe
  거래 설정은 팀 기본(월 1회 + 밴드 0.2)

미래 예측 비교(prediction_check 함수)는 보고서 6-3 그래프를 그리는 fig_wf_reason.py가 가져다 쓴다.

결과
  experiments/results/rq2/split_vs_wf_{설정}.csv, selection_bias_split.csv, selection_bias_wf.csv
  experiments/figures/rq2_{번호}_{설정}.png   (본문: rq2_3_monthly_band, 부록: 나머지 2장)
  experiments/figures/selection_bias.png

프로젝트 루트에서 실행: python -m experiments.rq2_selection
"""

import numpy as np
import pandas as pd

from src import config, metrics, plots
from src.backtest import _research_data, backtest
from src.operators import group_neutralize, rank, ts_corr, ts_decay_linear, ts_delta, ts_mean, ts_std
from src.validation import make_windows

SETTINGS = {                                   # 이름: (rebalance, band, 그래프 제목)
    "monthly": (21, None, "월 1회 리밸런싱만 (밴드 없음)"),
    "band": (1, 0.2, "밴드 0.2만 (매일 확인)"),
    "monthly_band": (21, 0.2, "월 1회 리밸런싱 + 밴드 0.2"),
}
REPS = 300
SEED = 2026
OUT = config.ROOT / "experiments" / "results" / "rq2"


def pool() -> dict:
    """후보 풀: experiments/log.csv의 실험 39개를 수식 기준으로 묶은 26개 {이름: 알파 점수표}.

    수식은 같고 거래 설정(리밸런싱 주기·밴드·비용)만 다른 실험은 같은 조건으로 다시 계산하면
    완전히 같은 알파가 되므로 하나로 센다 (예: A204·A206·A208 → 저PBR 기본형 하나).
    이름 앞 ID는 그 수식을 처음 기록한 실험 ID. 결과를 보고 후보를 빼거나 더하지 않는다.
    """
    from experiments.low_vol_pbr_comparison import remove_pbr_exposure

    close, ret, mask = _research_data()
    volume = config.load("volume")
    mktcap = config.load("mktcap")
    pbr = config.load("pbr")
    sector = config.load("sector")
    groups = sector.iloc[-1] if isinstance(sector, pd.DataFrame) else sector   # A106과 같은 업종 처리

    pbr_score = ts_mean(rank(-pbr.where(pbr > 0)), 20)                       # A207 (저PBR 20일 평균)
    vol60 = rank(-ts_std(ret, 60))
    corr60 = ts_corr(ret, volume / ts_mean(volume, 20), 60)                  # A104
    reversal5 = -(close / close.shift(5) - 1)
    return {
        # 단기 반전 (5)
        "A001 5일 가격 차이 반전": rank(-ts_delta(close, 5)),
        "A002 A001 10일 평활화": ts_decay_linear(rank(-ts_delta(close, 5)), 10),
        "A201 5일 수익률 반전": rank(reversal5),
        "A202 10일 수익률 반전": rank(-(close / close.shift(10) - 1)),
        "A304 업종 중립 5일 반전": rank(group_neutralize(reversal5, sector)),
        # 거래량·가격 관계 (3)
        "A102 거래량·가격 괴리": -ts_corr(rank(volume), rank(close), 10),
        "A104 수익률·거래량 상관": corr60,
        "A106 A104 업종 중립": group_neutralize(corr60.where(mask), groups),
        # 모멘텀 (1)
        "A302 모멘텀 12-1": rank(close.shift(21) / close.shift(252) - 1),
        # 유동성 (3)
        "A306 저회전율 60일": rank(-ts_mean(volume * close / mktcap, 60)),
        "A308 아미후드 60일": rank(ts_mean(ret.abs() / (close * volume), 60)),
        "A310 고거래량 프리미엄": rank(ts_mean(volume, 21) / ts_mean(volume, 252)),
        # 저PBR (2)
        "A204 저PBR 기본형": rank(-pbr.where(pbr > 0)),
        "A207 저PBR 20일 평균": pbr_score,
        # 저변동성 (4)
        "A210 저변동성 20일": rank(-ts_std(ret, 20)),
        "A211 저변동성 60일": vol60,
        "A212 저변동성 120일": rank(-ts_std(ret, 120)),
        "A213 저변동성 252일": rank(-ts_std(ret, 252)),
        # 저변동성에서 저PBR 성분 제거 (8)
        "A214 저변동성 20일 − 저PBR 100%": remove_pbr_exposure(rank(-ts_std(ret, 20)), pbr_score, 1.0),
        "A215 저변동성 60일 − 저PBR 100%": remove_pbr_exposure(vol60, pbr_score, 1.0),
        "A216 저변동성 120일 − 저PBR 100%": remove_pbr_exposure(rank(-ts_std(ret, 120)), pbr_score, 1.0),
        "A217 저변동성 60일 − 저PBR 50%": remove_pbr_exposure(vol60, pbr_score, 0.5),
        "A218 저변동성 60일 − 저PBR 75%": remove_pbr_exposure(vol60, pbr_score, 0.75),
        "A219 저변동성 60일 − 저PBR 85%": remove_pbr_exposure(vol60, pbr_score, 0.85),
        "A220 20일 평균 후 저PBR 85% 제거": remove_pbr_exposure(ts_mean(vol60, 20), pbr_score, 0.85),
        "A221 저PBR 85% 제거 후 20일 평균": ts_mean(remove_pbr_exposure(vol60, pbr_score, 0.85), 20),
    }


def selection_table(alphas: dict, rebalance: int, band, cost=config.COST,
                    reps=REPS, seed=SEED) -> pd.DataFrame:
    """후보 수 N별로 '단순 분할 1등의 검증 Sharpe'와 'walk-forward 1등 고르기 Sharpe'를 구한다."""
    _, ret, mask = _research_data()
    windows = make_windows()
    names = list(alphas)
    nets = [backtest(alphas[n], ret, mask, cost, rebalance, band)[0] for n in names]

    valid = np.array([metrics.sharpe(n.loc[config.VALID[0]:config.VALID[1]]) for n in nets])
    train = np.array([[metrics.sharpe(n.loc[w["train_start"]:w["test_start"] - pd.Timedelta(1, "D")])
                       for w in windows] for n in nets])
    tests = [[n.loc[w["test_start"]:w["test_end"]] for w in windows] for n in nets]

    rng = np.random.default_rng(seed)
    rows = []
    for size in sorted({1, 2, 3, 4, 6, 8, 10, len(names)} & set(range(1, len(names) + 1))):
        split, wf = [], []
        for _ in range(1 if size == len(names) else reps):
            idx = rng.choice(len(names), size, replace=False)
            split.append(valid[idx][np.nanargmax(valid[idx])])
            picks = idx[np.nanargmax(np.where(np.isnan(train[idx]), -np.inf, train[idx]), axis=0)]
            wf.append(metrics.sharpe(pd.concat([tests[p][j] for j, p in enumerate(picks)])))
        rows.append({"n": size, "split_best": np.mean(split), "wf_best": np.mean(wf),
                     "wf_p10": np.percentile(wf, 10), "wf_p90": np.percentile(wf, 90)})
    return pd.DataFrame(rows)


def selection_bias_tables(alphas: dict, rebalance=21, band=0.2, cost=config.COST,
                   reps=REPS, seed=SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """⑧ 후보 수 N별로 '학습 1등의 학습 Sharpe(고를 때 본 성적)'와 '고른 뒤 실제 성적'."""
    _, ret, mask = _research_data()
    windows = make_windows()
    names = list(alphas)
    nets = [backtest(alphas[n], ret, mask, cost, rebalance, band)[0] for n in names]

    train7 = np.array([metrics.sharpe(n.loc[config.TRAIN[0]:config.TRAIN[1]]) for n in nets])
    valid = np.array([metrics.sharpe(n.loc[config.VALID[0]:config.VALID[1]]) for n in nets])
    train3 = np.array([[metrics.sharpe(n.loc[w["train_start"]:w["test_start"] - pd.Timedelta(1, "D")])
                        for w in windows] for n in nets])
    train3 = np.where(np.isnan(train3), -np.inf, train3)
    tests = [[n.loc[w["test_start"]:w["test_end"]] for w in windows] for n in nets]

    rng = np.random.default_rng(seed)
    split_rows, wf_rows = [], []
    for size in range(1, len(names) + 1):
        sp, sa, wp, wa = [], [], [], []
        for _ in range(1 if size == len(names) else reps):
            idx = rng.choice(len(names), size, replace=False)
            best = idx[np.nanargmax(train7[idx])]
            sp.append(train7[best]); sa.append(valid[best])
            picks = idx[np.argmax(train3[idx], axis=0)]
            wp.append(np.mean([train3[p, j] for j, p in enumerate(picks)]))
            wa.append(metrics.sharpe(pd.concat([tests[p][j] for j, p in enumerate(picks)])))
        split_rows.append({"n": size, "picked": np.mean(sp), "after": np.mean(sa)})
        wf_rows.append({"n": size, "picked": np.mean(wp), "after": np.mean(wa)})
    return pd.DataFrame(split_rows), pd.DataFrame(wf_rows)


def prediction_check(alphas: dict, years=(2021, 2022, 2023), sizes=(3, 5, 10), rebalance=21, band=0.2,
                     cost=config.COST, reps=REPS, seed=SEED) -> pd.DataFrame:
    """⑨ 두 검증 방식이 보고한 성적과 '그다음 해' 실제 성적 (뽑기 1번 = 한 줄)."""
    _, ret, mask = _research_data()
    names = list(alphas)
    nets = [backtest(alphas[n], ret, mask, cost, rebalance, band)[0] for n in names]

    def sharpe(net, start, end):
        return metrics.sharpe(net.loc[start:end])

    rng = np.random.default_rng(seed)
    rows = []
    for year in years:
        future = (f"{year}-01-01", f"{year}-12-31")
        valid = np.array([sharpe(n, f"{year - 2}-01-01", f"{year - 1}-12-31") for n in nets])
        windows = [w for w in make_windows() if w["test_end"] < pd.Timestamp(future[0])]
        train = np.array([[sharpe(n, w["train_start"], w["test_start"] - pd.Timedelta(1, "D")) for w in windows]
                          for n in nets])
        train = np.where(np.isnan(train), -np.inf, train)
        last3 = np.array([sharpe(n, f"{year - 3}-01-01", f"{year - 1}-12-31") for n in nets])
        realized = np.array([sharpe(n, *future) for n in nets])
        for size in sizes:
            for _ in range(1 if size == len(names) else reps):
                idx = rng.choice(len(names), size, replace=False)
                split_pick = idx[np.nanargmax(valid[idx])]
                picks = idx[np.argmax(train[idx], axis=0)]
                wf_reported = metrics.sharpe(pd.concat(
                    [nets[p].loc[w["test_start"]:w["test_end"]] for p, w in zip(picks, windows)]))
                wf_pick = idx[np.nanargmax(last3[idx])]
                rows.append({"year": year, "n": size, "method": "단순 분할",
                             "reported": valid[split_pick], "realized": realized[split_pick]})
                rows.append({"year": year, "n": size, "method": "walk-forward",
                             "reported": wf_reported, "realized": realized[wf_pick]})
    out = pd.DataFrame(rows)
    out["error"] = out["reported"] - out["realized"]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    alphas = pool()
    for i, (tag, (rebalance, band, name)) in enumerate(SETTINGS.items(), start=1):
        table = selection_table(alphas, rebalance, band)
        table.round(4).to_csv(OUT / f"split_vs_wf_{tag}.csv", index=False, encoding="utf-8-sig")
        plots.plot_split_vs_wf(table, title=f"③ RQ2 · 설정 {i}/3 {name} · 후보 풀 {len(alphas)}개",
                               save=f"rq2_{i}_{tag}.png")
        print(f"\n[{name}]")
        print(table.round(2).to_string(index=False))

    split, wf = selection_bias_tables(alphas)
    split.round(4).to_csv(OUT / "selection_bias_split.csv", index=False, encoding="utf-8-sig")
    wf.round(4).to_csv(OUT / "selection_bias_wf.csv", index=False, encoding="utf-8-sig")
    plots.plot_selection_bias(split, wf, title="⑧ 선택 편향 · 후보가 많을수록 1등의 성적이 부풀어 보인다",
                             note=f"후보 {len(alphas)}개(실험 39개를 수식 기준으로 묶음) · 무작위로 N개를 뽑아 학습 성적 1등 고르기를 "
                                  f"{REPS}번 반복한 평균 · 모두 월 1회 · 밴드 0.2 · 비용 0.20%로 계산",
                             save="selection_bias.png")
    print("\n[선택 편향 · 단순 분할]"); print(split.round(2).to_string(index=False))
    print("\n[선택 편향 · walk-forward]"); print(wf.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
