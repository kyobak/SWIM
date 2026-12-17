"""그래프 ④ RQ3: 동일가중 결합 vs LightGBM (지수님 PR #28 결과로 그린다).

- 비교 기간: 검증 구간 2022~2023 (LightGBM은 2021년까지의 정답으로만 학습)
- 세 방법 모두 같은 입력 5개 · 같은 거래 조건(월 1회 · band 0.2 · 비용 0.20%) · 같은 공통 종목
  ① 동일가중: 5개 순위의 단순 평균
  ② LightGBM (원수익률 정답): 다음 21일 수익률 자체를 맞히도록 학습
  ③ LightGBM (순위 정답): 다음 21일 수익률의 '그날 순위'를 맞히도록 학습
- 숫자는 experiments/results/jisu/lightgbm/ 의 결과 파일을 그대로 읽는다 (다시 학습하지 않는다)

결과
  experiments/results/rq3/summary.csv
  experiments/figures/rq3_compare.png, rq3_importance.png

프로젝트 루트에서 실행: python -m experiments.rq3_compare
"""

import pandas as pd

from src import config, plots

SRC = config.ROOT / "experiments" / "results" / "jisu" / "lightgbm"
OUT = config.ROOT / "experiments" / "results" / "rq3"
LABELS = {"equal_weight_score": "동일가중 결합",
          "lgbm_return_score": "LightGBM (원수익률 정답)",
          "lgbm_rank_score": "LightGBM (순위 정답)"}
MODEL_LABELS = {"lgbm_return": "LightGBM (원수익률 정답)", "lgbm_rank": "LightGBM (순위 정답)"}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = pd.read_csv(SRC / "validation_daily_returns.csv", index_col="date", parse_dates=True,
                        encoding="utf-8-sig")
    stats = pd.read_csv(SRC / "validation_backtest.csv", index_col="strategy", encoding="utf-8-sig")
    ic = pd.read_csv(SRC / "validation_ic21.csv", index_col="score", encoding="utf-8-sig")["valid_ic21"]
    stats["ic21"] = ic
    return daily, stats


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    daily, stats = load()
    summary = stats.rename(index=LABELS)[["ic21", "valid_sharpe", "valid_annual_return", "valid_mdd", "valid_turnover"]]
    summary.round(4).to_csv(OUT / "summary.csv", encoding="utf-8-sig")

    lines = {f"{LABELS[c]}  (IC {stats.loc[c, 'ic21']:+.3f}, Sharpe {stats.loc[c, 'valid_sharpe']:+.2f})": daily[c]
             for c in LABELS}
    plots.plot_cumulative(lines, title="④ RQ3 · 동일가중 vs LightGBM · 검증 구간 2022~2023 (월 1회 · band 0.2 · 비용 0.20%)",
                          log_scale=False, shade_valid=False, highlight=[next(iter(lines))], save="rq3_compare.png")

    imp = pd.read_csv(SRC / "feature_importance.csv", encoding="utf-8-sig")
    share = imp.pivot(index="feature", columns="model", values="gain_share").rename(columns=MODEL_LABELS)
    plots.plot_importance(share, title="④-2 LightGBM이 많이 기댄 알파 (중요도 = 오차를 줄인 몫)", save="rq3_importance.png")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
