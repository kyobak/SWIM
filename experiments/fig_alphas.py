"""그래프 ②와 ⑦: 알파별 성적표와 알파끼리의 상관.

② 학습 vs 검증 vs walk-forward Sharpe 막대 — LightGBM 입력 알파 5개 + 최종 전략(동일가중 결합)
   세 값 모두 같은 조건(월 1회 · band 0.2 · 비용 0.20%)으로 다시 계산한다.
   (log.csv에는 비용 0.25% 시절 기록이 섞여 있어 그대로 비교하면 안 되기 때문)
⑦ 상관 히트맵 — 장기 신호 후보 10개, ★ = LightGBM 입력으로 선정된 5개
   학습 구간 하루 수익률 상관. 굵은 테두리(|상관| ≥ 0.7)가 '왜 빠졌는지'를 보여 준다.

결과
  experiments/results/alphas/sharpe_table.csv, corr_train.csv
  experiments/figures/sharpe_bars.png, corr_heatmap_candidates.png

프로젝트 루트에서 실행: python -m experiments.fig_alphas
"""

import pandas as pd

from src import config, metrics, plots
from src.backtest import _research_data, backtest
from src.validation import walk_forward

from experiments.figure_inputs import FINAL_NAME, final_combo, inputs, research_data
from experiments.correlation import candidates as pool   # ⑦은 PR #26 후보 10개 그대로

SETTINGS = {"rebalance": 21, "band": 0.2, "cost": config.COST}
OUT = config.ROOT / "experiments" / "results" / "alphas"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _, ret, mask = _research_data()

    # ② 선정 5개의 학습 · 검증 · walk-forward Sharpe
    rows = []
    data = research_data()
    targets = {**inputs(data), FINAL_NAME: final_combo(data)}
    for name, alpha in targets.items():
        net = backtest(alpha, ret, mask, **SETTINGS)[0]
        _, summary, _ = walk_forward(alpha, ret=ret, mask=mask, **SETTINGS)
        label = "최종 전략\n5개 동일가중 결합" if name == FINAL_NAME else name.replace(" ", "\n", 1)
        rows.append({"id": label,
                     "train_sharpe": metrics.sharpe(net.loc[config.TRAIN[0]:config.TRAIN[1]]),
                     "valid_sharpe": metrics.sharpe(net.loc[config.VALID[0]:config.VALID[1]]),
                     "wf_sharpe": summary["oos_sharpe"]})
    table = pd.DataFrame(rows)
    table.assign(id=table["id"].str.replace("\n", " ")).round(4).to_csv(
        OUT / "sharpe_table.csv", index=False, encoding="utf-8-sig")
    plots.plot_sharpe_bars(table, title="② 알파별 Sharpe · 어느 기간으로 채점하느냐에 따라 달라진다",
                           note=f"모든 알파를 같은 조건(월 1회 · 밴드 0.2 · 비용 {config.COST:.2%})으로 계산 · "
                                "실험 당시 조건으로 적은 4장 표와 숫자가 다를 수 있음 · 우선주 제외 전 데이터",
                           xlabel="알파 (LightGBM 입력 5개와 최종 전략)",
                           save="sharpe_bars.png")
    print(table.assign(id=table["id"].str.replace("\n", " ")).round(2).to_string(index=False))

    # ⑦ 후보 10개 상관, 선정 5개는 ★
    chosen = set(inputs(data))
    daily = {("★ " if name in chosen else "") + name: backtest(alpha, ret, mask, **SETTINGS)[0]
             for name, alpha in pool().items()}
    _, _, corr = plots.plot_corr_heatmap(
        daily, period=config.TRAIN, threshold=0.7,
        title="⑦ 후보 10개의 수익 상관 (학습 구간) · ★ = LightGBM 입력 5개 · 굵은 테두리: |상관| ≥ 0.7",
        save="corr_heatmap_candidates.png")
    corr.round(3).to_csv(OUT / "corr_train.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
