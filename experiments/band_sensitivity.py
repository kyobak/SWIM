"""그래프 ⑥ 밴드 민감도: 밴드 값을 바꾸면 성적과 회전율이 어떻게 변하나?

- 전략: LightGBM 입력 알파 5개(단독) + 최종 전략(5개 동일가중 결합) (cost_sensitivity.py와 같음)
- 밴드: 0(밴드 없음), 0.1, 0.2(팀 기본, 11/22 회의 결정), 0.3
- 수익: walk-forward 11개 창의 시험 6개월을 이어 붙인 연수익률 (비용 0.20%)
- 회전율: 같은 시험 기간의 하루 평균 회전율 (하루에 비중을 얼마나 갈아치우나)
- 조건: 월 1회(rebalance=21)

밴드 0.2는 이미 정해진 값이다. 이 그림은 '0.2가 운 좋은 값이 아닌가'를 확인하는 용도이며,
결과를 보고 밴드 값을 다시 고르지 않는다.

결과
  experiments/results/band_sensitivity/return_by_band.csv, turnover_by_band.csv
  experiments/figures/band_sensitivity.png

프로젝트 루트에서 실행: python -m experiments.band_sensitivity
"""

import pandas as pd

from src import config, metrics, plots
from src.validation import make_windows

from experiments.cost_sensitivity import oos_gross_turnover, strategies

BANDS = [0, 0.1, 0.2, 0.3]                 # 0 = 밴드 없음 (backtest의 band=None)
OUT = config.ROOT / "experiments" / "results" / "band_sensitivity"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    windows = make_windows()
    sharpe, turnover = {}, {}
    for name, build in strategies().items():
        sharpe[name], turnover[name] = [], []
        for band in BANDS:
            gross, to = oos_gross_turnover(build, windows, band=band or None)
            sharpe[name].append(metrics.annual_return(gross - to * config.COST))
            turnover[name].append(float(to.mean()))
    index = pd.Index(BANDS, name="band")
    sharpe, turnover = pd.DataFrame(sharpe, index=index), pd.DataFrame(turnover, index=index)

    sharpe.round(5).to_csv(OUT / "return_by_band.csv", encoding="utf-8-sig")
    turnover.round(5).to_csv(OUT / "turnover_by_band.csv", encoding="utf-8-sig")
    plots.plot_band_sensitivity(sharpe, turnover,
                                title="⑥ 밴드 민감도 · 거래를 줄이면 수익이 나아지나",
                                note=f"워크포워드 시험 구간(2018.2~2023.7) · 월 1회 리밸런싱 · 비용 {config.COST:.2%} · "
                                     "점선 = 팀 기본값",
                                save="band_sensitivity.png")
    print("walk-forward 연수익률"); print((sharpe * 100).round(2).to_string())
    print("\n하루 회전율"); print(turnover.round(4).to_string())


if __name__ == "__main__":
    main()
