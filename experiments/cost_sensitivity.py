"""그래프 ⑤ 거래비용 민감도: 비용 가정을 바꾸면 결론이 바뀌나?

- 전략: LightGBM 입력 알파 5개(단독) + 최종 전략(5개 동일가중 결합, final_test.py와 같은 함수)
- 비용: 0%, 0.05%, 0.10%, 0.15%, 0.20%(팀 기본), 0.25%, 0.30%
- 성적: walk-forward 11개 창의 시험 6개월을 이어 붙인 연수익률 (미리 보지 않은 기간만의 성적)
        범례에는 팀 기본 비용 0.20%일 때의 Sharpe와 t값(= Sharpe × √시험 연수)을 숫자로 적는다
- 조건: 월 1회(rebalance=21) · band 0.2

비용을 바꿔도 사고파는 종목은 같으므로, 비용 0으로 한 번 백테스트한 뒤
'비용 후 수익 = 비용 전 수익 - 회전율 × 비용'으로 계산한다 (backtest.py와 같은 식).
손익분기 비용 = 이어 붙인 시험 기간의 평균 비용 전 수익 ÷ 평균 회전율 (이보다 비싸면 평균 수익이 마이너스).

12.06 테스트 구간 결과는 재원님 최종 실행으로 만든다. 이 스크립트는 연구 구간(2015~2023)만 쓴다.

결과
  experiments/results/cost_sensitivity/return_by_cost.csv, sharpe_by_cost.csv, breakeven.csv
  experiments/figures/cost_sensitivity.png

프로젝트 루트에서 실행: python -m experiments.cost_sensitivity
"""

import pandas as pd

from src import config, metrics, plots
from src.backtest import _research_data, backtest
from src.validation import make_windows

from experiments.figure_inputs import FINAL_NAME, final_combo, inputs, research_data

COSTS = [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003]
REBALANCE, BAND = 21, 0.2
OUT = config.ROOT / "experiments" / "results" / "cost_sensitivity"


def strategies() -> dict:
    """{이름: build(학습 시작, 학습 끝) → 알파 점수표}. 모두 수식형이라 기간과 상관없이 같은 표를 돌려준다."""
    data = research_data()
    targets = {**inputs(data), FINAL_NAME: final_combo(data)}
    return {name: (lambda a: (lambda start, end: a))(a) for name, a in targets.items()}


def oos_gross_turnover(build, windows, band=BAND) -> tuple[pd.Series, pd.Series]:
    """창마다 build로 알파를 만들고 비용 0으로 백테스트해, 시험 기간의 비용 전 수익·회전율을 이어 붙인다."""
    _, ret, mask = _research_data()
    gross, turn, cache = [], [], {}
    for win in windows:
        alpha = build(win["train_start"], win["test_start"] - pd.Timedelta(1, "D"))
        key = id(alpha)
        if key not in cache:                               # 수식형 알파는 한 번만 백테스트
            net0, _, to = backtest(alpha, ret, mask, 0.0, REBALANCE, band)
            cache[key] = (alpha, net0, to)                 # alpha도 보관해 id가 재사용되지 않게 한다
        _, net0, to = cache[key]
        gross.append(net0.loc[win["test_start"]:win["test_end"]])
        turn.append(to.loc[win["test_start"]:win["test_end"]])
    return pd.concat(gross), pd.concat(turn)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    windows = make_windows()
    returns, sharpe, breakeven, labels = {}, {}, {}, {}
    for name, build in strategies().items():
        gross, to = oos_gross_turnover(build, windows)
        returns[name] = [metrics.annual_return(gross - to * c) for c in COSTS]
        sharpe[name] = [metrics.sharpe(gross - to * c) for c in COSTS]
        breakeven[name] = float(gross.mean() / to.mean())
        s = metrics.sharpe(gross - to * config.COST)
        t = s * (len(gross) / 252) ** 0.5
        labels[name] = f"{name}  ({config.COST:.2%}: Sharpe {s:+.2f}, t {t:+.2f})"
    index = pd.Index(COSTS, name="cost")
    returns, sharpe = pd.DataFrame(returns, index=index), pd.DataFrame(sharpe, index=index)

    returns.round(5).to_csv(OUT / "return_by_cost.csv", encoding="utf-8-sig")
    sharpe.round(4).to_csv(OUT / "sharpe_by_cost.csv", encoding="utf-8-sig")
    pd.Series(breakeven, name="breakeven_cost").round(5).to_csv(OUT / "breakeven.csv", encoding="utf-8-sig")
    plots.plot_cost_sensitivity(returns.rename(columns=labels),
                                title="⑤ 거래비용 민감도 · 비용 가정을 바꾸면 수익이 어떻게 변하나",
                                note="워크포워드 시험 구간(2018.2~2023.7)을 이어 붙인 연수익률 · 월 1회 · 밴드 0.2 · "
                                     "범례 숫자는 비용 0.20%일 때 Sharpe와 t값(약 2를 통계적 유의성 판단의 참고 기준으로 사용)",
                                save="cost_sensitivity.png")
    print("연수익률(%)"); print((returns * 100).round(2).to_string())
    print("\nSharpe"); print(sharpe.round(2).to_string())
    print("\n손익분기 비용(이보다 비싸면 평균 수익 마이너스):")
    for name, value in breakeven.items():
        print(f"  {name}: {value:.3%}" if value > 0 else f"  {name}: 없음 (비용 0에서도 평균 수익 마이너스)")


if __name__ == "__main__":
    main()
