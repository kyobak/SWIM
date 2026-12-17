"""그래프 ① 누적 수익: LightGBM 입력 알파 5개와 최종 전략(동일가중 결합), 베이스라인 비교.

- 모든 알파는 같은 조건: 월 1회(rebalance=21) · band 0.2 · 비용 0.20%, 연구 구간(2015~2023)만 사용
- 알파 5개는 수식 그대로의 단독 성적, 최종 전략은 final_test.py에 동결된 5개 순위 단순 평균(굵은 선)
- 베이스라인(회색 점선): KOSPI 사서 들고 있기, 유니버스(매달 시가총액 상위 300, 코스닥 대형주 포함) 동일가중
- 테스트 구간(2024~) 성적은 그래프 ⑩(fig_final_test.py)에서 test_result.json 숫자로 따로 보여 준다

프로젝트 루트에서 실행: python -m experiments.fig_cumulative
결과: experiments/figures/cumulative.png
"""

from src import config
from src.backtest import _research_data, backtest
from src.baseline import equal_weight_universe, kospi_buy_hold
from src.plots import plot_cumulative

from experiments.figure_inputs import FINAL_NAME, final_combo, inputs, research_data

SETTINGS = {"rebalance": 21, "band": 0.2, "cost": config.COST}


def main() -> None:
    _, ret, mask = _research_data()
    data = research_data()
    daily = {name: backtest(a, ret, mask, **SETTINGS)[0] for name, a in inputs(data).items()}
    daily[FINAL_NAME] = backtest(final_combo(data), ret, mask, **SETTINGS)[0]

    baselines = {"KOSPI": kospi_buy_hold(), "유니버스 동일가중 (시총 상위 300, 롱온리)": equal_weight_universe()}
    plot_cumulative(daily, baselines,
                    title="① 누적 수익 · 처음 넣은 1원이 얼마가 됐나",
                    note="연구 구간 2015~2023 · 롱숏 시장중립 · 월 1회 리밸런싱 · 밴드 0.2 · 거래비용 0.20% · "
                         "우선주 제외 전 데이터 · 회색 점선은 사기만 하는(롱온리) 참고선",
                    highlight=[FINAL_NAME], save="cumulative.png")
    print("저장:", config.ROOT / "experiments" / "figures" / "cumulative.png")


if __name__ == "__main__":
    main()
