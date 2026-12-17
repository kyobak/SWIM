"""6장 그래프: 왜 워크포워드인가 (6-2와 6-3 사이).

질문: 우리 후보 26개 중 1등을 고를 때, 각 검증 방식이 말한 '예상 성적'은 그다음 해 실제 성적과 얼마나 가까웠나?
  - 2021·2022·2023년을 차례로 '미래'로 두고, 그 해 전 데이터만 써서 고른다.
  - 단순 분할: 미래 바로 전 2년을 검증 기간으로 써서 26개 중 검증 1등을 고르고, 그 검증 성적을 예상 성적으로 말한다.
  - 워크포워드: 미래 전까지의 시험 6개월마다 '직전 3년 1등 고르기'를 반복하고,
    이 방식이 시험 구간에서 실제로 낸 성적을 이어 붙여 예상 성적으로 말한다.
    미래에 쓸 알파는 직전 3년 1등이다.
  - 후보는 26개 전부(무작위 뽑기 없음), 모두 월 1회 · 밴드 0.2 · 비용 0.20%.
계산은 rq2_selection.prediction_check를 그대로 쓴다. 테스트 구간(2024~)은 쓰지 않는다.
"""
from src import config, plots
from experiments import rq2_selection as rq2

OUT = config.ROOT / "experiments" / "results" / "rq2"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    alphas = rq2.pool()
    table = rq2.prediction_check(alphas, sizes=(len(alphas),))
    table["method"] = table["method"].replace({"walk-forward": "워크포워드"})
    table = table[["method", "year", "reported", "realized", "error"]]
    table.round(4).to_csv(OUT / "wf_reason.csv", index=False, encoding="utf-8-sig")
    plots.plot_forecast_gap(
        table, title="왜 워크포워드인가 · 고를 때 말한 성적이 실제와 얼마나 가까웠나",
        note=f"후보 {len(alphas)}개 전부에서 1등 고르기 · 2021·2022·2023년을 차례로 '미래'로 두고 그 전 데이터만 사용 · "
             "모두 월 1회 · 밴드 0.2 · 비용 0.20%로 계산",
        save="wf_reason.png")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
