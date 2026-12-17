"""그래프 ⑩ 최종 테스트: 동결한 전략을 테스트 구간(2024.1~2026.9)에서 한 번 실행한 결과.

- 숫자는 재원님이 12/5에 한 번 실행해 남긴 experiments/results/final/test_result.json을 그대로 읽는다.
  테스트 구간 데이터를 다시 열지 않는다.
- 왼쪽: 최종 전략 vs 기준선(KOSPI 보유, 유니버스 동일가중) 연수익률
- 오른쪽: 최종 전략을 공매도 전면 금지 기간(2024.1~2025.3)과 해제 후(2025.3~2026.9)로 나눈 Sharpe

프로젝트 루트에서 실행: python -m experiments.fig_final_test
결과: experiments/figures/final_test.png
"""

import json

from src import config, plots

RESULT = config.ROOT / "experiments" / "results" / "final" / "test_result.json"


def main() -> None:
    r = json.loads(RESULT.read_text(encoding="utf-8"))
    plots.plot_test_summary(r, save="final_test.png")
    print("저장:", config.ROOT / "experiments" / "figures" / "final_test.png")


if __name__ == "__main__":
    main()
