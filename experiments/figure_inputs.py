"""그래프 스크립트들이 같이 쓰는 입력: LightGBM 입력 알파 5개와 최종 전략(동일가중 결합).

- 알파 5개: correlation.py(PR #26)가 고른 것. 수식도 같다.
- 최종 전략: final_test.py에 12/5 동결된 equal_weight_combo 그대로 (5개 순위의 단순 평균).
  그래프의 '동일가중 결합'은 모두 이 함수를 불러 쓰므로 최종 테스트와 같은 전략이다.
- 연구 구간(2015~2023)만 쓴다. 테스트 구간 결과는 experiments/results/final/test_result.json의 숫자만 쓴다.
"""

from src import config
from src.backtest import _research_data

from experiments.final_test import _selected_five, equal_weight_combo

NAMES = {
    "A213": "A213 저변동성 252일",
    "A104": "A104 수익률·거래량 상관",
    "A302": "A302 모멘텀 12-1",
    "A102": "A102 거래량·가격 괴리",
    "A304": "A304 업종 중립 5일 반전",
}
FINAL_NAME = "최종 전략: 5개 동일가중 결합"


def research_data() -> dict:
    """final_test.py와 같은 형식의 데이터 묶음 (연구 구간만)."""
    close, ret, _ = _research_data()
    return {"close": close, "ret": ret, "volume": config.load("volume"),
            "mktcap": config.load("mktcap"), "pbr": config.load("pbr"), "sector": config.load("sector")}


def inputs(data: dict = None) -> dict:
    """{이름: 알파 점수표} — LightGBM 입력 5개 (그래프용 이름)."""
    data = data or research_data()
    return {NAMES[k]: a for k, a in _selected_five(data).items()}


def final_combo(data: dict = None):
    """최종 전략 점수표 (final_test.equal_weight_combo와 같은 함수)."""
    return equal_weight_combo(data or research_data())
