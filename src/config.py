"""프로젝트 공통 설정: 기간 구분과 데이터 읽기.

모든 팀원은 데이터를 pd.read_parquet로 직접 읽지 않고 반드시 load()로 읽는다.
그래야 테스트 구간(2024년 이후)이 자동으로 잘려 실수로 볼 수 없다.
"""
from pathlib import Path

import pandas as pd

# ── 기간 구분 ───────────────────────────────────────────
TRAIN = ("2015-01-01", "2021-12-31")   # 수식을 만들고 고치는 구간
VALID = ("2022-01-01", "2023-12-31")   # 고친 게 진짜 좋아졌는지 확인하는 구간
TEST = ("2024-01-01", "2026-09-30")    # 12/6 실험 동결 후 팀장이 단 한 번만 연다

RESEARCH_END = VALID[1]                # 평소 연구에 쓸 수 있는 마지막 날

# ── 데이터 위치 ─────────────────────────────────────────
# 이 파일 기준으로 경로를 잡아서 어느 폴더에서 실행해도 같은 곳을 찾는다.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"


def load(name: str, allow_test: bool = False) -> pd.DataFrame:
    """data/processed/<name>.parquet 를 읽는다.

    name: "close", "volume", "ret", "pbr", "mktcap", "sector", "mask" 등
    allow_test: True면 테스트 구간까지 포함. 12/6 최종 실행 때 팀장만 사용.
    """
    path = DATA_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} 가 없습니다. git pull 했는지 확인하세요.")

    df = pd.read_parquet(path)

    # 날짜가 행인 표만 자른다. (sector처럼 종목 → 업종 표는 그대로 둔다)
    if isinstance(df.index, pd.DatetimeIndex) and not allow_test:
        df = df.loc[:RESEARCH_END]
    return df


# ── 거래비용 ───────────────────────────────────────────
# 사고판 금액 1원당 비용 (11/22 회의 결정: 0.20% 고정)
# 근거: 수수료 0.015% + 슬리피지 0.05% + 매도 거래세÷2 (학습 약 0.21%, 검증 약 0.17%)
#       증권거래세법 시행령 제5조, 농어촌특별세법 제5조제1항제5호
COST = 0.0020
