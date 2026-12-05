"""확정 알파 5개의 ML 학습·검증 입력 데이터를 생성한다.

실행: python -m experiments.prepare_ml_data
2024년 이후 데이터는 읽지 않는다. 모델 학습·실험 로그 기록은 하지 않는다.
"""

import json

import pandas as pd

from experiments.correlation import candidates
from src import config
from src.backtest import EXCLUDE, _research_data
from src.ml_dataset import build_dataset, split_period
from src.operators import rank


FEATURES = ["A213", "A104", "A302", "A102", "A304"]
HORIZON = 21
OUT = config.ROOT / "data" / "ml" / "selected5_h21"


def add_rank_target(frame):
    """사용 가능한 같은 날짜의 정답끼리 순위를 계산한다."""
    frame = frame.copy()
    frame["target_rank"] = frame.groupby("date")[
        "target_return"
    ].rank(method="average", pct=True)
    return frame


def main():
    _, ret, mask = _research_data()

    # 확정된 팀 수식을 재사용한다. 상관 분석·재선정은 실행하지 않는다.
    available = {
        name.split()[0]: score
        for name, score in candidates().items()
    }
    missing = set(FEATURES) - set(available)
    if missing:
        raise ValueError(f"확정 알파를 찾을 수 없습니다: {sorted(missing)}")

    # 동일가중 결합 코드와 같이 각 알파를 날짜별 순위 점수로 변환한다.
    # 순위를 계산한 뒤 build_dataset에서 당일 투자 대상을 선택한다.
    alphas = {
        name: rank(available[name]).reindex_like(ret)
        for name in FEATURES
    }

    frame = build_dataset(
        alphas=alphas,
        returns=ret,
        mask=mask,
        horizon=HORIZON,
        research_end=config.RESEARCH_END,
        exclude=EXCLUDE,
    )

    # 첫 비교는 5개 입력이 모두 있는 동일 표본으로 진행한다.
    # 결측을 0이나 미래 값으로 채우지 않는다.
    complete = frame.dropna(subset=FEATURES).copy()

    # 예측용 행은 미래 정답 유무로 선택하지 않는다.
    # 마지막 21거래일도 입력이 있으면 예측할 수 있어야 한다.
    predict_features = complete[["date", "ticker", *FEATURES]].copy()

    # 학습·검증에는 기간 안에서 정답까지 알 수 있는 행만 포함한다.
    train = split_period(complete, *config.TRAIN)
    valid = split_period(complete, *config.VALID)
    train = add_rank_target(train)
    valid = add_rank_target(valid)

    if train.empty or valid.empty:
        raise ValueError("학습 또는 검증 데이터가 비어 있습니다.")
    if train["label_end"].max() >= valid["date"].min():
        raise ValueError("학습 정답 기간이 검증 기간과 겹칩니다.")

    for name, part in [("train", train), ("valid", valid)]:
        if part.duplicated(["date", "ticker"]).any():
            raise ValueError(f"{name}에 날짜·종목 중복이 있습니다.")
        if part[FEATURES + ["target_return", "target_rank"]].isna().any().any():
            raise ValueError(f"{name}에 필요한 값이 누락됐습니다.")

    metadata = {
        "features": FEATURES,
        "horizon": HORIZON,
        "feature_transform": "팀 수식 계산 후 날짜별 백분위 순위",
        "target_columns": ["target_return", "target_rank"],
        "target_definition": "다음 1~21거래일 복리수익률 및 날짜별 순위",
        "excluded_from_model_inputs": [
            "date", "ticker", "target_return", "target_rank", "label_end"
        ],
        "exclude": EXCLUDE,
        "feature_missing_policy": "5개 입력이 모두 있는 행 사용",
        "eligible_rows": len(frame),
        "rows_with_complete_features": len(complete),
        "train_rows": len(train),
        "valid_rows": len(valid),
        "prediction_rows": len(predict_features),
        "research_end": config.RESEARCH_END,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    train.to_parquet(OUT / "train.parquet", index=False)
    valid.to_parquet(OUT / "valid.parquet", index=False)
    predict_features.to_parquet(
        OUT / "predict_features.parquet", index=False
    )
    (OUT / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("입력 알파:", FEATURES)
    print("예측 기간:", HORIZON, "거래일")
    print("투자 대상 행 수:", len(frame))
    print("입력 결측으로 제외한 행 수:", len(frame) - len(complete))

    for name, part in [("학습", train), ("검증", valid)]:
        print(
            f"{name}: {len(part):,}행 | "
            f"신호 날짜 {part['date'].min().date()} ~ "
            f"{part['date'].max().date()} | "
            f"정답 종료일 최대 {part['label_end'].max().date()}"
        )

    print("\n학습 데이터 예시:")
    print(train.head(3).to_string(index=False))
    print("\n저장 위치:", OUT)


if __name__ == "__main__":
    main()