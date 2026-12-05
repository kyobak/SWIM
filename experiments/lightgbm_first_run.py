"""LightGBM 첫 실행: 원수익률 정답과 순위 정답 비교 준비.

실행: python -m experiments.lightgbm_first_run
학습은 학습 구간만 사용하며, 최종 테스트 데이터는 읽지 않는다.
"""

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src import config


DATA = config.ROOT / "data" / "ml" / "selected5_h21"
OUT = config.ROOT / "experiments" / "results" / "jisu" / "lightgbm"

# 두 모델 모두 동일한 설정. 검증 성과를 보며 설정을 탐색하지 않는다.
PARAMS = {
    "objective": "regression",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 200,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 4,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}


def mean_rank_ic(frame, prediction_column):
    """정답을 알 수 있는 같은 날짜·종목끼리 순위를 비교한다."""
    values = []
    for _, group in frame.groupby("date"):
        pair = group[[prediction_column, "target_return"]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if len(pair) < 3:
            continue

        predicted = pair[prediction_column].rank()
        actual = pair["target_return"].rank()
        if predicted.nunique() < 2 or actual.nunique() < 2:
            continue

        values.append(predicted.corr(actual))

    return float(pd.Series(values, dtype=float).mean())


def main():
    metadata = json.loads(
        (DATA / "metadata.json").read_text(encoding="utf-8")
    )
    features = metadata["features"]

    train = pd.read_parquet(DATA / "train.parquet")
    valid = pd.read_parquet(DATA / "valid.parquet")
    prediction_rows = pd.read_parquet(DATA / "predict_features.parquet")

    if metadata["horizon"] != 21:
        raise ValueError("예측 기간이 21거래일인지 확인하세요.")
    if train["date"].max() > pd.Timestamp(config.TRAIN[1]):
        raise ValueError("학습 신호에 검증 기간이 포함돼 있습니다.")
    if train["label_end"].max() > pd.Timestamp(config.TRAIN[1]):
        raise ValueError("학습 정답에 검증 기간이 포함돼 있습니다.")
    if valid["label_end"].max() > pd.Timestamp(config.VALID[1]):
        raise ValueError("검증 정답이 검증 종료일을 넘습니다.")
    if prediction_rows["date"].max() > pd.Timestamp(config.RESEARCH_END):
        raise ValueError("최종 테스트 구간이 포함돼 있습니다.")

    # 예측할 행은 미래 정답 유무로 걸러내지 않는다.
    # 검증 마지막 21거래일도 입력이 있으면 예측한다.
    prediction_rows = prediction_rows.loc[
        prediction_rows["date"].between(
            pd.Timestamp(config.VALID[0]),
            pd.Timestamp(config.VALID[1]),
        )
    ].copy()

    if prediction_rows.empty:
        raise ValueError("예측할 검증 구간 입력이 없습니다.")

    OUT.mkdir(parents=True, exist_ok=True)
    predictions = prediction_rows[["date", "ticker"]].copy()
    importance_rows = []

    targets = {
        "lgbm_return": "target_return",
        "lgbm_rank": "target_rank",
    }

    for name, target_column in targets.items():
        print(f"\n{name} 학습 시작: {len(train):,}행", flush=True)

        model = LGBMRegressor(**PARAMS)
        model.fit(train[features], train[target_column])

        predictions[name] = model.predict(prediction_rows[features])

        # 두 모델 예측을 같은 날짜별 순위 점수로 변환한다.
        predictions[f"{name}_score"] = predictions.groupby("date")[
            name
        ].rank(method="average", pct=True)

        # 이 모델은 검증용이며 최종 테스트용 모델이 아니다.
        model_path = DATA / f"{name}_validation_model.txt"
        model_path.write_text(
            model.booster_.model_to_string(),
            encoding="utf-8",
        )

        gains = model.booster_.feature_importance(
            importance_type="gain"
        )
        gain_sum = float(gains.sum())
        for feature, gain in zip(features, gains):
            importance_rows.append({
                "model": name,
                "feature": feature,
                "gain": float(gain),
                "gain_share": float(gain / gain_sum) if gain_sum else 0.0,
            })

        print(f"{name} 학습·예측 완료", flush=True)

    # 같은 입력 종목 집합에서 비교할 동일가중 점수도 준비한다.
    predictions["equal_weight_score"] = prediction_rows[
        features
    ].mean(axis=1)

    # IC 계산용으로만 정답과 결합한다.
    # 정답 없는 날짜를 예측 결과 파일에서 삭제하지 않는다.
    evaluation = valid[["date", "ticker", "target_return"]].merge(
        predictions,
        on=["date", "ticker"],
        how="inner",
        validate="one_to_one",
    )

    ic_rows = []
    for column in [
        "equal_weight_score",
        "lgbm_return_score",
        "lgbm_rank_score",
    ]:
        ic = mean_rank_ic(evaluation, column)
        ic_rows.append({"score": column, "valid_ic21": ic})
        print(f"검증 21일 Rank IC | {column}: {ic:.4f}")

    predictions.to_parquet(
        DATA / "validation_predictions.parquet",
        index=False,
    )
    pd.DataFrame(importance_rows).to_csv(
        OUT / "feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(ic_rows).to_csv(
        OUT / "validation_ic21.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUT / "first_run_config.json").write_text(
        json.dumps({
            "features": features,
            "horizon": metadata["horizon"],
            "train_rows": len(train),
            "prediction_rows": len(predictions),
            "train_label_end_max": str(
                train["label_end"].max().date()
            ),
            "params": PARAMS,
            "note": "첫 실행 고정 설정. 최종 모델 아님",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n완료: 검증용 모델 2개, 예측 점수, 중요도 저장")
    print("예측 행 수:", len(predictions))
    print("결과 위치:", OUT)


if __name__ == "__main__":
    main()