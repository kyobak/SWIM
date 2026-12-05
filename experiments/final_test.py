"""최종 테스트: 12/6 동결한 전략을 테스트 구간(2024.1~2026.9)에서 '단 한 번' 실행한다.

왜 이렇게 하나
- 테스트 구간은 지금까지 아무도 보지 않은 '미래' 역할이다. 결과를 보고 전략을 고치면 그 순간
  테스트 구간도 학습에 쓴 셈이 되어 성적을 믿을 수 없게 된다. 그래서 한 번만 열고, 결과는 그대로 쓴다.

사용법 (팀장만)
1. 12/5 회의에서 최종 전략이 정해지면 아래 FROZEN을 채우고 커밋한다.
2. 리허설:  python -m experiments.final_test
   → 테스트 구간을 열지 않고 검증 구간(2022~2023)으로 같은 과정을 돌려 코드가 도는지만 확인한다.
3. 실행(12/6, 한 번만):  python -m experiments.final_test --open-test
   → 결과를 experiments/results/final/test_result.json 에 남긴다. 이 파일이 있으면 다시 실행되지 않는다.

안전장치
- FROZEN이 비어 있으면 실행하지 않는다.
- 커밋하지 않은 변경이 있으면 실행하지 않는다 (결과가 어느 코드에서 나왔는지 남기기 위해).
- 결과 파일이 이미 있으면 실행하지 않는다 (재실행 금지).
"""
import argparse
import json
import subprocess
from datetime import datetime

import pandas as pd

from src import config, metrics
from src.backtest import backtest, build_mask
from src.operators import group_neutralize, rank, ts_corr, ts_mean, ts_std

OUT = config.ROOT / "experiments" / "results" / "final" / "test_result.json"

# 공매도 전면 금지 기간 중 테스트 구간에 걸친 부분 (금융위원회, 2023.11.6 ~ 2025.3.30)
SHORT_BAN = ("2024-01-01", "2025-03-30")


# ── 전략 후보 ─────────────────────────────────────────────
# 각 함수는 data(dict: close, ret, volume, mktcap, pbr, sector)를 받아 알파 점수표를 돌려준다.
# 수식은 experiments/correlation.py와 같다. 날마다 '그날까지의 데이터'만 쓰는 수식들이다.

def _selected_five(d) -> dict:
    close, ret, volume, sector = d["close"], d["ret"], d["volume"], d["sector"]
    return {
        "A213": rank(-ts_std(ret, 252)),
        "A104": ts_corr(ret, volume / ts_mean(volume, 20), 60),
        "A302": rank(close.shift(21) / close.shift(252) - 1),
        "A304": rank(group_neutralize(-(close / close.shift(5) - 1), sector)),
        "A102": -ts_corr(rank(volume), rank(close), 10),
    }


def equal_weight_combo(d):
    """선정 5개 알파의 순위를 단순 평균 (RQ3의 비교 기준: 동일가중 결합)."""
    ranks = [rank(a) for a in _selected_five(d).values()]
    return sum(ranks) / len(ranks)


def low_vol_252(d):
    """단일 알파: A213 저변동성 252일."""
    return rank(-ts_std(d["ret"], 252))


STRATEGIES = {
    "equal_weight_combo": equal_weight_combo,
    "low_vol_252": low_vol_252,
    # "lightgbm": 지수 님 모델이 확정되면 여기에 추가 (학습은 2015~2023, 예측만 테스트 구간)
}

# ── 12/5 회의 후 채운다 ─────────────────────────────────────
FROZEN = {"strategy": "equal_weight_combo", "rebalance": 21, "band": 0.2, "cost": 0.0020,
          "decided": "2026-12-03 회의 기준 적용 (LightGBM이 검증에서 동일가중 미달, PR #28)"}
# 예) FROZEN = {"strategy": "equal_weight_combo", "rebalance": 21, "band": 0.2, "cost": 0.0020,
#              "decided": "2026-12-05 회의"}


def load_data(allow_test: bool) -> dict:
    names = ["close", "ret", "volume", "mktcap", "pbr", "sector"]
    return {n: config.load(n, allow_test=allow_test) for n in names}


def summarize(daily: pd.Series, start, end) -> dict:
    part = daily.loc[start:end]
    return {
        "sharpe": round(metrics.sharpe(part), 3),
        "annual_return": round(metrics.annual_return(part), 4),
        "mdd": round(metrics.mdd(part), 4),
        "days": int(len(part)),
    }


def git_state() -> tuple[str, bool]:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=config.ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, cwd=config.ROOT).stdout.strip()
    return commit, bool(dirty)


def run(frozen: dict, open_test: bool) -> dict:
    data = load_data(allow_test=open_test)
    with open(config.DATA_DIR / "universe.json", encoding="utf-8") as f:
        universe = json.load(f)
    mask = build_mask(data["close"], universe)
    ret = data["ret"]

    alpha = STRATEGIES[frozen["strategy"]](data)
    net, _, to = backtest(alpha, ret, mask, frozen["cost"], frozen["rebalance"], frozen["band"])

    # 기준선: 코스피 보유, 투자 대상 동일가중(롱온리)
    kospi = config.load("kospi", allow_test=open_test)["KOSPI"].pct_change(fill_method=None).fillna(0)
    w = mask.astype(float)
    w = w.div(w.sum(axis=1).replace(0, float("nan")), axis=0).fillna(0)
    ew = (w.shift(1).fillna(0) * ret.fillna(0)).sum(axis=1) - metrics.turnover(w) * frozen["cost"]

    period = config.TEST if open_test else config.VALID
    result = {
        "period": list(period),
        "strategy": summarize(net, *period),
        "turnover": round(float(to.loc[period[0]:period[1]].mean()), 4),
        "baselines": {"KOSPI 보유": summarize(kospi, *period),
                      "동일가중(롱온리)": summarize(ew, *period)},
    }
    if open_test:
        result["short_ban_part"] = summarize(net, *SHORT_BAN)
        result["after_ban_part"] = summarize(net, "2025-03-31", config.TEST[1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-test", action="store_true", help="테스트 구간을 연다 (12/6, 한 번만)")
    args = parser.parse_args()

    if FROZEN is None:
        raise SystemExit("FROZEN이 비어 있습니다. 12/5 회의에서 정한 전략을 채우고 커밋한 뒤 실행하세요.")
    if FROZEN["strategy"] not in STRATEGIES:
        raise SystemExit(f"알 수 없는 전략: {FROZEN['strategy']}")

    commit, dirty = git_state()
    if args.open_test:
        if OUT.exists():
            raise SystemExit(f"이미 실행했습니다: {OUT}\n테스트 구간은 한 번만 엽니다.")
        if dirty:
            raise SystemExit("커밋하지 않은 변경이 있습니다. 커밋한 뒤 실행하세요.")

    result = run(FROZEN, open_test=args.open_test)
    result.update({"frozen": FROZEN, "commit": commit,
                   "run_at": datetime.now().isoformat(timespec="seconds"),
                   "mode": "TEST (최종 1회)" if args.open_test else "리허설 (검증 구간)"})

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.open_test:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n저장: {OUT}  → 이 파일을 그대로 커밋하세요. 결과를 보고 전략을 바꾸지 않습니다.")


if __name__ == "__main__":
    main()
