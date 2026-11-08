import json
import os
import time
from getpass import getpass
from pathlib import Path


def main():
    os.environ["KRX_ID"] = input("KRX 아이디: ").strip()
    os.environ["KRX_PW"] = getpass("KRX 비밀번호: ")

    import pandas as pd
    from pykrx import stock

    root = Path(__file__).resolve().parents[1]
    output = root / "data" / "raw"
    cap_folder = output / "monthly_cap"
    cap_folder.mkdir(parents=True, exist_ok=True)

    # 전체 수집 기간: 2015년 1월 ~ 2026년 9월
    month_ends = [
        month.end_time.strftime("%Y%m%d")
        for month in pd.period_range(
            "2015-01", "2026-09", freq="M"
        )
    ]

    universe = {}

    for month_end in month_ends:
        # 월말이 휴일이면 이전의 가장 가까운 거래일 사용
        day = stock.get_nearest_business_day_in_a_week(
            month_end, prev=True
        )

        if not day or day[:6] != month_end[:6] or day > month_end:
            print(f"{month_end}: 월말 거래일 확인 실패. 중단합니다.")
            return

        print(f"\n{day} 시가총액 수집 중...")
        markets = []

        for market in ["KOSPI", "KOSDAQ"]:
            cap = stock.get_market_cap(day, market=market)

            if cap.empty or "시가총액" not in cap.columns:
                print(f"{day} {market}: 데이터가 없습니다. 중단합니다.")
                return

            cap = cap.copy()
            cap.index = cap.index.astype(str).str.zfill(6)
            cap.index.name = "종목코드"
            cap["시장"] = market

            markets.append(cap)
            time.sleep(1)

        combined = pd.concat(markets)

        if combined.index.has_duplicates:
            print(f"{day}: 종목코드가 중복됩니다. 중단합니다.")
            return

        combined["시가총액"] = pd.to_numeric(combined["시가총액"])
        combined = combined.loc[combined["시가총액"] > 0]

        # 시가총액 동률이면 종목코드 순서로 결정
        combined = combined.sort_index()
        combined = combined.sort_values(
            "시가총액",
            ascending=False,
            kind="stable",
        )

        if len(combined) < 300:
            print(f"{day}: 유효 종목이 300개 미만입니다. 중단합니다.")
            return

        top300 = combined.head(300)
        universe[day] = top300.index.tolist()

        # 선정 근거인 전체 시가총액 표 저장
        combined.to_parquet(cap_folder / f"{day}.parquet")

        # 종목별 내용 대신 진행 상황만 출력
        print(f"선정 완료: {len(top300)}종목")

    universe_path = output / "universe.json"
    universe_path.write_text(
        json.dumps(universe, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    unique_tickers = {
        ticker
        for tickers in universe.values()
        for ticker in tickers
    }

    print(f"\n저장 완료: {universe_path}")
    print(f"월말 목록 수: {len(universe)}개")
    print(
        "전체 기간에 한 번이라도 선정된 종목 수: "
        f"{len(unique_tickers)}개"
    )


if __name__ == "__main__":
    main()