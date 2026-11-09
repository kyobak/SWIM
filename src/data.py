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

def collect_daily_data():
    import pandas as pd
    import pyarrow.parquet as pq

    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw"

    universe = json.loads(
        (raw / "universe.json").read_text(encoding="utf-8")
    )
    tickers = sorted({
        ticker
        for monthly_list in universe.values()
        for ticker in monthly_list
    })

    print(f"수집 대상: {len(tickers)}종목")

    os.environ["KRX_ID"] = input("KRX 아이디: ").strip()
    os.environ["KRX_PW"] = getpass("KRX 비밀번호: ")

    import requests

    original_request = requests.sessions.Session.request

    def request_with_timeout(self, method, url, **kwargs):
        if kwargs.get("timeout") is None:
            # 연결 대기 10초, 데이터 수신 대기 60초
            kwargs["timeout"] = (10, 60)
        return original_request(self, method, url, **kwargs)

    requests.sessions.Session.request = request_with_timeout

    from pykrx import stock

    start = "20150101"
    end = "20260930"

    required_columns = {
        "ohlcv": {"시가", "고가", "저가", "종가", "거래량"},
        "fund": {"PER", "PBR", "DIV"},
    }

    for folder in required_columns:
        (raw / folder).mkdir(parents=True, exist_ok=True)

    failures = []
    saved = 0
    skipped = 0

    def valid_saved_file(path, required):
        """파일이 있고, 비어 있지 않으며 필요한 열이 있는지 확인."""
        if not path.is_file():
            return False

        try:
            parquet = pq.ParquetFile(path)
            return (
                    parquet.metadata.num_rows > 0
                    and required.issubset(set(parquet.schema_arrow.names))
            )
        except Exception:
            return False

    for number, ticker in enumerate(tickers, start=1):
        print(f"\n[{number}/{len(tickers)}] {ticker}")

        for kind, required in required_columns.items():
            path = raw / kind / f"{ticker}.parquet"

            if valid_saved_file(path, required):
                print(f"  {kind}: 기존 파일 사용")
                skipped += 1
                continue

            success = False
            reason = ""

            # 실패하면 최대 3회 시도
            for attempt in range(1, 4):
                try:
                    if kind == "ohlcv":
                        frame = stock.get_market_ohlcv(
                            start, end, ticker, adjusted=True
                        )
                    else:
                        frame = stock.get_market_fundamental(
                            start, end, ticker
                        )

                    if frame.empty:
                        reason = "빈 데이터"
                    elif not required.issubset(frame.columns):
                        reason = "필수 열 누락"
                    elif frame.index.has_duplicates:
                        reason = "날짜 중복"
                    else:
                        frame = frame.sort_index()

                        # 쓰는 도중 중단된 파일을 완료 파일로 취급하지 않도록
                        # 임시 파일에 먼저 저장한 뒤 이름을 바꿉니다.
                        temporary = path.with_suffix(".tmp.parquet")
                        frame.to_parquet(temporary)
                        temporary.replace(path)

                        saved += 1
                        success = True
                        print(f"  {kind}: 저장 완료 ({len(frame)}행)")

                except Exception as error:
                    # 로그인 정보가 섞일 수 있는 상세 오류는 기록하지 않음
                    reason = type(error).__name__

                time.sleep(1)

                if success:
                    break

                print(f"  {kind}: {attempt}/3회 실패 — {reason}")

            if not success:
                failures.append({
                    "ticker": ticker,
                    "kind": kind,
                    "reason": reason,
                })

        # 진행 중에도 실패 목록을 남깁니다.
        (raw / "collection_failures.json").write_text(
            json.dumps(failures, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print("\n수집 작업 종료")
    print(f"이번에 저장한 파일: {saved}개")
    print(f"기존 파일 사용: {skipped}개")
    print(f"수집 실패: {len(failures)}개")

    if failures:
        print("collection_failures.json의 실패 항목을 확인해야 합니다.")
    else:
        print("모든 대상의 가격·밸류에이션 파일이 확보됐습니다.")

def collect_market_cap():
    import pyarrow.parquet as pq
    import requests

    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw"
    folder = raw / "mktcap"
    folder.mkdir(parents=True, exist_ok=True)

    universe = json.loads(
        (raw / "universe.json").read_text(encoding="utf-8")
    )
    tickers = sorted({
        ticker
        for monthly_list in universe.values()
        for ticker in monthly_list
    })

    # 이전 가격·재무 수집 실패 목록과 구분해서 저장
    failure_path = raw / "mktcap_failures.json"
    failures = {}

    if failure_path.exists():
        previous = json.loads(failure_path.read_text(encoding="utf-8"))
        failures = {item["ticker"]: item for item in previous}

    def save_failures():
        failure_path.write_text(
            json.dumps(
                list(failures.values()),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # 응답 없이 무한 대기하는 상황 방지
    original_request = requests.sessions.Session.request

    def request_with_timeout(self, method, url, **kwargs):
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = (10, 60)
        return original_request(self, method, url, **kwargs)

    requests.sessions.Session.request = request_with_timeout

    os.environ["KRX_ID"] = input("KRX 아이디: ").strip()
    os.environ["KRX_PW"] = getpass("KRX 비밀번호: ")

    from pykrx import stock

    saved = 0
    skipped = 0

    for number, ticker in enumerate(tickers, start=1):
        path = folder / f"{ticker}.parquet"
        print(f"\n[{number}/{len(tickers)}] {ticker}")

        # 정상 저장된 파일은 다시 받지 않음
        if path.is_file():
            try:
                parquet = pq.ParquetFile(path)
                if (
                        parquet.metadata.num_rows > 0
                        and "시가총액" in parquet.schema_arrow.names
                ):
                    print("  기존 파일 사용")
                    skipped += 1
                    failures.pop(ticker, None)
                    save_failures()
                    continue
            except Exception:
                pass

        success = False
        reason = ""

        for attempt in range(1, 4):
            try:
                frame = stock.get_market_cap(
                    "20150101", "20260930", ticker
                )

                if frame.empty:
                    reason = "빈 데이터"
                elif "시가총액" not in frame.columns:
                    reason = "시가총액 열 누락"
                elif frame.index.has_duplicates:
                    reason = "날짜 중복"
                else:
                    frame = frame.sort_index()

                    temporary = path.with_suffix(".tmp.parquet")
                    frame.to_parquet(temporary)
                    temporary.replace(path)

                    success = True
                    saved += 1
                    print(f"  저장 완료 ({len(frame)}행)")

            except Exception as error:
                reason = type(error).__name__

            time.sleep(1)

            if success:
                break

            print(f"  {attempt}/3회 실패 — {reason}")

        if success:
            failures.pop(ticker, None)
        else:
            failures[ticker] = {
                "ticker": ticker,
                "kind": "mktcap",
                "reason": reason,
            }

        save_failures()

    print("\n일별 시가총액 수집 종료")
    print(f"이번에 저장: {saved}개")
    print(f"기존 파일 사용: {skipped}개")
    print(f"수집 실패: {len(failures)}개")
    print(f"저장 폴더: {folder}")

if __name__ == "__main__":
    collect_market_cap()