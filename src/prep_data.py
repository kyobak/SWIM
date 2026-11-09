"""가공 데이터 생성. 프로젝트 최상위 폴더에서 실행하세요."""

import argparse
import json
import socket
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

START = "2015-01-01"
END = "2026-09-30"
RESEARCH_END = "2023-12-31"


def normalize_codes(index):
    codes = pd.Index([str(x).strip().upper().zfill(6) for x in index])
    if codes.has_duplicates or not codes.str.fullmatch(r"[0-9A-Z]{6}").all():
        raise ValueError("종목코드는 중복 없는 6자리 문자열이어야 합니다.")
    return codes


def read_daily(path):
    frame = pd.read_parquet(path)
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index))
    if frame.index.tz is not None or frame.index.hasnans:
        raise ValueError(f"날짜 형식 확인 필요: {path.name}")
    if not frame.index.equals(frame.index.normalize()) or frame.index.has_duplicates:
        raise ValueError(f"날짜 중복 또는 시간값 확인 필요: {path.name}")
    return frame.sort_index().loc[START:END]


def fetch_delistings(raw):
    cache = raw / "delisting_reference.parquet"
    if cache.is_file():
        result = pd.read_parquet(cache)
    else:
        # 이 실행 프로세스에만 네트워크 대기 제한을 적용합니다.
        import requests
        socket.setdefaulttimeout(60)
        original = requests.sessions.Session.request

        def bounded_request(self, method, url, **kwargs):
            if kwargs.get("timeout") is None:
                kwargs["timeout"] = (10, 60)
            return original(self, method, url, **kwargs)

        requests.sessions.Session.request = bounded_request
        try:
            import FinanceDataReader as fdr
            today = datetime.now(ZoneInfo("Asia/Seoul")).date().isoformat()
            result = fdr.StockListing("KRX-DELISTING", start=START, end=today)
        finally:
            requests.sessions.Session.request = original
        if result.empty or not {"Symbol", "Industry"}.issubset(result.columns):
            raise ValueError("상장폐지 업종 조회 실패. 기존 결과는 대체하지 않습니다.")
        result.to_parquet(cache, index=False)
    if result.empty or not {"Symbol", "Industry"}.issubset(result.columns):
        raise ValueError("상장폐지 자료의 Symbol·Industry 열을 확인하세요.")
    return result


def make_sectors(raw, tickers, delisted=None):
    reference = pd.read_parquet(raw / "sector_reference.parquet")
    reference.index = normalize_codes(reference.index)
    sector = reference["Sector"].reindex(tickers).astype("string").str.strip()
    sector = sector.replace({"": pd.NA, "-": pd.NA, "nan": pd.NA})
    original_missing = sector.index[sector.isna()].tolist()
    recovered = []
    delisted_missing = []
    if original_missing:
        if delisted is None:
            delisted = fetch_delistings(raw)
        delisted = delisted.copy()
        delisted["Symbol"] = delisted["Symbol"].astype("string").str.strip().str.upper().str.zfill(6)
        if "DelistingDate" in delisted:
            delisted["DelistingDate"] = pd.to_datetime(delisted["DelistingDate"], errors="coerce")
            delisted = delisted.sort_values("DelistingDate", na_position="first")
        delisted = delisted.drop_duplicates("Symbol", keep="last").set_index("Symbol")
        industry = delisted["Industry"].astype("string").str.strip()
        industry = industry.replace({"": pd.NA, "-": pd.NA, "nan": pd.NA})
        delisted_missing = [t for t in original_missing if t in delisted.index]
        for ticker in delisted_missing:
            if pd.notna(industry.loc[ticker]):
                sector.loc[ticker] = industry.loc[ticker]
                recovered.append(ticker)
    other = sector.index[sector.isna()].tolist()
    sector = sector.fillna("기타")
    audit = {
        "original_missing": original_missing,
        "matched_delisted": delisted_missing,
        "recovered_from_delisting": recovered,
        "assigned_other": other,
        "current_listing_field": "Industry (sector_reference.parquet의 Sector 열)",
        "delisting_field": "Industry",
        "limitation": "현재/상장폐지 시점의 분류이며 과거 시점 업종을 보장하지 않음. 두 출처의 분류 수준이 다를 수 있음.",
    }
    return sector, audit


def prepare(project_root, delisted=None):
    root = Path(project_root).resolve()
    raw = root / "data" / "raw"
    universe = json.loads((raw / "universe.json").read_text(encoding="utf-8"))
    universe = dict(sorted(universe.items()))
    tickers = normalize_codes(sorted({t for values in universe.values() for t in values}))
    for day, values in universe.items():
        if len(values) != 300 or len(set(values)) != 300:
            raise ValueError(f"{day}: 300종목 목록 확인 필요")
        if not set(values).issubset(tickers):
            raise ValueError(f"{day}: 종목코드 형식 확인 필요")

    close_series, volume_series, pbr_series = {}, {}, {}
    missing_fund = []
    for number, ticker in enumerate(tickers, 1):
        path = raw / "ohlcv" / f"{ticker}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"가격 원본 누락: {ticker}")
        price = read_daily(path)
        close_series[ticker] = pd.to_numeric(price["종가"], errors="raise")
        volume_series[ticker] = pd.to_numeric(price["거래량"], errors="raise")
        path = raw / "fund" / f"{ticker}.parquet"
        if path.is_file():
            fund = read_daily(path)
            pbr_series[ticker] = pd.to_numeric(fund["PBR"], errors="raise")
        else:
            pbr_series[ticker] = pd.Series(dtype=float)
            missing_fund.append(ticker)
        if number % 100 == 0 or number == len(tickers):
            print(f"원본 읽기: {number}/{len(tickers)}", flush=True)

    close = pd.DataFrame(close_series).sort_index().reindex(columns=tickers).astype(float)
    if close.empty:
        raise ValueError("가격 원본에 해당 기간의 날짜가 없습니다.")
    dates = close.index
    volume = pd.DataFrame(volume_series).reindex(index=dates, columns=tickers).astype(float)
    pbr = pd.DataFrame(pbr_series).reindex(index=dates, columns=tickers).astype(float)
    close = close.replace([np.inf, -np.inf], np.nan)
    volume = volume.replace([np.inf, -np.inf], np.nan)
    tradable = close.gt(0) & volume.gt(0)
    close = close.where(tradable)
    volume = volume.where(tradable)
    pbr = pbr.replace([np.inf, -np.inf, 0], np.nan).where(tradable)
    # 결측을 앞 값으로 채우지 않습니다. 실제 0% 수익률은 0으로 유지합니다.
    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    sectors, sector_audit = make_sectors(raw, tickers, delisted)
    sector = pd.DataFrame({t: pd.Series(sectors.loc[t], index=dates, dtype="string") for t in tickers})
    panels = {"close": close, "volume": volume, "ret": ret, "pbr": pbr, "sector": sector}
    for name, frame in panels.items():
        frame.index.name = "날짜"
        frame.columns.name = "종목코드"
        if not frame.index.equals(dates) or not frame.columns.equals(tickers):
            raise ValueError(f"{name}: 공통 행·열 검증 실패")
    if sector.isna().any().any():
        raise ValueError("업종 결측 처리 검증 실패")

    benchmark = read_daily(raw / "kospi.parquet")
    kospi = pd.to_numeric(benchmark["Close"], errors="raise").to_frame("KOSPI").reindex(dates)
    kospi = kospi.replace([np.inf, -np.inf], np.nan)
    kospi.index.name = "날짜"
    benchmark_missing = dates[kospi["KOSPI"].isna()].strftime("%Y-%m-%d").tolist()
    if benchmark_missing:
        raise ValueError(f"KOSPI에 주식 거래일 {len(benchmark_missing)}개가 누락됐습니다. 원본 날짜를 먼저 확인하세요.")

    processed = root / "data" / "processed"
    docs = root / "docs"
    processed.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    for name, frame in {**panels, "kospi": kospi}.items():
        temporary = processed / f"{name}.tmp.parquet"
        frame.to_parquet(temporary)
        loaded = pd.read_parquet(temporary)
        pd.testing.assert_frame_equal(loaded, frame, check_freq=False)
        temporary.replace(processed / f"{name}.parquet")
        print(f"저장·검증 완료: {name}.parquet", flush=True)
    (processed / "universe.json").write_text(json.dumps(universe, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "created_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "date_start": str(dates.min().date()), "date_end": str(dates.max().date()),
        "rows": len(dates), "columns": len(tickers), "months": len(universe),
        "missing_fund_tickers": missing_fund, "sector": sector_audit,
        "benchmark_missing_dates": benchmark_missing,
        "research_end": RESEARCH_END,
        "file_sizes_mb": {p.name: round(p.stat().st_size / 1_000_000, 3) for p in processed.glob("*.parquet")},
    }
    (docs / "data_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rules = f"""# 데이터 처리 규칙

- 범위: {START} ~ {END}. 가공·저장용 전체 기간이며, 연구·튜닝은 {RESEARCH_END}까지로 제한합니다. 2024년 이후는 최종 테스트 전까지 실험·성과 평가에 사용하지 않습니다.
- 종목: 월말 유니버스에 한 번이라도 포함된 {len(tickers)}종목 전부 유지. 상장폐지·미상장 기간을 이유로 열을 삭제하지 않습니다.
- 종목코드는 선행 0을 보존한 6자리 문자열입니다. 00680K처럼 영문이 포함된 정상 코드도 유지합니다.
- close/volume/ret/pbr/sector는 같은 날짜·종목 순서를 사용합니다. 날짜는 해당 기간 가격 원본 거래일의 합집합입니다.
- kospi는 같은 날짜 인덱스와 KOSPI 단일 열을 사용하는 비교 지수 종가입니다.
- close는 수집 코드의 adjusted=True로 받은 수정종가입니다.
- 거래량 0 이하 또는 종가 0 이하·결측인 날짜는 close/volume/pbr를 NaN으로 처리합니다.
- ret는 수정종가의 전 거래일 대비 수익률이며 pct_change(fill_method=None)로 계산합니다. 거래정지·결측 구간을 앞 값으로 채우지 않습니다. 직전 가격이 없으면 수익률도 NaN이며 실제 0% 수익률은 0으로 유지합니다.
- PBR 원본의 0 및 무한대는 NaN 처리합니다. 재무 파일이 없는 {len(missing_fund)}종목도 열을 유지합니다.
- 업종 미확인 {len(sector_audit['original_missing'])}종목 중 상장폐지 자료로 {len(sector_audit['recovered_from_delisting'])}종목을 보완하고, 나머지 {len(sector_audit['assigned_other'])}종목은 기타로 처리합니다.
- 업종은 현재 상장목록의 Industry 및 상장폐지 목록의 Industry를 사용합니다. 두 출처의 분류 수준이 다를 수 있고, 과거 시점의 업종을 보장하지 않는 한계가 있습니다. 업종은 정적 참고정보이며 날짜별 거래 가능 여부를 뜻하지 않습니다.
- universe.json은 월말 당시 시가총액 상위 300종목입니다. 다음 달에 적용합니다. 최초 목록은 2015년 1월 말이므로 2015년 1월 분석용 유니버스는 이 파일에 없습니다.
- 시가총액 가공 파일은 수집 종료 후 별도로 추가합니다. 이번 가공은 실행 중인 시가총액 수집 파일을 읽거나 변경하지 않습니다.
- 원본은 data/raw/에 보관하고 Git에서 제외합니다. 가공 파일과 처리 코드·규칙 문서를 공유합니다.
- 구체적인 누락 종목 및 업종 보완 출처는 data_validation.json에 기록합니다.
"""
    (docs / "data_rules.md").write_text(rules, encoding="utf-8")
    print(f"\n전체 완료: {len(dates)}거래일 × {len(tickers)}종목", flush=True)
    print(f"업종 보완 {len(sector_audit['recovered_from_delisting'])} / 기타 {len(sector_audit['assigned_other'])}", flush=True)
    print(f"결과: {processed}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    prepare(args.project_root)
