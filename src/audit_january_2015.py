"""2014년 12월 말 유니버스 수집 및 2015년 1월 추가 검사.

프로젝트 최상위 폴더에서 실행. 기존 원본·가공 데이터는 덮어쓰지 않는다.
중단 후 재실행하면 이 작업에서 저장한 수집 파일을 재사용한다.
"""
import argparse
from datetime import datetime
from fractions import Fraction
from getpass import getpass
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True


def write_json(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def save_frame(path, frame):
    temporary = path.with_suffix('.tmp.parquet')
    frame.to_parquet(temporary)
    temporary.replace(path)


def exact_over(previous, current, numerator, denominator):
    if previous <= 0 or current <= 0:
        return False
    return abs((Fraction(str(current)) / Fraction(str(previous))) - 1) > Fraction(numerator, denominator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    if not (root / 'src/config.py').is_file():
        raise SystemExit('SWIM 프로젝트 최상위 폴더에서 실행하거나 --project-root로 경로를 지정하세요.')

    import numpy as np
    import pandas as pd
    import requests

    sys.path.insert(0, str(root / 'src'))
    from config import load

    # 연구 기간 밖 데이터는 분석하지 않는다.
    existing_close = load('close').loc['2015-01-01':'2023-12-31']
    existing_ret = load('ret').loc['2015-01-01':'2023-12-31']
    pd.testing.assert_index_equal(existing_close.index, existing_ret.index)
    pd.testing.assert_index_equal(existing_close.columns, existing_ret.columns)
    if (len(existing_ret.index) != 2214
            or existing_ret.index.max() != pd.Timestamp('2023-12-28')):
        raise SystemExit('기존 2015~2023년 패널의 거래일 범위를 확인하세요.')
    old_universe = json.loads((root / 'data/raw/universe.json').read_text(encoding='utf-8'))
    benchmark = pd.read_parquet(root / 'data/raw/kospi.parquet').sort_index().loc['2015-01-01':'2015-01-31']
    dates = pd.DatetimeIndex(benchmark.index)
    if len(dates) != 21 or dates.has_duplicates or dates.hasnans:
        raise SystemExit('2015년 1월 거래일이 21개인지 원본 KOSPI 자료를 확인하세요.')
    if dates.min().strftime('%Y%m%d') != '20150102' or dates.max().strftime('%Y%m%d') != '20150130':
        raise SystemExit('2015년 1월 거래일 범위를 확인하세요.')

    out = root / 'data/raw/january_2015_audit'
    for folder in [out, out / 'ohlcv', out / 'cap', out / 'panels']:
        folder.mkdir(parents=True, exist_ok=True)
    # 재실행이 실패할 경우 과거 완료 결과를 이번 실행의 결과로 오인하지 않게 한다.
    write_json(out / 'status.json', {'status': 'running', 'completed': False})

    print('이 작업은 data/raw/january_2015_audit/에만 저장합니다.', flush=True)
    print('KRX 비밀번호는 화면·파일에 저장하지 않습니다.', flush=True)
    os.environ['KRX_ID'] = input('KRX 아이디: ').strip()
    os.environ['KRX_PW'] = getpass('KRX 비밀번호: ')
    if not os.environ['KRX_ID'] or not os.environ['KRX_PW']:
        raise SystemExit('아이디·비밀번호를 입력해야 합니다.')

    original = requests.sessions.Session.request
    def bounded_request(self, method, url, **kwargs):
        if kwargs.get('timeout') is None:
            kwargs['timeout'] = (10, 60)
        return original(self, method, url, **kwargs)
    requests.sessions.Session.request = bounded_request

    try:
        from pykrx import stock

        def retry(label, fetch, validate):
            for attempt in range(1, 4):
                try:
                    frame = fetch()
                    if not validate(frame):
                        raise ValueError('empty or invalid response')
                    return frame
                except Exception as error:
                    print(f'  {label}: {attempt}/3 실패 ({type(error).__name__})', flush=True)
                    if attempt < 3:
                        time.sleep(3)
            raise RuntimeError(f'{label}: 재시도 3회 실패. 저장한 파일은 남아 있으므로 재실행할 수 있습니다.')

        snapshot = stock.get_nearest_business_day_in_a_week('20141231', prev=True)
        if snapshot != '20141230':
            raise RuntimeError('2014년 마지막 거래일 확인 실패. 중단합니다.')
        previous_day = pd.Timestamp(snapshot)
        full_index = dates.insert(0, previous_day)

        def market_cap(day, market):
            path = out / 'cap' / f'{day}_{market}.parquet'
            valid = lambda x: (not x.empty and {'종가', '시가총액', '상장주식수'}.issubset(x.columns)
                               and not x.index.has_duplicates and pd.to_numeric(x['시가총액']).gt(0).any())
            if path.is_file():
                cached = pd.read_parquet(path)
                if valid(cached):
                    return cached
            frame = retry(f'{day} {market} 시가총액',
                          lambda: stock.get_market_cap_by_ticker(day, market=market, alternative=False), valid)
            frame = frame.copy()
            frame.index = pd.Index([str(t).strip().upper().zfill(6) for t in frame.index], name='종목코드')
            if frame.index.has_duplicates or not frame.index.str.fullmatch(r'[0-9A-Z]{6}').all():
                raise ValueError('시가총액 표 종목코드 확인 필요')
            frame['시장'] = market
            save_frame(path, frame)
            time.sleep(1)
            return frame

        print('2014년 12월 말 시가총액 수집 중...', flush=True)
        combined = pd.concat([market_cap(snapshot, m) for m in ['KOSPI', 'KOSDAQ']])
        if combined.index.has_duplicates:
            raise ValueError('시장 간 종목코드 중복')
        combined['시가총액'] = pd.to_numeric(combined['시가총액'], errors='raise')
        combined = combined.loc[combined['시가총액'].gt(0)].sort_index()
        combined = combined.sort_values('시가총액', ascending=False, kind='stable')
        if len(combined) < 300:
            raise ValueError('유효 종목 300개 미만')
        top = combined.head(300)
        tickers = top.index.tolist()
        save_frame(out / f'monthly_cap_{snapshot}.parquet', combined)
        write_json(out / f'universe_{snapshot}.json', {snapshot: tickers})
        old_tickers = {t for ts in old_universe.values() for t in ts}
        added = sorted(set(tickers) - old_tickers)
        print(f'상위 300종목 선정 완료. 기존 전체 유니버스에 없던 종목: {len(added)}개', flush=True)

        closes, volumes, failures = {}, {}, []
        for number, ticker in enumerate(tickers, 1):
            print(f'[{number}/300] {ticker}', flush=True)
            path = out / 'ohlcv' / f'{ticker}.parquet'
            try:
                frame = None
                if path.is_file():
                    try:
                        cached = pd.read_parquet(path)
                        if (not cached.empty and {'종가', '거래량'}.issubset(cached.columns)
                                and not cached.index.has_duplicates):
                            frame = cached
                            print('  기존 추가수집 파일 사용', flush=True)
                    except Exception:
                        pass
                if frame is None:
                    # 전일 종가와 1월 가격을 한 번에 받아 수정 기준을 맞춘다.
                    frame = retry(f'{ticker} 수정주가',
                                  lambda: stock.get_market_ohlcv_by_date(snapshot, '20150130', ticker, adjusted=True),
                                  lambda x: not x.empty and {'종가', '거래량'}.issubset(x.columns)
                                  and not x.index.has_duplicates)
                    frame = frame.sort_index().loc[previous_day:dates.max()]
                    save_frame(path, frame)
                    time.sleep(1)
                    print(f'  저장 완료: {len(frame)}행', flush=True)
                closes[ticker] = pd.to_numeric(frame['종가'], errors='raise')
                volumes[ticker] = pd.to_numeric(frame['거래량'], errors='raise')
            except Exception as error:
                failures.append({'ticker': ticker, 'reason': type(error).__name__})
                print('  수집 실패. 나머지 종목은 계속 진행합니다.', flush=True)
            write_json(out / 'failures.json', failures)
        if failures:
            raise RuntimeError(f'{len(failures)}종목 수집 실패. failures.json을 확인하고 재실행하세요. 완료 판정을 하지 않습니다.')

        columns = pd.Index(sorted(tickers), name='종목코드')
        close = pd.DataFrame(closes).reindex(index=full_index, columns=columns).astype(float)
        volume = pd.DataFrame(volumes).reindex_like(close).astype(float)
        valid = close.gt(0) & volume.gt(0)
        close = close.where(valid)
        volume = volume.where(valid)
        ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).loc[dates]
        january_close, january_volume = close.loc[dates], volume.loc[dates]
        assert ret.shape == january_close.shape == january_volume.shape == (21, 300)
        strict30 = ret.abs().gt(.30)
        cases = []
        # 2015년 1월의 통상 제한폭인 15%와 기존 검사 기준인 30%를 함께 확인한다.
        for day in dates:
            prior = full_index[full_index.get_loc(day)-1]
            for ticker in columns:
                value = ret.at[day, ticker]
                if pd.isna(value) or not (abs(value) > .15):
                    continue
                a, b = close.at[prior, ticker], close.at[day, ticker]
                over15 = exact_over(a, b, 15, 100)
                over30 = exact_over(a, b, 30, 100)
                cases.append({'date': str(day.date()), 'ticker': ticker,
                              'previous_date': str(prior.date()), 'previous_adjusted_close': float(a),
                              'adjusted_close': float(b), 'return_pct': float(value*100),
                              'strict_over_30': bool(abs(value) > .30),
                              'exact_over_15': over15, 'exact_over_30': over30})
        # 검출된 후보의 날짜에 대해서만 KRX 원주가를 추가 대조한다.
        needed_days = sorted({row[k].replace('-', '') for row in cases for k in ['date', 'previous_date']})
        nominal = {snapshot: combined}
        for day in needed_days:
            if day not in nominal:
                nominal[day] = pd.concat([market_cap(day, m) for m in ['KOSPI', 'KOSDAQ']])
        for row in cases:
            ticker = row['ticker']
            prices = []
            for key in ['previous_date', 'date']:
                table = nominal[row[key].replace('-', '')]
                price = float(table.loc[ticker, '종가']) if ticker in table.index else None
                prices.append(price)
            row['previous_krx_nominal_close'], row['krx_nominal_close'] = prices
            row['krx_nominal_return_pct'] = (prices[1]/prices[0]-1)*100 if all(p is not None and p > 0 for p in prices) else None

        # Recompute the previously covered scope instead of hard-coding 46.
        mask = pd.DataFrame(False, index=existing_ret.index, columns=existing_ret.columns)
        for day, ts in old_universe.items():
            month = pd.Timestamp(day).to_period('M') + 1
            if pd.Period('2015-02', freq='M') <= month <= pd.Period('2023-12', freq='M'):
                if len(ts) != len(set(ts)) or len(ts) != 300:
                    raise ValueError('기존 월말 유니버스가 300종목인지 확인 필요')
                mask.loc[existing_ret.index.to_period('M') == month, ts] = True
        research_rows = existing_ret.index.to_period('M') >= pd.Period('2015-02', freq='M')
        if not mask.loc[research_rows].sum(axis=1).eq(300).all():
            raise ValueError('기존 2015년 2월~2023년 12월 유니버스에 누락된 달이 있음')
        equal_returns = pd.DataFrame(
            np.isclose(existing_ret, existing_close.pct_change(fill_method=None),
                       rtol=0, atol=1e-12, equal_nan=True),
            index=existing_ret.index, columns=existing_ret.columns)
        if (mask & ~equal_returns).to_numpy().any():
            raise ValueError('기존 수익률과 종가의 계산이 일치하지 않음')
        old_count = int((existing_ret.abs().gt(.30) & mask).to_numpy().sum())
        common = columns.intersection(existing_close.columns)
        old = existing_close.reindex(index=dates, columns=common)
        new = january_close.reindex(columns=common)
        both = old.notna() & new.notna()
        price_differences = int(((old != new) & both).to_numpy().sum())
        missing_ret = ret.isna()
        current_missing = january_close.isna()
        prev_close = close.shift().loc[dates]
        unexplained = missing_ret & january_close.notna() & prev_close.notna()
        assert not unexplained.to_numpy().any()
        count30 = int(strict30.to_numpy().sum())
        summary = {'completed': True,
                   'created_at': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                   'snapshot': snapshot, 'month': '2015-01',
                   'trading_days': 21, 'stocks': 300, 'checked_cells': 6300,
                   'nonmissing_returns': int(ret.notna().to_numpy().sum()),
                   'missing_returns': int(missing_ret.to_numpy().sum()),
                   'missing_current_price': int(current_missing.to_numpy().sum()),
                   'missing_previous_price_only': int((missing_ret & january_close.notna()).to_numpy().sum()),
                   'strict_over_30': count30,
                   'exact_over_30': sum(row['exact_over_30'] for row in cases),
                   'exact_over_15': sum(row['exact_over_15'] for row in cases),
                   'new_tickers_not_in_existing_universe': added,
                   'existing_january_close_difference_cells': price_differences,
                   'previous_2015_feb_to_2023_dec_strict_over_30': old_count,
                   'combined_2015_jan_to_2023_dec_strict_over_30': old_count+count30,
                   'note': '기존 공유 패널은 변경하지 않음. 검출값은 확정 오류가 아님. 결측을 0으로 채우지 않음.'}
        for name, frame in [('close', january_close), ('volume', january_volume), ('ret', ret)]:
            frame.index.name = '날짜'
            save_frame(out / 'panels' / f'{name}.parquet', frame)
        save_frame(out / 'panels' / 'previous_day_close.parquet', close.loc[[previous_day]])
        write_json(out / 'outliers.json', cases)
        write_json(out / 'summary.json', summary)
        write_json(out / 'status.json', {'status': 'complete', 'completed': True})
        print('\n2015년 1월 6,300칸 검사 완료.', flush=True)
        print(f'±30% 초과: {count30}건 / 정확한 비율로 초과: {summary["exact_over_30"]}건', flush=True)
        print(f'당시 ±15% 기준(계산 경계 제외): {summary["exact_over_15"]}건', flush=True)
        print(f'수익률 NaN: {summary["missing_returns"]}칸 (0으로 채우지 않음)', flush=True)
        print(f'기존 구간 ±30% 초과: {old_count}건 / 2015~2023년 합계: {old_count+count30}건', flush=True)
        print(f'기존 1월 가격과 달라진 공통 유효 값: {price_differences}칸', flush=True)
        print(f'결과: {out / "summary.json"}', flush=True)
        print('기존 universe.json과 공유용 패널은 변경하지 않았습니다.', flush=True)
    finally:
        requests.sessions.Session.request = original
        os.environ.pop('KRX_ID', None)
        os.environ.pop('KRX_PW', None)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n중단했습니다. 저장된 추가수집 파일은 다음 실행에서 재사용합니다.')
        raise SystemExit(130)
    except Exception as error:
        # Credential-bearing HTTP responses / tracebacks are not printed.
        print(f'\n미완료: {type(error).__name__}. 저장된 결과의 status.json을 확인하고 재실행하세요.')
        raise SystemExit(1)
