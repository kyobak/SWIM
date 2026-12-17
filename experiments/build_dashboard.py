"""대시보드 뼈대: 실험 결과를 웹페이지 한 장으로 모은다 (GitHub Pages 배포용).

만드는 것
  docs/dashboard/index.html     — 연구 질문별 그래프와 성적표
  docs/dashboard/figures/*.png  — experiments/figures/의 그림 복사본

순서
  1. 그래프 스크립트를 먼저 실행한다 (fig_cumulative, rq2_selection, rq3_compare, cost_sensitivity)
  2. python -m experiments.build_dashboard
  3. GitHub 저장소 Settings → Pages → Branch: main, 폴더: /docs (저장소 주인인 재원님만 설정 가능)
     → https://kyobak.github.io/SWIM/dashboard/

12.07 이후 최종 숫자로 다시 뽑을 때도 1~2를 다시 실행하면 된다.
"""

import html
import shutil
from datetime import date

import pandas as pd

from src import config
from src.plots import filter_cost, load_log

FIG_SRC = config.ROOT / "experiments" / "figures"
RESULTS = config.ROOT / "experiments" / "results"
OUT = config.ROOT / "docs" / "dashboard"

FIGURES = [   # (섹션, 파일, 설명) — 보고서 6장 순서, 그다음 다른 장과 부록
    ("6장", "cumulative.png", "① 누적 수익: LightGBM 입력 알파 5개와 최종 전략(굵은 선). 회색 점선은 KOSPI 보유와 투자 대상 종목 동일가중 보유 기준선 (6-2)"),
    ("6장", "wf_reason.png", "왜 워크포워드인가: 2021·2022·2023년을 '미래'로 두고 1등을 고를 때 말한 성적과 실제 성적 (6-3)"),
    ("6장", "sharpe_bars.png", "② 알파별 학습 · 검증 · 워크포워드 Sharpe, 모두 같은 조건으로 계산 (6-4)"),
    ("6장", "selection_bias.png", "⑧ 선택 편향: 후보가 많을수록 1등의 성적이 부풀어 보인다. 왼쪽 단순 분할, 오른쪽 워크포워드 (6-5)"),
    ("6장", "cost_sensitivity.png", "⑤ 거래비용 민감도: 비용 가정을 바꿨을 때 워크포워드 연수익률. 범례 숫자는 비용 0.20%일 때 Sharpe·t값 (6-6)"),
    ("6장", "band_sensitivity.png", "⑥ 밴드 민감도: 밴드를 바꿨을 때 워크포워드 연수익률(왼쪽)과 회전율(오른쪽) (6-6)"),
    ("부록", "rq2_3_monthly_band.png", "③ 후보 수별 단순 분할 vs 워크포워드 (월 1회 + 밴드 0.2)"),
    ("부록", "rq2_1_monthly.png", "③ 같은 비교 — 월 1회 리밸런싱만"),
    ("부록", "rq2_2_band.png", "③ 같은 비교 — 밴드 0.2만 (매일 확인)"),
    ("부록", "corr_heatmap_candidates.png", "⑦ 후보 10개(PR #26)의 수익 상관. ★ = 선정된 5개, 굵은 테두리 = |상관| ≥ 0.7"),
    ("부록", "rq3_compare.png", "④ 검증 구간(2022~2023)에서 동일가중 결합과 LightGBM 두 모델의 누적 수익 (5-3)"),
    ("부록", "rq3_importance.png", "④-2 LightGBM이 많이 기댄 입력 알파 (5-3)"),
    ("부록", "final_test.png", "⑩ 최종 테스트(2024.1~2026.9, 단 한 번): 최종 전략과 기준선, 공매도 금지 기간 전후 (5-4, 5-5)"),
]

CSS = """
/* 노션 디자인(DESIGN-notion.md): 따뜻한 회색 바탕 · 흰 카드 · 옅은 선 · 검은 글씨 · 노션 파랑 하나 */
:root{--blue:#0075de;--ink:#000;--ink2:#31302e;--muted:#615d59;--faint:#a39e98;--line:#e6e6e6;--soft:#f6f5f4;--white:#fff}
body{font-family:Inter,'Malgun Gothic','Apple SD Gothic Neo','Noto Sans KR',-apple-system,system-ui,sans-serif;
     margin:0;background:var(--soft);color:var(--ink2);line-height:1.5;font-size:16px}
header,main{max-width:1080px;margin:auto;padding:0 24px}
header{padding-top:48px;padding-bottom:8px}
h1{font-size:40px;line-height:1.1;letter-spacing:-1px;font-weight:700;color:var(--ink);margin:0 0 8px}
h2{font-size:26px;line-height:1.23;letter-spacing:-.625px;font-weight:700;color:var(--ink);margin:56px 0 12px}
.sub{font-size:20px;font-weight:600;letter-spacing:-.125px;color:var(--ink2);margin:0 0 8px}
.note{color:var(--muted);font-size:14px;margin:4px 0}
.eyebrow{display:inline-block;background:var(--white);color:var(--blue);font-size:12px;font-weight:600;
         border-radius:9999px;padding:4px 10px;border:1px solid var(--line);margin-bottom:12px}
nav{margin:20px 0 4px}nav a{display:inline-block;margin:0 8px 8px 0;padding:4px 14px;border-radius:8px;
    border:1px solid var(--line);background:var(--white);color:var(--ink);text-decoration:none;font-size:15px;font-weight:500}
nav a:hover{color:var(--blue)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin-top:24px}
.card{background:var(--white);border:1px solid var(--line);border-radius:12px;padding:24px}
.card b{display:block;font-size:12px;font-weight:600;color:var(--blue);margin-bottom:6px}
.card span{font-size:20px;font-weight:600;letter-spacing:-.125px;color:var(--ink)}
figure{margin:16px 0;background:var(--white);border:1px solid var(--line);border-radius:12px;padding:16px}
figure img{width:100%;display:block}
figcaption{font-size:14px;color:var(--muted);margin-top:8px}
table{border-collapse:collapse;font-size:15px;width:100%;background:var(--white)}
th{background:var(--soft);font-size:12px;font-weight:600;letter-spacing:.125px;color:var(--ink2);position:sticky;top:0}
th,td{border-bottom:1px solid var(--line);padding:12px 16px;text-align:right}
td:nth-child(-n+3),th:nth-child(-n+3){text-align:left}td:nth-child(-n+2){white-space:nowrap}
.neg{color:#dd5b00}.pos{color:var(--blue)}
.wrap{max-height:560px;overflow:auto;border:1px solid var(--line);border-radius:12px;background:var(--white)}
footer{background:var(--soft);color:var(--ink2);font-size:14px;text-align:center;padding:32px;margin-top:48px;border-top:1px solid var(--line)}
"""


def walk_forward_summaries() -> pd.DataFrame:
    """experiments/results/<사람>/<ID>_summary.csv를 모은다 (없는 실험은 비워 둔다)."""
    rows = []
    for path in RESULTS.glob("*/A*_summary.csv"):
        s = pd.read_csv(path).iloc[0]
        rows.append({"id": path.stem.split("_")[0], "wf_sharpe": s["oos_sharpe"],
                     "wf_positive": s["positive_share"]})
    return pd.DataFrame(rows, columns=["id", "wf_sharpe", "wf_positive"])


def num(v, digits=2, signed=True):
    if pd.isna(v):
        return "—"
    cls = "neg" if v < 0 else "pos"
    return f'<span class="{cls}">{v:+.{digits}f}</span>' if signed else f"{v:.{digits}f}"


def alpha_table() -> str:
    log = filter_cost(load_log(), config.COST).merge(walk_forward_summaries(), on="id", how="left")
    rows = []
    for _, r in log.sort_values("id").iterrows():
        rows.append(
            f"<tr><td>{html.escape(str(r['id']))}</td><td>{html.escape(str(r['owner']))}</td>"
            f"<td>{html.escape(str(r['formula']))}</td>"
            f"<td>{num(r['train_sharpe'])}</td><td>{num(r['valid_sharpe'])}</td>"
            f"<td>{num(r['wf_sharpe'])}</td>"
            f"<td>{'—' if pd.isna(r['wf_positive']) else f'{r.wf_positive:.0%}'}</td>"
            f"<td>{num(r['turnover'], 3, signed=False)}</td></tr>")
    head = ("<tr><th>ID</th><th>담당</th><th>수식</th><th>학습 Sharpe</th><th>검증 Sharpe</th>"
            "<th>워크포워드 Sharpe</th><th>플러스 창</th><th>회전율</th></tr>")
    return f'<div class="wrap"><table>{head}{"".join(rows)}</table></div>'


def small_table(path) -> str:
    if not path.exists():
        return '<p class="note">아직 결과 파일이 없습니다.</p>'
    df = pd.read_csv(path)
    return df.round(3).to_html(index=False, border=0, na_rep="—")


def breakeven_table() -> str:
    path = RESULTS / "cost_sensitivity" / "breakeven.csv"
    if not path.exists():
        return '<p class="note">아직 결과 파일이 없습니다.</p>'
    s = pd.read_csv(path, index_col=0).iloc[:, 0]
    rows = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{'없음 (비용 0에서도 마이너스)' if v <= 0 else f'{v:.3%}'}</td></tr>"
                   for k, v in s.items())
    return f"<table><tr><th>전략</th><th>손익분기 비용</th></tr>{rows}</table>"


def figures(section: str) -> str:
    parts = []
    for sec, name, caption in FIGURES:
        if sec == section and (FIG_SRC / name).exists():
            parts.append(f'<figure><img src="figures/{name}" alt="{html.escape(caption)}">'
                         f"<figcaption>{html.escape(caption)}</figcaption></figure>")
    return "".join(parts) or '<p class="note">그래프를 먼저 만들어 주세요.</p>'


def build() -> None:
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    for _, name, _ in FIGURES:
        if (FIG_SRC / name).exists():
            shutil.copy2(FIG_SRC / name, OUT / "figures" / name)

    page = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SWIM · 결과 대시보드</title><style>{CSS}</style></head><body>
<header>
<span class="eyebrow">제1회 소프트웨어융합대학 학술제 · 인공지능·데이터 분석</span>
<h1>SWIM · 결과 대시보드</h1>
<p class="sub">한국 주식시장에서 수식형 알파의 표본 외 유효성 검증 및 머신러닝 기반 결합</p>
<p class="note">연구 구간 2015~2023 (학습 2015~2021 · 검증 2022~2023) · 테스트 2024.1~2026.9 (단 한 번 실행) · 롱숏 시장중립 · 월 1회 리밸런싱 · 밴드 0.2 · 거래비용 {config.COST:.2%} · 연구 구간 그래프는 우선주 제외 전 데이터</p>
<nav><a href="#ch6">보고서 6장 그래프</a><a href="#appendix">부록 그래프</a><a href="#tables">표</a><a href="#log">실험 기록</a></nav>
<div class="cards">
<div class="card"><b>RQ1</b><span>수식형 알파는 거래비용을 빼고도 통하는가?</span></div>
<div class="card"><b>RQ2</b><span>검증 방식에 따라 좋은 알파의 판단이 달라지는가?</span></div>
<div class="card"><b>RQ3</b><span>머신러닝 결합은 단순 평균보다 나은가?</span></div>
</div>
</header>
<main>
<h2 id="ch6">보고서 6장 그래프</h2>{figures("6장")}
<h2 id="appendix">부록 그래프</h2>{figures("부록")}
<h2 id="tables">표</h2>
<p class="note">RQ3 · 검증 구간(2022~2023) 결합 방법 비교</p>
{small_table(RESULTS / "rq3" / "summary.csv")}
<p class="note">손익분기 비용: 이보다 비싸면 워크포워드 시험 구간의 평균 수익이 마이너스가 된다.</p>
{breakeven_table()}
<h2 id="log">실험 기록 (비용 {config.COST:.2%} 실험)</h2>
<p class="note">experiments/log.csv에서 자동으로 읽습니다. 워크포워드 칸은 결과 파일을 저장한 실험만 채워집니다.</p>
{alpha_table()}
</main>
<footer>생성일 {date.today():%Y-%m-%d} · github.com/kyobak/SWIM · python -m experiments.build_dashboard</footer>
</body></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("저장:", OUT / "index.html")


if __name__ == "__main__":
    build()
