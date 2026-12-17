"""그래프 모음: 실험 결과를 노션·대시보드에 넣을 그림으로 만든다. (담당: 박지성)

계획서 4-1 '핵심 그래프 5장' 중 지금 만들 수 있는 것부터 담는다.
  ① plot_cumulative       누적 수익 곡선 (알파 vs 베이스라인)
  ② plot_sharpe_bars      알파별 학습 vs 검증 (vs walk-forward) Sharpe 막대
  ③ plot_split_vs_wf      RQ2: 후보 중 1등을 고를 때 단순 분할과 walk-forward의 결론 차이
  ④ plot_window_compare   RQ3: 동일가중 vs LightGBM, walk-forward 창별 시험 Sharpe
  ⑤ plot_cost_sensitivity 거래비용을 바꿨을 때 성적이 어떻게 변하나
  ⑥ plot_band_sensitivity 밴드 값을 바꿨을 때 성적·회전율이 어떻게 변하나
  ⑦ plot_corr_heatmap     알파끼리 수익 상관 (상관 0.7 미만 선정 규칙 확인)
  ⑧ plot_selection_bias    후보가 많을수록 '고를 때 본 성적'이 얼마나 부풀어 있나 (단순 분할 / walk-forward)
  ⑨ plot_prediction_check 어느 검증 방식이 '그다음 해 실제 성적'을 더 잘 맞히나 (RQ2 근거)
  ⑩ plot_test_summary     최종 테스트(2024.1~2026.9) 결과 요약 (test_result.json 숫자)
  ·  plot_importance       LightGBM이 많이 기댄 입력 알파 (중요도)

모든 함수는 (fig, ax)를 돌려주고, save="파일이름.png"를 주면 experiments/figures/에 저장한다.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from src import config

FIG_DIR = config.ROOT / "experiments" / "figures"

# ── 디자인 규칙: 노션 디자인(DESIGN-notion.md)에 맞춘다 ─────────────
# 결과는 노션 페이지에 들어가므로 흰 바탕 + 옅은 선(hairline) + 검은 글씨 + 노션 파랑을 기본으로 한다.
# 알파(시리즈) 색은 노션 색(파랑·주황·청록·보라·황토·분홍·초록)을 바탕으로,
# 색약 검사기(dataviz validate_palette)에서 이웃한 색끼리 구분되도록 순서·명도를 조정했다. 순서를 바꾸지 않는다.
SERIES = ["#0075de", "#dd5b00", "#00968f", "#7b4fc9", "#a8740a", "#d6409a", "#1a9a35"]
# 색만으로 구분하지 않도록 선 그래프의 점 모양도 시리즈마다 다르게 한다 (색약·흑백 인쇄 대비).
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
# 베이스라인(KOSPI·동일가중)은 알파와 헷갈리지 않게 회색 계열 점선으로 그린다.
BASELINE = {"KOSPI": "#615d59", "동일가중": "#a39e98", "유니버스 동일가중": "#a39e98"}
TEXT, MUTED, GRID, SURFACE = "#000000", "#615d59", "#e6e6e6", "#ffffff"
SOFT = "#f6f5f4"                                   # 노션 따뜻한 회색 바탕 (강조 영역·0 근처)
# 상관 히트맵: 노션 파랑(-1) ↔ 따뜻한 회색(0) ↔ 노션 주황(+1)
DIVERGING = LinearSegmentedColormap.from_list("notion_blue_orange", ["#0075de", SOFT, "#dd5b00"])


def set_korean_font():
    """그래프 글꼴: 노션처럼 영문·숫자는 Inter(설치돼 있을 때), 한글은 설치된 한글 글꼴로 이어 쓴다."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    korean = next((n for n in ["Malgun Gothic", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic",
                               "Noto Sans CJK KR", "Noto Sans KR"] if n in installed), None)
    family = [n for n in ["Inter", korean] if n and n in installed]
    if family:
        plt.rcParams["font.family"] = family
    plt.rcParams["axes.unicode_minus"] = False      # 마이너스(-) 기호 깨짐 방지
    plt.rcParams["axes.titleweight"] = "bold"       # 노션 제목처럼 굵게
    plt.rcParams["figure.titleweight"] = "bold"


def _style(ax):
    """노션처럼 조용한 틀: 옅은 선(hairline)만 남기고 데이터가 주인공이 되게 한다."""
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _heading(fig, title, note=None):
    """그림 맨 위 왼쪽에 제목, 그 아래에 조건 한 줄(note)을 쓴다.

    돌려주는 값은 tight_layout(rect=...)에 넣을 위쪽 경계 (제목 자리를 비워 둔다).
    """
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.1 / h, title, ha="left", va="top", fontsize=13, fontweight="bold", color=TEXT)
    if note:
        fig.text(0.01, 1 - 0.42 / h, note, ha="left", va="top", fontsize=9.5, color=MUTED)
    return 1 - (0.8 if note else 0.45) / h


def _save(fig, save):
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / save, dpi=150, bbox_inches="tight", facecolor=SURFACE)


def plot_cumulative(alphas: dict, baselines: dict = None, title="누적 수익", log_scale=True,
                    highlight=None, shade_valid=True, note=None, save=None):
    """① 누적 수익 곡선: 처음 1원이 시간이 지나며 얼마가 됐는지.

    alphas:    {"A301": 하루 수익률 Series, ...}  ← report(..., log=False)["daily_returns"]
    baselines: {"KOSPI": Series, "동일가중": Series} ← src.baseline의 kospi_buy_hold(), equal_weight_universe()
               회색 점선으로 표시
    highlight: 굵게 강조할 알파 이름 목록 (예: 결합 전략)
    shade_valid: 검증 구간(2022~2023)을 옅은 배경으로 표시할지 (그림 전체가 검증 구간이면 False)
    검증 구간(2022~2023)은 옅은 배경으로 표시한다.
    """
    if len(alphas) > len(SERIES):
        raise ValueError(f"알파는 한 그림에 {len(SERIES)}개까지. 나머지는 그림을 나눠 그리세요.")
    set_korean_font()
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor=SURFACE)
    _style(ax)

    for (name, daily), color in zip(alphas.items(), SERIES):
        wealth = (1 + daily.fillna(0)).cumprod()
        ax.plot(wealth.index, wealth.values, color=color, label=name,
                linewidth=3.2 if name in (highlight or []) else 1.6, zorder=3 if name in (highlight or []) else 2)
    for name, daily in (baselines or {}).items():
        wealth = (1 + daily.fillna(0)).cumprod()
        color = next((c for key, c in BASELINE.items() if name.startswith(key)), MUTED)
        ax.plot(wealth.index, wealth.values, color=color,
                linewidth=1.5, linestyle="--", label=name)

    if shade_valid:
        ax.axvspan(pd.Timestamp(config.VALID[0]), pd.Timestamp(config.VALID[1]), color=SOFT, lw=0)
        ax.text(pd.Timestamp(config.VALID[0]), 1.0, " 검증 구간", transform=ax.get_xaxis_transform(),
                va="top", fontsize=9, color=MUTED)
    ax.axhline(1, color=MUTED, linewidth=0.8)
    if log_scale:
        ax.set_yscale("log")
        # 로그 눈금 기본값은 1~2 사이에 숫자가 비어서, 읽기 쉬운 값으로 눈금을 직접 정한다.
        low, high = ax.get_ylim()
        nice = [0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 7, 10]
        ax.yaxis.set_major_locator(FixedLocator([v for v in nice if low <= v <= high]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))   # 2×10⁰ 대신 2
        ax.yaxis.set_minor_locator(NullLocator())
    top = _heading(fig, title, note)
    ax.set_xlabel("날짜 (연도)", color=MUTED)
    ax.set_ylabel("처음 넣은 1원의 가치 (원" + (", 비율 간격 눈금)" if log_scale else ")"), color=MUTED)
    # 범례가 선을 가리지 않도록 그래프 아래에 둔다.
    n = len(alphas) + len(baselines or {})
    ncol = min(3, n)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=9, ncol=ncol,
               loc="lower left", bbox_to_anchor=(0.04, 0.0))
    fig.tight_layout(rect=(0, 0.045 * ((n + ncol - 1) // ncol) + 0.03, 1, top))
    _save(fig, save)
    return fig, ax


def load_log(path=None) -> pd.DataFrame:
    """experiments/log.csv를 읽는다. 같은 id가 여러 번 기록됐으면 마지막 줄만 남긴다."""
    path = path or config.ROOT / "experiments" / "log.csv"
    log = pd.read_csv(path, dtype={"id": str})
    return log.drop_duplicates(subset="id", keep="last").reset_index(drop=True)


def filter_cost(log: pd.DataFrame, cost: float) -> pd.DataFrame:
    """settings 칸에 'cost=0.002'처럼 적힌 비용이 같은 실험만 남긴다.

    비용 가정이 다른 실험(예: 0.25% vs 0.20%)은 Sharpe를 바로 비교하면 안 되기 때문이다.
    """
    settings = log["settings"].fillna("").astype(str)
    # 'cost=0.002'가 'cost=0.0025' 안에도 들어 있으므로, 글자가 아니라 숫자로 읽어 비교한다.
    found = pd.to_numeric(settings.str.extract(r"cost=([0-9.]+)")[0], errors="coerce")
    return log[np.isclose(found, cost)]


def plot_sharpe_bars(log: pd.DataFrame = None, ids=None, cost=None, title="학습 vs 검증 Sharpe", note=None,
                     xlabel="알파", save=None):
    """② 알파별 학습 Sharpe와 검증 Sharpe를 나란히 비교 (기간에 따라 성적이 얼마나 달라지나).

    log:  load_log() 결과. 없으면 자동으로 읽는다. 'wf_sharpe' 열이 있으면 walk-forward 막대도 그린다.
    ids:  그릴 실험 id 목록 (없으면 전부).
    cost: 주면 그 비용으로 실험한 줄만 그린다. 예) cost=0.002 → 5주차 이후 실험만
    """
    log = load_log() if log is None else log
    if ids is not None:
        log = log[log["id"].isin(ids)]
    if cost is not None:
        log = filter_cost(log, cost)
        title = f"{title} (비용 {cost:.2%})"
    if log.empty:
        raise ValueError("그릴 실험이 없습니다. ids·cost 조건을 확인하세요.")
    set_korean_font()
    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(log) + 2), 5), facecolor=SURFACE)
    _style(ax)

    x = np.arange(len(log))
    bars = [("train_sharpe", "학습 (2015~2021)"), ("valid_sharpe", "검증 (2022~2023)")]
    if "wf_sharpe" in log.columns:                  # walk-forward 열이 있으면 세 번째 막대로 그린다
        bars.append(("wf_sharpe", "워크포워드 (시험 6개월 × 11번)"))
    width = 0.8 / len(bars)
    for i, (col, label) in enumerate(bars):
        ax.bar(x + (i - (len(bars) - 1) / 2) * width, log[col], width=width * 0.95, color=SERIES[i],
               label=label, edgecolor=SURFACE, linewidth=1)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, log["id"], color=MUTED)
    top = _heading(fig, title, note)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel("Sharpe (비용 후)", color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=9, ncol=len(bars),
               loc="lower left", bbox_to_anchor=(0.06, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, top))
    _save(fig, save)
    return fig, ax


def plot_corr_heatmap(alphas: dict, period=config.TRAIN, threshold=0.7, title=None, save=None):
    """알파끼리 하루 수익률 상관. |상관| ≥ threshold(기본 0.7)인 칸은 굵은 테두리로 표시한다.

    alphas: {"A301 반전5": 하루 수익률 Series, ...}
    period: 상관을 계산할 기간 (기본: 학습 구간)
    반환: (fig, ax, 상관표 DataFrame)
    """
    corr = pd.DataFrame(alphas).loc[period[0]:period[1]].corr()
    set_korean_font()
    n = len(corr)
    fig, ax = plt.subplots(figsize=(1.2 * n + 2.5, 1.1 * n + 1.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    shown = corr.values.copy()
    np.fill_diagonal(shown, np.nan)  # 자기 자신과의 상관(항상 1)은 회색으로 비워 눈에 덜 띄게
    cmap = DIVERGING.with_extremes(bad=GRID)
    im = ax.imshow(shown, cmap=cmap, vmin=-1, vmax=1)

    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=10, color=MUTED)
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(v) > 0.6 else TEXT)
            if i != j and abs(v) >= threshold:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=2))

    ax.set_xticks(range(n), corr.columns, rotation=30, ha="right", color=MUTED, fontsize=9)
    ax.set_yticks(range(n), corr.index, color=MUTED, fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.outline.set_visible(False)
    ax.set_title(title or f"알파 간 수익 상관 (굵은 테두리: |상관| ≥ {threshold})",
                 loc="left", color=TEXT, fontsize=12)
    _save(fig, save)
    return fig, ax, corr


def plot_split_vs_wf(table: pd.DataFrame, title="③ RQ2 · 단순 분할 vs walk-forward", save=None):
    """③ 후보 N개 중 1등을 고를 때, 검증 방식에 따라 보고되는 성적이 얼마나 다른가.

    table (experiments/rq2_selection.py가 만든다), 열:
      n          후보 수
      split_best 단순 분할: 검증 구간 Sharpe 1등을 채택했을 때 보고되는 검증 Sharpe (평균)
      wf_best    walk-forward: 창마다 학습 3년 1등을 고른 뒤 시험 6개월을 이어 붙인 Sharpe (평균)
      wf_p10, wf_p90  wf_best가 후보 구성에 따라 흔들린 범위 (하위·상위 10%)
    """
    set_korean_font()
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=SURFACE)
    _style(ax)
    x = table["n"].to_numpy()
    ax.fill_between(x, table["wf_p10"], table["wf_p90"], color=SERIES[0], alpha=0.08, linewidth=0,
                    label="walk-forward 결과의 흔들림 (후보 구성에 따른 가운데 80%)")
    ax.plot(x, table["split_best"], color=SERIES[1], linewidth=2.2, marker="s",
            label="단순 분할: 검증 구간 1등을 채택했을 때 보고되는 Sharpe")
    ax.plot(x, table["wf_best"], color=SERIES[0], linewidth=2.2, marker="o",
            label="walk-forward: 창마다 학습 3년 1등을 고른 뒤 다음 6개월을 이어 붙인 Sharpe")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for n, a, b in zip(x, table["split_best"], table["wf_best"]):
        if n > 1:
            ax.annotate("", xy=(n, b), xytext=(n, a), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8))
            ax.annotate(f"차이 {a - b:.2f}", (n, b + 0.75 * (a - b)), textcoords="offset points",
                        xytext=(-6 if n == x.max() else 6, 0), ha="right" if n == x.max() else "left",
                        fontsize=9, color=TEXT, va="center")
    ax.set_xticks(x)
    ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax.set_xlabel("후보 알파 수 (후보 풀에서 무작위로 뽑아 1등을 고름)", color=MUTED)
    ax.set_ylabel("Sharpe (비용 후)", color=MUTED)
    ax.set_title(title, loc="left", color=TEXT, fontsize=13)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=8.5,
               loc="lower left", bbox_to_anchor=(0.06, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    _save(fig, save)
    return fig, ax


def plot_window_compare(results: dict, title="④ RQ3 · walk-forward 창별 시험 Sharpe", save=None):
    """④ 결합 방법들을 같은 walk-forward 창에서 비교한다 (동일가중 vs LightGBM).

    results: {"A316 동일가중": (창별 표, 요약 dict), "LightGBM": (...), ...}
             창별 표에는 test_start, test_sharpe 열, 요약에는 oos_sharpe가 있어야 한다.
             (validation.walk_forward · equal_weight.walk_forward_refit의 반환값 그대로)
    """
    if len(results) > len(SERIES):
        raise ValueError(f"방법은 한 그림에 {len(SERIES)}개까지.")
    set_korean_font()
    first = next(iter(results.values()))[0]
    labels = pd.to_datetime(first["test_start"]).dt.strftime("%y.%m").tolist()
    fig, ax = plt.subplots(figsize=(min(12, max(8, 0.35 * len(labels) * len(results) + 3)), 4.8), facecolor=SURFACE)
    _style(ax)
    x = np.arange(len(labels))
    width = 0.8 / len(results)
    for i, ((name, (table, summary)), color) in enumerate(zip(results.items(), SERIES)):
        ax.bar(x + (i - (len(results) - 1) / 2) * width, table["test_sharpe"], width=width * 0.95,
               color=color, edgecolor=SURFACE, linewidth=1,
               label=f"{name} (이어 붙인 Sharpe {summary['oos_sharpe']:+.2f})")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, labels, color=MUTED)
    ax.set_xlabel("시험 6개월이 시작하는 달", color=MUTED)
    ax.set_ylabel("시험 Sharpe (비용 후)", color=MUTED)
    ax.set_title(title, loc="left", color=TEXT, fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _save(fig, save)
    return fig, ax


def plot_cost_sensitivity(table: pd.DataFrame, current=config.COST, title="⑤ 거래비용 민감도",
                          ylabel="워크포워드 연수익률 (%, 비용 후)", percent=True, note=None, save=None):
    """⑤ 거래비용을 바꿨을 때 성적이 어떻게 변하나.

    table: 행 = 비용(소수, 예: 0.002), 열 = 전략 이름(범례에 그대로 표시), 값 = 연수익률(소수) 또는 Sharpe
           (experiments/cost_sensitivity.py가 만든다)
    percent: True면 값에 100을 곱해 %로 그린다 (연수익률일 때)
    current: 팀 기본 비용 (세로 점선으로 표시)
    """
    if table.shape[1] > len(SERIES):
        raise ValueError(f"전략은 한 그림에 {len(SERIES)}개까지.")
    set_korean_font()
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=SURFACE)
    _style(ax)
    x = table.index.to_numpy() * 100                       # % 단위로 표시
    for (name, col), color, marker in zip(table.items(), SERIES, MARKERS):
        ax.plot(x, col.to_numpy() * (100 if percent else 1), color=color, linewidth=2,
                marker=marker, markersize=6, label=name)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvline(current * 100, color=MUTED, linewidth=1, linestyle="--")
    ax.text(current * 100, 1.01, f"팀 기본값 {current:.2%}", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.set_xticks(x, [f"{v:.2f}%" for v in x])
    ax.set_xlabel("거래비용 가정 (%, 사고팔 때마다 거래금액 대비)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    top = _heading(fig, title, note)
    # 선이 많아 그래프 안쪽에 두면 선을 가리므로 범례는 그래프 아래에 둔다.
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=9, ncol=2,
               loc="lower left", bbox_to_anchor=(0.06, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, top))
    _save(fig, save)
    return fig, ax


def plot_band_sensitivity(annual_return: pd.DataFrame, turnover: pd.DataFrame, current=0.2,
                          title="⑥ 밴드 민감도", note=None, save=None):
    """⑥ 밴드 값을 바꿨을 때 (왼쪽 칸) walk-forward 연수익률, (오른쪽 칸) 하루 회전율.

    annual_return, turnover: 행 = 밴드 값(0 = 밴드 없음), 열 = 전략 이름, 값은 소수 (0.01 = 1%)
                             (experiments/band_sensitivity.py가 만든다)
    current: 팀 기본 밴드 (세로 점선)
    """
    sharpe = annual_return
    if sharpe.shape[1] > len(SERIES):
        raise ValueError(f"전략은 한 그림에 {len(SERIES)}개까지.")
    set_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURFACE)
    labels = ["없음" if b == 0 else f"{b:g}" for b in sharpe.index]
    x = np.arange(len(labels))
    for ax, table, ylabel, sub in [(axes[0], annual_return * 100, "워크포워드 연수익률 (%, 비용 후)", "수익: 얼마나 벌었나"),
                                   (axes[1], turnover * 100, "하루 회전율 (%)", "회전율: 얼마나 자주 사고파나")]:
        _style(ax)
        for (name, col), color, marker in zip(table.items(), SERIES, MARKERS):
            ax.plot(x, col.to_numpy(), color=color, linewidth=2, marker=marker, markersize=6, label=name)
        if current in list(sharpe.index):
            pos = list(sharpe.index).index(current)
            ax.axvline(pos, color=MUTED, linewidth=1, linestyle="--")
            ax.text(pos, 1.01, f"팀 기본값 {current:g}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9, color=MUTED)
        ax.set_xticks(x, labels)
        ax.set_xlabel("밴드 크기 (순위가 이만큼 이상 바뀐 종목만 거래)", color=MUTED)
        ax.set_ylabel(ylabel, color=MUTED)
        ax.set_title(sub, loc="left", color=MUTED, fontsize=10, pad=16)
    axes[0].axhline(0, color=MUTED, linewidth=0.8)
    top = _heading(fig, title, note)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=3,
               loc="lower left", bbox_to_anchor=(0.04, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, top))
    _save(fig, save)
    return fig, axes


def plot_selection_bias(split: pd.DataFrame, wf: pd.DataFrame,
                       title="⑧ 선택 편향 · 후보가 많을수록 1등의 성적이 부풀어 보인다", note=None, save=None):
    """⑧ 선택 편향: 후보 N개 중 '학습 성적 1등'을 고를 때, 고를 때 본 성적 vs 고른 뒤 실제 성적.

    선택 편향 = 여러 후보 중 1등을 고르는 것만으로, 우연히 운이 좋았던 후보가 뽑혀 성적이 부풀어 보이는 현상.

    split: 단순 분할 — 열 n, picked(학습 7년 Sharpe), after(검증 2년 Sharpe)
    wf:    walk-forward — 열 n, picked(창별 학습 3년 Sharpe 평균), after(시험 6개월 이어 붙인 Sharpe)
    두 칸은 같은 세로축을 쓴다.
    """
    set_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURFACE, sharey=True)
    panels = [(axes[0], split, "단순 분할: 학습 7년으로 고름 → 검증 2년", "검증 2년 Sharpe"),
              (axes[1], wf, "워크포워드: 매번 학습 3년으로 고름 → 다음 6개월 (11번 반복)", "시험 6개월 이어 붙인 Sharpe")]
    for ax, table, sub, after_label in panels:
        _style(ax)
        x = table["n"].to_numpy()
        ax.fill_between(x, table["after"], table["picked"], color=SERIES[1], alpha=0.12, linewidth=0)
        ax.plot(x, table["picked"], color=SERIES[1], linewidth=2.2, marker="s", label="고를 때 본 학습 Sharpe (1등)")
        ax.plot(x, table["after"], color=SERIES[0], linewidth=2.2, marker="o", label=f"고른 뒤 실제: {after_label}")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        last = table.iloc[-1]
        ax.annotate(f"부풀림 {last['picked'] - last['after']:.2f}", (last["n"], (last["picked"] + last["after"]) / 2),
                    textcoords="offset points", xytext=(-8, 0), ha="right", va="center", fontsize=9, color=TEXT)
        ax.set_xticks(x if len(x) <= 12 else [v for v in x if v == 1 or (v % 5 == 0 and x[-1] - v >= 3) or v == x[-1]])
        ax.set_xlabel("후보 알파 수 (개)", color=MUTED)
        ax.set_title(sub, loc="left", color=MUTED, fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[0].set_ylabel("Sharpe (비용 후)", color=MUTED)
    top = _heading(fig, title, note)
    fig.tight_layout(rect=(0, 0, 1, top))
    _save(fig, save)
    return fig, axes


def plot_prediction_check(table: pd.DataFrame,
                          title="⑨ 어느 검증 방식이 미래를 더 잘 맞히나", save=None):
    """⑨ 각 검증 방식이 '고를 때 보고한 성적'과 '그다음 해 실제 성적'을 나란히 비교한다.

    table (experiments/rq2_selection.py가 만든다), 열:
      method   "단순 분할" 또는 "walk-forward"
      n        후보 수
      reported 고를 때 보고한 Sharpe (평균)
      realized 고른 알파의 그다음 해 실제 Sharpe (평균)
    두 칸(방법별)은 같은 세로축을 쓰고, 칸 위에 오차(보고 - 실제)를 적는다.
    """
    set_korean_font()
    methods = list(dict.fromkeys(table["method"]))
    fig, axes = plt.subplots(1, len(methods), figsize=(12, 5.2), facecolor=SURFACE, sharey=True)
    axes = np.atleast_1d(axes)
    top = max(table["reported"].max(), table["realized"].max(), 0) + 0.35
    low = min(table["reported"].min(), table["realized"].min(), 0) - 0.25
    for ax, method in zip(axes, methods):
        _style(ax)
        t = table[table["method"] == method].sort_values("n")
        x = np.arange(len(t))
        w = 0.38
        for offset, col, color, label in [(-w / 2 - 0.01, "reported", SERIES[1], "고를 때 보고한 성적"),
                                          (w / 2 + 0.01, "realized", SERIES[0], "그다음 해 실제 성적")]:
            bars = ax.bar(x + offset, t[col], w, color=color, label=label, edgecolor=SURFACE)
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.03), f"{v:+.2f}",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=9, color=TEXT)
        for i, (r, a) in enumerate(zip(t["reported"], t["realized"])):
            ax.text(i, top - 0.12, f"오차 {r - a:+.2f}", ha="center", fontsize=10, color=TEXT, fontweight="bold")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(x, [f"후보 {n}개" for n in t["n"]], color=MUTED)
        ax.set_title(method, loc="left", color=TEXT, fontsize=12)
        ax.set_ylim(low, top)
    axes[0].set_ylabel("Sharpe (비용 후)", color=MUTED)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=13)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, fontsize=10,
               loc="lower left", bbox_to_anchor=(0.06, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, save)
    return fig, axes


def plot_forecast_gap(table: pd.DataFrame, title="왜 워크포워드인가", note=None, save=None):
    """두 검증 방식이 '고를 때 말한 성적'과 '그다음 해 실제 성적'을 해마다 나란히 놓는다.

    table 열:
      method   "단순 분할" 또는 "워크포워드"
      year     '미래'로 둔 해 (그 전 데이터만으로 고름)
      reported 고를 때 말한 Sharpe
      realized 고른 알파의 그 해 실제 Sharpe
    해마다 막대 2개, 마지막 묶음은 평균. 묶음 위에 차이(말한 성적 - 실제 성적)를 적는다.
    두 칸은 같은 세로축을 쓴다.
    """
    set_korean_font()
    methods = list(dict.fromkeys(table["method"]))
    fig, axes = plt.subplots(1, len(methods), figsize=(12, 5.6), facecolor=SURFACE, sharey=True)
    axes = np.atleast_1d(axes)
    rows = []
    for m in methods:
        t = table[table["method"] == m].sort_values("year")
        avg = {"method": m, "year": "평균", "reported": t["reported"].mean(), "realized": t["realized"].mean()}
        rows.append(pd.concat([t.assign(year=t["year"].astype(str) + "년"), pd.DataFrame([avg])]))
    allv = pd.concat(rows)
    top = max(allv["reported"].max(), allv["realized"].max(), 0) + 0.45
    low = min(allv["reported"].min(), allv["realized"].min(), 0) - 0.25
    w = 0.38
    for ax, t, m in zip(axes, rows, methods):
        _style(ax)
        x = np.arange(len(t))
        for offset, col, color, label in [(-w / 2 - 0.01, "reported", SERIES[1], "고를 때 말한 성적"),
                                          (w / 2 + 0.01, "realized", SERIES[0], "그다음 해 실제 성적")]:
            bars = ax.bar(x + offset, t[col], w, color=color, label=label, edgecolor=SURFACE)
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.03), f"{v:+.2f}",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=9, color=TEXT)
        for i, (r, a) in enumerate(zip(t["reported"], t["realized"])):
            ax.text(i, top - 0.15, f"차이 {r - a:+.2f}", ha="center", fontsize=10, color=TEXT, fontweight="bold")
        if len(t) > 1:
            ax.axvline(len(t) - 1.5, color=GRID, linewidth=1)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(x, list(t["year"]), color=MUTED)
        ax.set_xlabel("'미래'로 둔 해 (그 전 데이터만으로 고름)", color=MUTED)
        ax.set_title(m, loc="left", color=TEXT, fontsize=12)
        ax.set_ylim(low, top)
    axes[0].set_ylabel("Sharpe (비용 후)", color=MUTED)
    top_rect = _heading(fig, title, note)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, fontsize=10,
               loc="lower left", bbox_to_anchor=(0.06, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, top_rect))
    _save(fig, save)
    return fig, axes


def plot_test_summary(result: dict, title="⑩ 최종 테스트 · 처음 보는 기간 2024.1~2026.9 (단 한 번 실행)", save=None):
    """⑩ 최종 테스트 결과 요약. result = experiments/results/final/test_result.json 내용.

    왼쪽: 최종 전략과 기준선(KOSPI 보유, 유니버스 동일가중)의 연수익률
    오른쪽: 최종 전략을 공매도 전면 금지 기간과 해제 후로 나눈 연수익률
    막대 위에 Sharpe를 함께 적는다. 테스트 데이터를 다시 읽지 않는다.
    """
    set_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [3, 2]})
    left = [("최종 전략\n(5개 동일가중 롱숏)", result["strategy"], SERIES[0])]
    for name, stats in result["baselines"].items():
        label = "KOSPI 보유" if "KOSPI" in name else "유니버스 동일가중\n(롱온리)"
        left.append((label, stats, BASELINE.get("KOSPI") if "KOSPI" in name else BASELINE["동일가중"]))
    right = [("공매도 금지 기간\n2024.1~2025.3", result["short_ban_part"], SERIES[0]),
             ("공매도 재개 후\n2025.3~2026.9", result["after_ban_part"], SERIES[0])]
    for ax, items, sub in [(axes[0], left, "최종 전략 vs 기준선"), (axes[1], right, "최종 전략을 기간별로 나누면")]:
        _style(ax)
        x = np.arange(len(items))
        vals = [s["annual_return"] * 100 for _, s, _ in items]
        bars = ax.bar(x, vals, 0.6, color=[c for _, _, c in items], edgecolor=SURFACE)
        span = max(abs(v) for v in vals)
        for b, (_, s, _) in zip(bars, items):
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.02) * span,
                    f"{v:+.1f}%\nSharpe {s['sharpe']:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=9, color=TEXT)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(x, [n for n, _, _ in items], color=MUTED)
        ax.set_title(sub, loc="left", color=MUTED, fontsize=10)
        lo, hi = min(vals + [0]), max(vals + [0])
        ax.set_ylim(lo - 0.25 * span, hi + 0.25 * span)
    axes[0].set_ylabel("연수익률 (%, 비용 후)", color=MUTED)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=13)
    fig.text(0.01, 0.01, "공매도 금지 기간의 롱숏 수익은 실제로는 실행할 수 없었던 모의 결과입니다. "
             "KOSPI·유니버스 동일가중은 시장 상승을 그대로 받는 롱온리 기준선이라 목표치가 아닙니다.",
             fontsize=8.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, save)
    return fig, axes


def plot_importance(share: pd.DataFrame, title="LightGBM 입력 알파 중요도", save=None):
    """LightGBM이 각 입력 알파에 얼마나 기댔나 (gain 비중, 모델별 막대).

    share: 행 = 입력 알파, 열 = 모델 이름, 값 = 중요도 비중(0~1, 열마다 합 1)
    """
    set_korean_font()
    share = share.loc[share.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    y = np.arange(len(share))
    h = 0.8 / share.shape[1]
    for i, ((name, col), color) in enumerate(zip(share.items(), SERIES)):
        bars = ax.barh(y + (i - (share.shape[1] - 1) / 2) * h, col * 100, h * 0.95, color=color,
                       label=name, edgecolor=SURFACE)
        for b in bars:
            ax.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2, f"{b.get_width():.0f}%",
                    va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, share.index, color=MUTED)
    ax.set_xlabel("중요도 비중 (%, 모델마다 합 100%)", color=MUTED)
    ax.set_title(title, loc="left", color=TEXT, fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _save(fig, save)
    return fig, ax
