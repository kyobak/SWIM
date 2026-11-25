"""그래프 모음: 실험 결과를 노션·대시보드에 넣을 그림으로 만든다. (담당: 박지성)

계획서 4-1 '핵심 그래프 5장' 중 지금 만들 수 있는 것부터 담는다.
  ① plot_cumulative       누적 수익 곡선 (알파 vs 베이스라인)
  ② plot_sharpe_bars      알파별 학습 vs 검증 Sharpe 막대 (log.csv 사용)
  ·  plot_corr_heatmap    알파끼리 수익 상관 (4주차 '상관 0.7 미만' 확인용)
  ③ 단순 분할 vs walk-forward(RQ2), ④ 동일가중 vs LightGBM, ⑤ 거래비용 민감도는 다음 PR에서 추가한다.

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

# ── 색 규칙 ─────────────────────────────────────────────
# 알파(시리즈)는 이 순서대로 고정 배정한다. 순서가 색약 구분을 보장하므로 바꾸지 않는다.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# 베이스라인(KOSPI·동일가중)은 알파와 헷갈리지 않게 회색 계열 점선으로 그린다.
BASELINE = {"KOSPI": "#52514e", "동일가중": "#9a9890"}
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
# 상관 히트맵: 파랑(-1) ↔ 회색(0) ↔ 빨강(+1)
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"])


def set_korean_font():
    """그래프 한글 깨짐 방지. Windows·Mac·리눅스에서 쓸 수 있는 한글 글꼴을 찾아 설정한다."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Noto Serif CJK KR"]:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False      # 마이너스(-) 기호 깨짐 방지


def _style(ax):
    """눈에 덜 띄는 축·격자 (데이터가 주인공이 되도록)."""
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, save):
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / save, dpi=150, bbox_inches="tight", facecolor=SURFACE)


def plot_cumulative(alphas: dict, baselines: dict = None, title="누적 수익", log_scale=True, save=None):
    """① 누적 수익 곡선: 처음 1원이 시간이 지나며 얼마가 됐는지.

    alphas:    {"A301": 하루 수익률 Series, ...}  ← report(..., log=False)["daily_returns"]
    baselines: {"KOSPI": Series, "동일가중": Series} ← src.baseline의 kospi_buy_hold(), equal_weight_universe()
               회색 점선으로 표시
    검증 구간(2022~2023)은 옅은 배경으로 표시한다.
    """
    if len(alphas) > len(SERIES):
        raise ValueError(f"알파는 한 그림에 {len(SERIES)}개까지. 나머지는 그림을 나눠 그리세요.")
    set_korean_font()
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor=SURFACE)
    _style(ax)

    for (name, daily), color in zip(alphas.items(), SERIES):
        wealth = (1 + daily.fillna(0)).cumprod()
        ax.plot(wealth.index, wealth.values, color=color, linewidth=2, label=name)
    for name, daily in (baselines or {}).items():
        wealth = (1 + daily.fillna(0)).cumprod()
        ax.plot(wealth.index, wealth.values, color=BASELINE.get(name, MUTED),
                linewidth=1.5, linestyle="--", label=name)

    ax.axvspan(pd.Timestamp(config.VALID[0]), pd.Timestamp(config.VALID[1]), color=GRID, alpha=0.5, lw=0)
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
    ax.set_title(title, loc="left", color=TEXT, fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("처음 1원이 얼마가 됐나", color=MUTED)
    ax.legend(frameon=False, fontsize=9, ncol=min(4, len(alphas) + len(baselines or {})))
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


def plot_sharpe_bars(log: pd.DataFrame = None, ids=None, cost=None, title="학습 vs 검증 Sharpe", save=None):
    """② 알파별 학습 Sharpe와 검증 Sharpe를 나란히 비교 (성과가 얼마나 줄었나 = 과적합 신호).

    log:  load_log() 결과. 없으면 자동으로 읽는다.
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
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(log) + 2), 4.5), facecolor=SURFACE)
    _style(ax)

    x = np.arange(len(log))
    width = 0.38
    for i, (col, label) in enumerate([("train_sharpe", "학습"), ("valid_sharpe", "검증")]):
        ax.bar(x + (i - 0.5) * (width + 0.02), log[col], width=width, color=SERIES[i],
               label=label, edgecolor=SURFACE, linewidth=1)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, log["id"], color=MUTED)
    ax.set_title(title, loc="left", color=TEXT, fontsize=13)
    ax.set_ylabel("Sharpe", color=MUTED)
    ax.legend(frameon=False, fontsize=9)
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
