"""그림 8장. 값은 outputs/results 의 CSV에서 읽음

CSV에 없는 값은 셋. 달별 멈춤 비율(fig2)과 상담 기준선 1.5 x C(fig5)는 CSV 열끼리 계산하고,
코드 분리 전후 사건 수(fig1)는 incidents.csv 에서 셈
"""

import numpy as np
import pandas as pd
import sitestyle as ss
from common import K_DAYS, RES, SPLIT, TYPE_NAME, TYPE_ORDER
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

# 유형 색은 모든 그림에서 같음. D는 말할 수 없는 칸이라 가장 옅게
TYPE_COLOR = {"A": ss.RED, "B": ss.BLUE, "C": ss.GRAY, "D": ss.LIGHT}
ON_COLOR = {"A": "white", "B": "white", "C": ss.DARK, "D": ss.DARK}
PCT = FuncFormatter(lambda v, _: f"{v:.0%}")


def bare(ax, *sides):
    """값 라벨이 있는 그림에서 축선과 눈금을 뺌"""
    for s in sides:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def rules(ax, x0, x1, ys):
    """눈금선을 데이터 끝에서 끊음. 오른쪽 이름 글자 뒤로 지나가지 않게"""
    ax.set_yticks(ys)
    ax.yaxis.set_major_formatter(PCT)
    ax.hlines(ys[1:], x0, x1, color=ss.LIGHT, lw=0.8, zorder=0)
    ax.spines["bottom"].set_bounds(x0, x1)


def months(ax, m, n=None):
    ax.set_xticks(range(len(m)))
    names = [f"{int(s[5:])}월" for s in m]
    ax.set_xticklabels(names if n is None else [f"{a}\n{b:,}" for a, b in zip(names, n)])


def fig1():
    share = pd.read_csv(RES / "type_share.csv").set_index("type")
    sens = pd.read_csv(RES / "type_sensitivity.csv").set_index(["pre_drive_min", "post"])
    per = pd.read_csv(RES / "type_by_period.csv").set_index("period")
    ts = pd.read_csv(RES / "incidents.csv", usecols=["ts"], parse_dates=["ts"])["ts"]
    before = int((ts < SPLIT).sum())
    rows = [
        (0, f"전체 {share['n'].sum():,}건", share["share"]),
        (1.35, "직전 주행 창 10분", sens.loc[(10, "1~6시간")]),
        (2.15, "직전 주행 창 60분", sens.loc[(60, "1~6시간")]),
        (2.95, "뒤 멈춤 창 1~3시간", sens.loc[(30, "1~3시간")]),
        (4.3, f"코드 분리 전 {before:,}건", per.loc["분리 전"]),
        (5.1, f"코드 분리 뒤 {len(ts) - before:,}건", per.loc["분리 뒤"]),
    ]
    fig, ax = plt.subplots(figsize=(ss.W, 3.7))
    for y, _, s in rows:
        left = 0.0
        for t in TYPE_ORDER:
            v = float(s[t])
            ax.barh(y, v, left=left, color=TYPE_COLOR[t], edgecolor="white", height=0.66)
            bold = "semibold" if t == "A" else "normal"
            ax.text(left + v / 2, y, f"{v:.1%}", ha="center", va="center", color=ON_COLOR[t], fontweight=bold)
            left += v
    edge = np.cumsum([0, *share["share"]])
    top = -0.5
    ax.text(edge[1], top, TYPE_NAME["A"], ha="right", va="bottom", color=ss.RED, fontweight="semibold")
    ax.text(edge[1] + 0.02, top, "B 주행 실패 뒤\n유저 개입", va="bottom", color=ss.BLUE, fontweight="semibold")
    ax.text(edge[2] + 0.005, top, TYPE_NAME["C"], va="bottom", color=ss.MUTED, fontweight="semibold")
    ax.text(edge[3] + 0.005, top, TYPE_NAME["D"], va="bottom", color=ss.MUTED, fontweight="semibold")
    ax.set_yticks([r[0] for r in rows], [r[1] for r in rows])
    ax.set_ylim(5.5, -1.3)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    bare(ax, "left", "bottom")
    ss.save(fig, "fig1_type_share")


def fig2():
    m = pd.read_csv(RES / "a_signal_monthly.csv")
    x = np.arange(len(m))
    real, usual = m["stopped"] / m["pre_run"], m["expected"] / m["pre_run"]
    fig, ax = plt.subplots(figsize=(ss.W, 3.8))
    ax.vlines(x, usual, real, color=ss.LIGHT, lw=5, zorder=1)
    ax.plot(x, usual, "o", ms=7, color=ss.GRAY)
    ax.hlines(usual * 2, x - 0.27, x + 0.27, color=ss.DARK, lw=1.6, zorder=3)
    ax.plot(x, real, "o", ms=9, color=ss.RED, zorder=4)
    for xi, v, r in zip(x, real, m["ratio"]):
        ax.annotate(
            f"{r:.1f}배",
            (xi, v),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=ss.RED,
            fontweight="semibold",
        )
    end = x[-1] + 0.45
    ax.text(end, real.iloc[-1], "알림 뒤 실제", va="center", color=ss.RED, fontweight="semibold")
    ax.text(end, usual.iloc[-1] * 2, "평소의 2배 (기준)", va="center", color=ss.DARK)
    ax.text(end, usual.iloc[-1], "평소", va="center", color=ss.MUTED)
    ax.set_xlim(-0.5, x[-1] + 2.5)
    ax.set_ylim(0, 0.3)
    rules(ax, -0.5, x[-1] + 0.4, [0, 0.1, 0.2, 0.3])
    months(ax, m["month"], m["pre_run"])
    # 눈금 글자 둘째 줄 높이
    ax.annotate("사건 수", (end, 0), xytext=(0, -21.5), textcoords="offset points", va="center", color=ss.MUTED)
    bare(ax, "left")
    ss.head(ax, unit="1~6시간 뒤 멈춰 있던 비율 (직전에 가동 중이던 사건)")
    ss.save(fig, "fig2_a_signal")


def fig3():
    c = pd.read_csv(RES / "recurrence_curve.csv")
    s = pd.read_csv(RES / "recurrence_summary.csv").iloc[0]
    base, long_run, hit = s["base_rate"], s["long_run_rate"], int(s["k_by_long_run"])
    fig, ax = plt.subplots(figsize=(ss.W, 4.3))
    ax.set_yscale("log")
    ax.axhline(base, color=ss.BLUE, lw=1.6, ls="--")
    ax.axhline(long_run, color=ss.DARK, lw=1, ls=":")
    ax.vlines(14, 1.9, 60, color=ss.GRAY, lw=1)
    ax.vlines(K_DAYS, 1.9, 60, color=ss.DARK, lw=1.2)
    ax.scatter(c["day"], c["rate"], s=13, color=ss.GRAY, zorder=2)
    ax.plot(c["day"], c["rate_7d"], color=ss.RED, lw=2.4, zorder=3)
    ax.plot(hit, c.set_index("day").loc[hit, "rate_7d"], "o", ms=7, color=ss.RED, mec="white", zorder=4)

    ax.text(0.6, base * 0.95, f"평소 발생률 {base:.1f}", va="top", color=ss.BLUE, fontweight="semibold")
    ax.text(0.6, long_run * 0.95, f"경과 31~60일 평균 {long_run:.1f}", va="top", color=ss.DARK)
    ax.text(14, 64, "K 14일\n(1편)", ha="center", va="bottom", color=ss.MUTED)
    ax.text(K_DAYS, 64, f"K {K_DAYS}일\n(이 글)", ha="center", va="bottom", color=ss.DARK, fontweight="semibold")
    ax.plot([hit + 0.5, 38.5], [7.6, 20], color=ss.RED, lw=0.8)
    ax.text(37, 23, f"{hit}일에 처음 {long_run:.1f} 아래", color=ss.RED, va="center")
    ax.text(3, 13, "7일 평균", color=ss.RED, fontweight="semibold", va="center")
    ax.text(2, c["rate"].iloc[0], "점: 하루 재발률", color=ss.MUTED, va="center")
    ax.set_xlim(0, 61)
    ax.set_ylim(1.9, 130)
    ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("직전 A, B 사건 뒤 경과일")
    ss.head(ax, unit="1,000 기기-일당 재발 (로그 눈금)")
    ss.save(fig, "fig3_recurrence")


def fig4():
    n = pd.read_csv(RES / "funnel.csv")["n"].to_list()
    t = pd.read_csv(RES / "type_share.csv").set_index("type")["n"]
    names = ["넘어짐 알림 사건", "A, B 사건", f"기준 시점 (K {K_DAYS}일)"]
    why = [
        None,
        f"C 관리 조작 {t['C']:,}, D 판정 불가 {t['D']:,} 뺌",
        f"앞 사건 뒤 {K_DAYS}일 안 재발 {n[1] - n[2]:,} 뺌",
    ]
    fig, ax = plt.subplots(figsize=(ss.W, 2.5))
    for y, (v, color) in enumerate(zip(n, [ss.GRAY, ss.BLUE, ss.RED])):
        if y:
            ax.barh(y, n[y - 1] - v, left=v, color=ss.LIGHT, height=0.62)
        ax.barh(y, v, color=color, height=0.62)
        tail = f"\n{v / n[y - 1]:.0%}" if y else ""
        ax.text(
            v - 60, y, f"{v:,}{tail}", ha="right", va="center", color="white" if y else ss.DARK, fontweight="semibold"
        )
    ax.text(n[1] + 90, 1, why[1], va="center", color=ss.DARK)
    ax.text(n[1] + 90, 2, why[2], va="center", color=ss.DARK)
    ax.set_yticks(range(3), names)
    ax.invert_yaxis()
    ax.set_xlim(0, n[0])
    ax.set_xticks([])
    bare(ax, "left", "bottom")
    ss.save(fig, "fig4_funnel")


def fig5():
    t = pd.read_csv(RES / "consult_link.csv").set_index(["period", "type"])
    need = pd.read_csv(RES / "consult_a_over_c.csv")["threshold"].iloc[0]
    groups = [("전체", "전체 기간"), ("자동 상담 전", "자동 상담 전 (8월 10일까지)"), ("자동 상담 뒤", "자동 상담 뒤")]
    fig, ax = plt.subplots(figsize=(ss.W, 5.0))
    ticks, labels = [], []
    for g, (p, title) in enumerate(groups):
        y0 = g * 5.3
        ax.text(0, y0 - 0.8, title, va="center", color=ss.DARK, fontweight="semibold")
        for j, typ in enumerate(TYPE_ORDER):
            v, n = t.loc[(p, typ), ["link_rate", "n"]]
            y = y0 + j
            ax.barh(y, v, color=TYPE_COLOR[typ], height=0.76)
            bold = "semibold" if typ in "AC" else "normal"
            ax.text(v - 0.006, y, f"{v:.1%}", ha="right", va="center", color=ON_COLOR[typ], fontweight=bold)
            ax.text(0.745, y, f"{int(n):,}", ha="right", va="center", color=ss.MUTED)
            ticks.append(y)
            labels.append(TYPE_NAME[typ])
        bar = need * t.loc[(p, "C"), "link_rate"]
        ax.vlines(bar, y0 - 0.42, y0 + 0.42, color=ss.DARK, lw=1.6)
        note = "" if g else f" (C의 {need:.1f}배)"
        ax.text(bar + 0.008, y0, f"기준 {bar:.1%}{note}", va="center", color=ss.DARK)
    ax.text(0.745, -0.8, "사건 수", ha="right", va="center", color=ss.MUTED)
    ax.set_yticks(ticks, labels)
    ax.set_ylim(14.1, -1.25)
    ax.set_xlim(0, 0.75)
    ax.set_xticks([])
    bare(ax, "left", "bottom")
    ss.save(fig, "fig5_consult_link")


def fig6():
    m = pd.read_csv(RES / "exposure_monthly.csv")
    m = m[m["month"] >= "2025-02"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(ss.W, 3.5))
    x = np.arange(len(m))
    for col, name, color, text, dy, lw in [
        ("per_1k_days", "달력 기기-일", ss.GRAY, ss.MUTED, 6, 1.8),
        ("per_1k_active", "가동 기기-일", ss.BLUE, ss.BLUE, -8, 1.8),
        ("per_10k_hours", "가동 시간", ss.RED, ss.RED, 0, 2.6),
    ]:
        v = m[col] / m[col].iloc[0]
        ax.plot(x, v, marker="o", ms=4, color=color, lw=lw)
        ax.annotate(
            f"{name} \N{MINUS SIGN}{1 - v.iloc[-1]:.0%}",
            (x[-1], v.iloc[-1]),
            xytext=(9, dy),
            textcoords="offset points",
            va="center",
            color=text,
            fontweight="semibold",
        )
    ax.set_xlim(-0.2, x[-1] + 2.2)
    ax.set_ylim(0.4, 1.04)
    rules(ax, -0.2, x[-1] + 0.1, [0.4, 0.6, 0.8, 1.0])
    months(ax, m["month"])
    bare(ax, "left")
    ss.head(ax, unit="분모별 알림 사건 비율 (2월 = 100%)")
    ss.save(fig, "fig6_exposure")


def fig7():
    b = pd.read_csv(RES / "stop_baseline.csv").groupby("hour")["stop_rate"].agg(["min", "mean", "max"])
    fig, ax = plt.subplots(figsize=(ss.W, 3.2))
    ax.fill_between(b.index, b["min"], b["max"], color=ss.LIGHT, lw=0)
    ax.plot(b.index, b["mean"], color=ss.BLUE, lw=2.4)
    lo, hi = b["mean"].idxmin(), b["mean"].idxmax()
    ax.plot([lo, hi], b.loc[[lo, hi], "mean"], "o", ms=6, color=ss.BLUE)
    kw = {"va": "center", "color": ss.BLUE, "fontweight": "semibold"}
    ax.text(lo, 0.022, f"{lo}시 평균 {b.loc[lo, 'mean']:.1%}", ha="center", **kw)
    ax.text(hi + 1.7, 0.181, f"{hi}시 평균 {b.loc[hi, 'mean']:.1%}", **kw)
    ax.text(10, 0.109, "회색 띠: 달별 최저 ~ 최고", va="center", color=ss.MUTED)
    ax.set_xlim(-0.8, 23.2)
    ax.set_ylim(0, 0.23)
    rules(ax, -0.8, 23.2, [0, 0.05, 0.1, 0.15, 0.2])
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23], [f"{h}시" for h in [0, 4, 8, 12, 16, 20, 23]])
    bare(ax, "left")
    ss.head(ax, unit="그 시각에 가동 중이던 기기가 1~6시간 뒤 꺼져 있을 비율")
    ss.save(fig, "fig7_stop_by_hour")


def fig8():
    e = pd.read_csv(RES / "eval_type_truth.csv").set_index("type")
    kinds = [("fall", "A", "실제 넘어짐"), ("stuck", "B", "주행 실패 뒤 개입"), ("handling", "C", "관리 조작")]
    fig, ax = plt.subplots(figsize=(ss.W, 2.9))
    for y, typ in enumerate(TYPE_ORDER):
        left = 0
        for k, c, _ in kinds:
            v = int(e.loc[typ, k])
            ax.barh(y, v, left=left, color=TYPE_COLOR[c], edgecolor="white", height=0.66)
            if v >= 100:
                ax.text(left + v / 2, y, f"{v:,}", ha="center", va="center", color=ON_COLOR[c], fontweight="semibold")
            left += v
        ax.text(left + 25, y, f"{left:,}건", va="center", color=ss.MUTED)
    for x, (_, c, name) in zip([0, 520, 1230], kinds):
        ax.plot(x + 25, -0.85, "s", ms=8, color=TYPE_COLOR[c], clip_on=False)
        ax.text(x + 70, -0.85, name, va="center", color=ss.DARK)
    ax.set_yticks(range(4), [TYPE_NAME[t] for t in TYPE_ORDER])
    ax.set_ylim(3.45, -1.2)
    ax.set_xlim(0, e.sum(axis=1).max() * 1.13)
    ax.set_xticks([])
    bare(ax, "left", "bottom")
    ss.save(fig, "fig8_type_truth")


def main():
    ss.setup()
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8]:
        f()


if __name__ == "__main__":
    main()
