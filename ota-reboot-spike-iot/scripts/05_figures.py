"""그림 5장. 값은 outputs/results의 CSV. fig5의 길이 구간만 data/sessions.csv에서 집계 (창 15분은 04와 같음)"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import DATA, RES, robust_z

Z_CUT = 3.0  # 03과 같은 값

d = pd.read_csv(RES / "daily_startdate.csv", parse_dates=["dt"])
m = pd.read_csv(RES / "daily_midnight.csv", parse_dates=["dt"])
ota, normal = d[d.is_ota == 1], d[d.is_ota == 0]


def md(t):
    return f"{t.month}/{t.day}"


def month_axis(ax):
    ax.set_xlim(d.dt.min() - pd.Timedelta(days=2), d.dt.max() + pd.Timedelta(days=2))
    ax.set_xticks(pd.to_datetime(["2025-06-02", "2025-07-01", "2025-08-01", "2025-09-01"]))
    ax.set_xticklabels(["6월", "7월", "8월", "9월"])


def side(ax, y, s, color=ss.MUTED, dy=0):
    ax.annotate(
        s,
        (1, y),
        xytext=(6, dy),
        textcoords="offset points",
        xycoords=("axes fraction", "data"),
        va="center",
        color=color,
    )


def fig1():
    med = normal.off_n.median()
    # 03은 전체 105일로 z를 냄
    cut = np.median(d.off_n) + Z_CUT * np.median(np.abs(d.off_n - np.median(d.off_n))) * 1.4826
    fig, (a, b) = plt.subplots(2, 1, figsize=(ss.W, 4.9), sharex=True, height_ratios=[1.35, 1])
    for ax, col, base in [(a, "off_n", med), (b, "off_ratio", normal.off_ratio.median())]:
        ax.axhline(base, color=ss.GRAY, lw=1)
        ax.plot(d.dt, d[col], color=ss.BLUE, lw=1.3)
        ax.scatter(ota.dt, ota[col], color=ss.RED, s=42, zorder=3)
    a.axhline(cut, color=ss.MUTED, lw=1, ls=(0, (4, 3)))
    for r in ota.itertuples():
        a.annotate(
            f"OTA {md(r.dt)}\n{r.off_n / med:.2f}배",
            (r.dt, r.off_n),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=ss.RED,
            fontweight="semibold",
        )
        b.annotate(
            f"{r.off_ratio:.3f}",
            (r.dt, r.off_ratio),
            xytext=(0, -9),
            textcoords="offset points",
            ha="center",
            va="top",
            color=ss.RED,
            fontweight="semibold",
        )
    side(a, med, f"평소 중앙값\n{med:.0f}대", dy=-4)
    side(a, cut, f"robust z {Z_CUT:.0f}", dy=3)
    side(b, normal.off_ratio.median(), f"평소 중앙값\n{normal.off_ratio.median():.3f}")
    a.set_ylim(0, 1000)
    a.set_yticks(range(0, 1000, 200))
    b.set_ylim(0, 0.55)
    b.set_yticks([0, 0.2, 0.4])
    ss.head(a, "off_n", "고정 모드만 쓴 기기 수")
    ss.head(b, "off_ratio", "활성 기기 중 이동 기능을 쓴 비중")
    month_axis(b)
    ss.save(fig, "fig1_daily_offn_ota")


def fig2():
    hp = pd.read_csv(RES / "start_hour_profile.csv")
    peak = int(ota.mode_hour.iloc[0])
    tops = [0.24, 0.6]  # 높이 비율을 같이 맞춰 두 패널의 1%가 같은 길이
    fig, axes = plt.subplots(2, 1, figsize=(ss.W, 4.6), sharex=True, height_ratios=tops)
    for ax, col, name, top in zip(
        axes, ["normal", "spike"], [f"평소 {len(normal)}일", f"스파이크일 {len(ota)}일"], tops
    ):
        ax.bar(hp.hour, hp[col], width=0.78, color=[ss.RED if h == peak else ss.GRAY for h in hp.hour])
        ax.set_ylim(0, top)
        ax.set_yticks(np.arange(0, top, 0.2))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(axis="y")
        ss.head(ax, name, "그 시각에 첫 고정 세션을 시작한 기기 비율" if ax is axes[0] else "")
    v = hp.set_index("hour")
    a, b = axes
    a.text(9.6, 0.15, f"9시 {v.normal[9]:.0%} (매일 9시에 켜지는 스케줄 기기 포함)", va="center", color="#3f3f46")
    a.text(peak, v.normal[peak] + 0.008, f"{v.normal[peak]:.0%}", ha="center", va="bottom", color=ss.RED)
    b.text(
        peak + 0.7,
        v.spike[peak] - 0.01,
        f"{peak}시 {v.spike[peak]:.0%}\nOTA 배포 시각",
        ha="left",
        va="top",
        color=ss.RED,
        fontweight="semibold",
        fontsize=11.5,
    )
    b.set_xticks(range(0, 24, 3))
    b.set_xticklabels([f"{h}시" for h in range(0, 24, 3)])
    b.set_xlim(-0.7, 23.7)
    ss.save(fig, "fig2_start_hour_profile")


def fig3():
    sens = pd.read_csv(RES / "threshold_sensitivity.csv").query("attribution == 'startdate'").set_index("threshold")
    lo, hi = normal.mode_share.max(), ota.mode_share.min()
    ok = sens[(sens.index > lo) & (sens.index < hi)]
    assert (ok.tp == len(ota)).all() and (ok.fp == 0).all()
    fig, ax = plt.subplots(figsize=(ss.W, 3.9))
    ax.axhspan(lo, hi, color="#f4f4f5", lw=0)
    ax.axhline(0.5, color=ss.DARK, lw=1, ls=(0, (4, 3)))
    ax.scatter(normal.dt, normal.mode_share, color=ss.GRAY, s=16)
    hit = ota[ota.mode_share >= 0.5]
    miss = ota[ota.mode_share < 0.5]
    ax.scatter(hit.dt, hit.mode_share, color=ss.RED, s=52, zorder=3)
    ax.scatter(miss.dt, miss.mode_share, facecolor="white", edgecolor=ss.RED, linewidth=1.8, s=52, zorder=3)
    for r in ota.itertuples():
        up = r.mode_share >= 0.5
        ax.annotate(
            f"OTA {md(r.dt)}\n{r.mode_share:.3f}" + ("" if up else " 놓침"),
            (r.dt, r.mode_share),
            xytext=(0, 9 if up else -9),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            color=ss.RED,
            fontweight="semibold",
        )
    ax.text(
        d.dt.min(),
        (lo + hi) / 2,
        f"빈 구간 {lo:.3f} ~ {hi:.3f}\n임계를 이 안에 두면 OTA일 {len(ota)}개 모두 검출, 오탐 0",
        va="center",
        color="#3f3f46",
    )
    ax.text(d.dt.min(), lo - 0.085, f"평소 {len(normal)}일, 최대 {lo:.3f}", va="center", color=ss.MUTED)
    side(ax, 0.5, f"임계 0.5\n{sens.tp[0.5]} / {len(ota)} 검출", ss.DARK)
    ax.set_ylim(0, 0.63)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ss.head(ax, unit="집중 비율 (첫 고정 세션이 가장 많이 몰린 시각의 기기 비율)")
    month_axis(ax)
    ss.save(fig, "fig3_mode_share_threshold")


def fig4():
    c = pd.read_csv(RES / "carryover_comparison.csv", parse_dates=["ota_dt"])
    fig, axes = plt.subplots(2, 1, figsize=(ss.W, 4.9), sharex=True)
    for ax, key, day, name in [(axes[0], "startdate", d, "시작일 귀속"), (axes[1], "midnight", m, "자정 분할")]:
        base = day[day.is_ota == 0].off_n
        z = pd.Series(robust_z(day.off_n.to_numpy()), index=day.dt)
        ax.axvspan(base.min(), base.max(), color=ss.LIGHT, lw=0)
        ax.axvline(base.median(), color=ss.MUTED, lw=1.4)
        g = c[c.attribution == key].reset_index(drop=True)
        for i, r in g.iterrows():
            found = r.detected_as_spike == 1
            ax.plot([base.median(), r.off_n], [i, i], color=ss.RED, lw=2.4, solid_capstyle="butt", zorder=2)
            ax.scatter(
                r.off_n, i, s=58, zorder=3, facecolor=ss.RED if found else "white", edgecolor=ss.RED, linewidth=1.8
            )
            ax.annotate(
                f"{r.off_n_multiple:.2f}배" + ("" if found else f"  검출 안 됨 (robust z {z[r.ota_dt]:.2f})"),
                (r.off_n, i),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=ss.RED,
                fontweight="semibold",
            )
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels([f"OTA {md(t)}" for t in g.ota_dt])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(g) - 0.4, -0.6)
        ss.head(
            ax,
            f"{name}: 평소 중앙값 {base.median():.0f}대",
            f"회색 띠는 평소 {len(base)}일의 범위 ({base.min()} ~ {base.max()}대)",
        )
    axes[1].set_xlim(300, 1000)
    axes[1].set_xticks(range(300, 1000, 100))
    axes[1].set_xlabel("off_n (대)")
    ss.save(fig, "fig4_midnight_vs_startdate")


def fig5():
    sess = pd.read_csv(DATA / "sessions.csv", parse_dates=["start"])
    days = pd.read_csv(DATA / "ota_days.csv", parse_dates=["ota_dt"])
    fixed = sess[sess.kind == "fixed"]
    w = []
    for r in days.itertuples():
        t = r.ota_dt + pd.Timedelta(hours=int(r.ota_hour))
        w.append(fixed[(fixed.start >= t) & (fixed.start < t + pd.Timedelta(minutes=15))])
    w = pd.concat(w)
    bins = [0, 30, 60, 120, 240, 480, 1440, 2880, 5760, np.inf]
    names = ["30분\n이하", "~1시간", "~2시간", "~4시간", "~8시간", "~1일", "~2일", "~4일", "4일\n초과"]
    fig, axes = plt.subplots(2, 1, figsize=(ss.W, 4.7), sharex=True, sharey=True)
    for ax, src, name, color in [
        (axes[0], "ota_resume", "경로 1 재개", ss.BLUE),
        (axes[1], "ota_lmk", "경로 2 오류 가동", ss.RED),
    ]:
        x = w[w.truth_source == src].duration_min
        share = pd.cut(x, bins, include_lowest=True).value_counts(sort=False, normalize=True).to_numpy()
        ax.bar(range(len(share)), share, width=0.82, color=color)
        for i, v in enumerate(share):
            ax.text(i, v + 0.012, "1% 미만" if 0 < v < 0.005 else f"{v:.0%}", ha="center", va="bottom", color="#3f3f46")
        ax.axvline(2.5, color=ss.DARK, lw=1, ls=(0, (4, 3)))
        ax.annotate(
            f"2시간 안에 끝난 세션 {(x <= 120).mean():.0%}",
            (2.5, 0.62),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontweight="semibold",
            fontsize=11.5,
        )
        ax.set_ylim(0, 0.68)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ss.head(ax, f"{name} ({len(x):,}건)")
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names)
    axes[1].tick_params(axis="x", length=0)
    axes[1].set_xlabel("세션 길이")
    ss.save(fig, "fig5_ota_session_paths")


if __name__ == "__main__":
    ss.setup()
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
