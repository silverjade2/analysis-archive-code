"""그림 5장. 값은 outputs/results 의 CSV에서 읽기만 함"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import CHANGE_WIN, FALL, LIFT, RES, SPOT_R, STATION_R

SHORT = {"넘어짐 감지 기준": "감지 기준", "관제 알림 등급 (넘어짐)": "알림 등급"}
MAP_BG = "#f7f7f8"


def pct(v):
    """0.09 -> 9%, 0.282 -> 28.2% (글의 표와 같은 자리수)"""
    return f"{v * 100:.1f}".rstrip("0").rstrip(".") + "%"


def times(v):
    """5.0 -> 5배, 1.05 -> 1.05배"""
    return f"{v:.2f}".rstrip("0").rstrip(".") + "배"


def main_change(eff):
    """넘어짐 알림이 가장 크게 바뀐 변경 (v3)"""
    return eff.loc[(np.log(eff[f"{FALL}_ratio"]).abs()).idxmax()]


def fig1():
    wk = pd.read_csv(RES / "weekly_rate.csv", parse_dates=["week"])
    eff = pd.read_csv(RES / "change_effect.csv", parse_dates=["date"])
    big = main_change(eff)
    fig, ax = plt.subplots(figsize=(ss.W, 3.9))
    win = pd.Timedelta(days=CHANGE_WIN)
    ax.axvspan(big["date"] - win, big["date"] + win, ymax=0.82, color=ss.LIGHT, alpha=0.55, lw=0)
    ax.text(big["date"] - win / 2, 122, "앞뒤\n28일", ha="center", va="center", fontsize=10, color=ss.MUTED)
    mid = wk["week"] + pd.Timedelta(days=3.5)
    ax.plot(mid, wk[FALL], color=ss.RED, lw=2.4)
    ax.plot(mid, wk[LIFT], color=ss.BLUE, lw=2.4)

    top = 285
    for _, r in eff.iterrows():
        on = r["date"] == big["date"]
        ax.plot([r["date"]] * 2, [0, top], color=ss.DARK if on else ss.GRAY, ls="-" if on else "--", lw=1.2, zorder=1)
        ax.annotate(
            f"{SHORT[r['item']]}\n{r['before']} → {r['after']}",
            (r["date"], top),
            xytext=(5, 0),
            textcoords="offset points",
            va="top",
            fontsize=10,
            color=ss.DARK if on else ss.MUTED,
            fontweight="bold" if on else "normal",
        )

    # 배수 두 개를 같은 자리에 위아래로 둬서 바로 비교
    x = big["date"] + pd.Timedelta(days=5)
    for code, color, y, note, dy in [(FALL, ss.RED, 132, "기준 바뀜", 0), (LIFT, ss.BLUE, 57, "기준 그대로", 8)]:
        ax.text(x, y, times(big[f"{code}_ratio"]), color=color, fontsize=17, fontweight="bold", va="center")
        ax.text(
            x,
            y - 21,
            f"{big[f'{code}_before']:.0f} → {big[f'{code}_after']:.0f}",
            color=color,
            fontsize=10.5,
            va="center",
        )
        ax.annotate(
            f"{code} 알림\n({note})",
            (mid.iloc[-1], wk[code].iloc[-1]),
            xytext=(6, dy),
            textcoords="offset points",
            va="center",
            color=color,
            fontweight="bold",
        )
    ax.set_ylim(0, top)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_xlim(wk["week"].iloc[0], wk["week"].iloc[-1] + pd.Timedelta(days=50))
    ax.set_xticks(pd.date_range("2025-02-01", "2025-11-01", freq="MS"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-m월"))
    ss.head(ax, unit="가동 1,000일당 알림 수 (주별)")
    ss.save(fig, "fig1_change")


def fig2():
    # 하루에 몰린 반복은 알림의 1.1%라 표에만 두고, 비교할 두 형태를 크게
    tt = pd.read_csv(RES / "location_types.csv").set_index("type")
    ex = pd.read_csv(RES / "location_examples.csv")
    size = pd.read_csv(RES / "location_size.csv").set_index("type")
    kinds = {"스테이션 근처": (0.75, 1.5, "left"), "스테이션 밖, 여러 날": (0.95, -4.35, "right")}
    ex = ex[ex["example"].isin(kinds)]
    lim = 5
    fig, axes = plt.subplots(1, 2, figsize=(ss.W, 4.1), sharex=True, sharey=True, layout="compressed")
    for ax, (t, (tx, ty, ha)) in zip(axes, kinds.items()):
        g = ex[ex["example"] == t]
        own = g["type"] == t
        ax.set_facecolor(MAP_BG)
        ax.add_patch(plt.Circle((0, 0), STATION_R, fill=False, ls="--", lw=1.2, color=ss.DARK, zorder=4))
        ax.text(0, -0.72, "스테이션", ha="center", va="top", fontsize=10)
        ax.scatter(g.loc[~own, "x"], g.loc[~own, "y"], s=20, color=ss.GRAY, lw=0)
        ax.scatter(g.loc[own, "x"], g.loc[own, "y"], s=30, color=ss.RED, alpha=0.8, ec="white", lw=0.4, zorder=3)
        # 글자는 이 형태에서 가장 큰 자리 (location_size), 선은 색 점이 가장 빽빽한 곳으로
        xy = g.loc[own, ["x", "y"]].to_numpy()
        cx, cy = xy[(np.hypot(*(xy[:, None] - xy[None]).T) <= SPOT_R).sum(0).argmax()]
        b = size.loc[t]
        state = {1.0: "모두 충전 · 대기 중", 0.0: "모두 주행 중"}[b["max_still"]]
        ax.annotate(
            f"{b['max_days']:.0f}일 동안 {b['max_alerts']:.0f}건\n{state}",
            (cx, cy),
            xytext=(tx, ty),
            ha=ha,
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=ss.RED,
            arrowprops={"arrowstyle": "-", "color": ss.RED, "lw": 1, "shrinkB": 5},
        )
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ss.head(ax, f"{t} 반복", f"주행 중에 난 알림 {pct(tt.loc[t, 'driving_share'])}")
    ax = axes[0]
    ax.plot([-4.6, -3.6], [-4.5, -4.5], color=ss.DARK, lw=2)
    ax.text(-3.4, -4.5, "1 m", va="center", fontsize=10)
    ax.scatter([0.4], [-4.5], s=20, color=ss.GRAY, lw=0)
    ax.text(0.7, -4.5, "같은 기기의 나머지 알림", va="center", fontsize=10)
    ss.save(fig, "fig2_location")


def fig3():
    allm = pd.read_csv(RES / "alert_type_model.csv")
    a_share = pd.read_csv(RES / "alert_type_data.csv").iloc[0]["test_a_share"]
    names = [
        "시각대 + 요일\n(비교 기준)",
        "로지스틱 회귀\n(전체 feature)",
        "HistGradientBoosting\n(전체 feature)",
        "HistGradientBoosting\n(시각대, 요일 뺌)",
    ]
    base = allm.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(ss.W, 3.5), sharey=True)
    panels = [("pr_auc", "diff_lo", "diff_hi", "PR-AUC"), ("p_top10", "diff10_lo", "diff10_hi", "상위 10% 정밀도")]
    for ax, (col, lo_c, hi_c, label) in zip(axes, panels):
        ax.axvline(a_share, color=ss.MUTED, ls="--", lw=1.2, zorder=1)
        ax.axvline(base[col], color=ss.DARK, lw=1.2, zorder=1)
        for i, r in allm.iterrows():
            color = ss.DARK if i == 0 else ss.RED if i == len(allm) - 1 else ss.BLUE
            if i:
                # 구간은 기준과의 차이라 기준 값만큼 옮겨 같은 축에 둠
                ax.plot(
                    base[col] + r[[lo_c, hi_c]].astype(float),
                    [i, i],
                    color=color,
                    lw=4,
                    alpha=0.45,
                    solid_capstyle="butt",
                )
            ax.plot(r[col], i, "o", color=color, ms=5.5, mew=0, zorder=3)
            right = base[col] + r[hi_c] + (0.01 if i else 0.018)
            ax.text(right, i, f"{r[col]:.4f}", va="center", color=color, fontweight="bold")
        ax.set_xlim(0, 0.49)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.set_ylim(len(allm) - 0.5, -0.95)
        ax.text(a_share + 0.008, -0.72, f"A 비율 {a_share:.2%}", color=ss.MUTED, va="center", fontsize=10)
        ax.set_yticks(range(len(allm)), names)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ss.head(ax, label)
    ss.save(fig, "fig3_alert_type")


def fig4():
    bk = pd.read_csv(RES / "change_buckets.csv").set_index("bucket")
    big = main_change(pd.read_csv(RES / "change_effect.csv", parse_dates=["date"]))
    rows = [
        (y, name, bk.loc[k, "per_1000_before"], bk.loc[k, "per_1000_after"], bk.loc[k, "increase_share"], color)
        for y, name, k, color in [
            (0, "1분 안 정상 복귀", "1분 안", ss.RED),
            (1, "1 ~ 5분 멈춤", "1 ~ 5분", ss.RED),
            (2, "5분 넘게 멈춤", "5분 넘게", ss.RED),
            (4.4, "A 판정 (두 코드)", "A 판정", ss.BLUE),
        ]
    ]
    rows.insert(3, (3.4, f"{LIFT} 알림 전체", big[f"{LIFT}_before"], big[f"{LIFT}_after"], np.nan, ss.BLUE))
    fig, ax = plt.subplots(figsize=(ss.W, 4.1))
    h = 0.36
    for y, _, b, a, share, color in rows:
        ax.barh(y - h / 2, b, height=h, color=ss.GRAY)
        ax.barh(y + h / 2, a, height=h, color=color)
        ax.text(b + 2, y - h / 2, f"{b:.1f}", va="center", fontsize=10, color=ss.MUTED)
        ax.text(a + 2, y + h / 2, f"{a:.1f}", va="center", fontsize=10.5, color=color, fontweight="bold")
        ax.text(212, y, times(a / b), va="center", ha="right", fontweight="bold", color=color)
        ax.text(258, y, "-" if np.isnan(share) else pct(share), va="center", ha="right", color=ss.DARK)
    ax.text(rows[0][2] + 20, -h / 2, "변경 전 28일", va="center", fontsize=10, color=ss.MUTED)
    ax.text(6, h / 2, "변경 뒤 28일", va="center", fontsize=10, color="white", fontweight="bold")
    ax.text(212, -0.75, "배수", ha="right", va="center", fontsize=10, color=ss.MUTED)
    ax.text(258, -0.75, "증가분의 몫", ha="right", va="center", fontsize=10, color=ss.MUTED)
    ax.axhline(2.7, color=ss.LIGHT, lw=1)
    ax.set_yticks([r[0] for r in rows], [r[1] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(4.95, -1)
    ax.set_xlim(0, 260)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ss.head(ax, unit=f"가동 1,000일당 알림 수. 위 세 줄은 {FALL} 알림을 정상 복귀까지 걸린 시간으로 나눈 것")
    ss.save(fig, "fig4_recovery")


def fig5():
    hr = pd.read_csv(RES / "alert_type_by_hour.csv")
    mean = pd.read_csv(RES / "alert_type_data.csv").iloc[0]["a_share"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(ss.W, 4.6), sharex=True, height_ratios=[2.3, 1])
    late = hr["hour"] >= 18
    ax.bar(hr["hour"], hr["a_share"], width=0.78, color=np.where(late, ss.RED, ss.BLUE))
    for _, r in hr[hr["hour"].isin([18, 21, 23])].iterrows():
        ax.text(r["hour"] + 0.39, r["a_share"] + 0.012, pct(r["a_share"]), ha="right", color=ss.RED, fontweight="bold")
    day = hr[(hr["hour"] >= 9) & (hr["hour"] <= 16)]["a_share"]
    ax.plot([8.6, 16.4], [0.135, 0.135], color=ss.BLUE, lw=1.2)
    ax.text(
        12.5,
        0.155,
        f"9 ~ 16시 {day.min():.1%} ~ {day.max():.1%}",
        ha="center",
        va="bottom",
        color=ss.BLUE,
        fontsize=10.5,
    )
    ax.axhline(mean, color=ss.DARK, ls="--", lw=1)
    ax.text(2.6, mean + 0.012, f"전체 {pct(mean)}", va="bottom", fontsize=10)
    ax.set_ylim(0, 0.68)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ss.head(ax, "A 판정 비율")

    ax2.bar(hr["hour"], hr["alerts"], width=0.78, color=ss.GRAY)
    last = hr.iloc[-1]
    ax2.text(last["hour"], 700, f"{last['alerts']:.0f}건", ha="center", fontsize=10)
    ax2.set_yticks([0, 2000, 4000])
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 23], [f"{h}시" for h in [0, 3, 6, 9, 12, 15, 18, 21, 23]])
    ax2.set_xlim(-0.6, 23.7)
    ss.head(ax2, "알림 수")
    ss.save(fig, "fig5_hour")


def main():
    ss.setup()
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()


if __name__ == "__main__":
    main()
