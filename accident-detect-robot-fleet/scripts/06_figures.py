"""그림 3장. 값은 outputs/results 의 CSV에서 읽기만 함"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import FALL, LIFT, RES, SPOT_R, STATION_R

TYPE_COLOR = {
    "스테이션 근처": ss.BLUE,
    "스테이션 밖, 여러 날": ss.ORANGE,
    "스테이션 밖, 하루": "#ca8a04",
    "반복 아님": ss.LIGHT,
}
BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}  # 값 글자 뒤 0 선 가림
LABEL_AT = {
    "스테이션 근처": (18, 30, "left"),
    "스테이션 밖, 여러 날": (22, -10, "left"),
    "스테이션 밖, 하루": (-22, -10, "right"),
}
SHORT = {"넘어짐 감지 기준": "감지 기준", "관제 알림 등급 (넘어짐)": "알림 등급"}


def fig1():
    wk = pd.read_csv(RES / "weekly_rate.csv", parse_dates=["week"])
    eff = pd.read_csv(RES / "change_effect.csv", parse_dates=["date"])
    bk = pd.read_csv(RES / "change_buckets.csv").set_index("bucket")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.25})
    ax.plot(wk["week"], wk[FALL], color=ss.ORANGE, lw=2, label=f"{FALL} 알림")
    ax.plot(wk["week"], wk[LIFT], color=ss.BLUE, lw=2, label=f"{LIFT} 알림")
    top = wk[FALL].max() * 1.12
    for _, r in eff.iterrows():
        ax.axvline(r["date"], color=ss.MUTED, ls="--", lw=1)
        label = f" {SHORT[r['item']]}\n {r['before']}에서 {r['after']}"
        ax.text(r["date"], top, label, fontsize=8, color=ss.MUTED, va="top")
    ax.set_ylim(0, top * 1.02)
    ax.set_ylabel("가동 1,000일당 알림 (주별)")
    ax.legend(loc="center left")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-m월"))
    ax.set_title(f"감지 기준 v3 뒤 {FALL} 알림만 늘었다")

    names = ["1분 안", "1 ~ 5분", "5분 넘게", "A 판정"]
    x = np.arange(len(names))
    ax2.bar(x - 0.18, bk.loc[names, "per_1000_before"], width=0.36, color=ss.GRAY, label="변경 전 28일")
    ax2.bar(x + 0.18, bk.loc[names, "per_1000_after"], width=0.36, color=ss.ORANGE, label="변경 뒤 28일")
    for i, n in enumerate(names):
        for dx, col in [(-0.18, "per_1000_before"), (0.18, "per_1000_after")]:
            v = bk.loc[n, col]
            ax2.text(i + dx, v + 3, f"{v:.0f}", ha="center", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["1분 안\n정상 복귀", "1 ~ 5분", "5분 넘게", "A 판정\n(두 코드)"])
    ax2.set_ylabel("가동 1,000일당")
    ax2.legend(loc="upper right")
    ax2.set_title(f"{FALL} 알림: 늘어난 것은 대부분 1분 안 복귀")
    ss.save(fig, "fig1_change")


def fig2():
    # 비중은 글의 표에 있어 막대 대신 칸 제목에 두고, 지도 셋을 크게 같은 축척으로
    tt = pd.read_csv(RES / "location_types.csv").set_index("type")
    ex = pd.read_csv(RES / "location_examples.csv")
    size = pd.read_csv(RES / "location_size.csv").set_index("type")
    rep = pd.read_csv(RES / "location_summary.csv").iloc[0]["repeat_share"]
    lim = np.ceil(np.abs(ex[["x", "y"]].to_numpy()).max() * 1.1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), sharex=True, sharey=True)
    for k, (a2, t) in enumerate(zip(axes, list(TYPE_COLOR)[:3])):
        g = ex[ex["example"] == t]
        own = g["type"] == t
        a2.add_patch(plt.Circle((0, 0), STATION_R, fill=False, ls="--", lw=1.2, color=ss.DARK, zorder=2))
        a2.annotate("스테이션", (0, -STATION_R), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=8.5)
        a2.scatter(g.loc[~own, "x"], g.loc[~own, "y"], s=18, color=ss.GRAY, alpha=0.6, lw=0)
        a2.scatter(
            g.loc[own, "x"], g.loc[own, "y"], s=34, color=TYPE_COLOR[t], alpha=0.85, ec="white", lw=0.4, zorder=3
        )
        # 글자는 이 형태에서 가장 큰 자리 (location_size), 선은 색 점이 가장 빽빽한 곳으로
        xy = g.loc[own, ["x", "y"]].to_numpy()
        cx, cy = xy[(np.hypot(*(xy[:, None] - xy[None]).T) <= SPOT_R).sum(0).argmax()]
        big = size.loc[t]
        a2.annotate(
            f"가장 큰 자리\n{big['max_alerts']:.0f}건, {big['max_days']:.0f}일",
            (cx, cy),
            xytext=LABEL_AT[t][:2],
            ha=LABEL_AT[t][2],
            va="top" if LABEL_AT[t][1] < 0 else "baseline",
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": ss.DARK, "lw": 0.8},
        )
        a2.set_xlim(-lim, lim)
        a2.set_ylim(-lim, lim)
        a2.set_aspect("equal")
        a2.set_xlabel("x (m)")
        if k == 0:
            a2.set_ylabel("y (m)")
        r = tt.loc[t]
        a2.set_title(f"{t}\n알림의 {pct(r['alert_share'])}, 주행 중 {pct(r['driving_share'])}", fontsize=10.5)
    other = plt.Line2D(
        [], [], ls="", marker="o", ms=6, color=ss.GRAY, alpha=0.6, label="같은 기기의 다른 넘어짐 계열 알림"
    )
    fig.legend(handles=[other], loc="lower center", ncol=1, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        f"넘어짐 계열 알림의 {pct(rep)}가 같은 자리 반복: 형태마다 반복이 가장 큰 기기 하나", x=0.06, ha="left"
    )
    ss.save(fig, "fig2_location")


def pct(v):
    """0.09 -> 9%, 0.282 -> 28.2% (글의 표와 같은 자리수)"""
    return f"{v * 100:.1f}".rstrip("0").rstrip(".") + "%"


def fig3():
    hr = pd.read_csv(RES / "alert_type_by_hour.csv")
    allm = pd.read_csv(RES / "alert_type_model.csv")
    base, m = allm.iloc[0], allm.iloc[1:].reset_index(drop=True)
    fig = plt.figure(figsize=(13, 4.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 0.45, 1, 1], wspace=0.08)

    # 왼쪽: 시각별 A 판정 비율 (선 하나, 눈에 띄는 세 곳만 글자)
    ax = fig.add_subplot(gs[0])
    ax.plot(hr["hour"], hr["a_share"], color=ss.ORANGE, lw=2, marker="o", ms=4)
    day = hr[(hr["hour"] >= 9) & (hr["hour"] <= 16)]["a_share"]
    ax.axvspan(9, 16, color=ss.LIGHT, alpha=0.6, lw=0)
    ax.text(12.5, 0.5, f"9 ~ 16시\n{day.min():.0%} ~ {day.max():.0%}", ha="center", fontsize=8.5)
    for h in [18, 23]:
        v = hr.loc[hr["hour"] == h, "a_share"].iloc[0]
        ax.annotate(f"{h}시 {v:.0%}", (h, v), xytext=(8, -4), textcoords="offset points", ha="left", fontsize=8.5)
    ax.set_xticks([0, 6, 9, 12, 16, 18, 23])
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(0, hr["a_share"].max() * 1.15)
    ax.set_xlabel("알림 시각 (시)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y")
    ax.set_ylabel("A 판정 비율")
    ax.set_title("A 판정은 저녁 알림에 몰린다")

    # 오른쪽 둘: 지표마다 기준 대비 차이. 점 = 차이, 선 = 95% 구간. 축 밖 구간은 화살표와 값
    names = {
        "로지스틱 회귀 (전체 feature)": "로지스틱 회귀\n(전체 feature)",
        "HistGradientBoosting (전체 feature)": "HistGradientBoosting\n(전체 feature)",
        "HistGradientBoosting (시각대, 요일 뺌)": "HistGradientBoosting\n(시각대, 요일 뺌)",
    }
    lim = 0.06
    panels = [
        ("pr_auc", "diff_lo", "diff_hi", "PR-AUC 차이"),
        ("p_top10", "diff10_lo", "diff10_hi", "상위 10% 정밀도 차이"),
    ]
    for k, (col, lo_c, hi_c, label) in enumerate(panels):
        a2 = fig.add_subplot(gs[k + 2])
        for i, r in m.iterrows():
            lo, hi, d = r[lo_c], r[hi_c], r[col] - base[col]
            color = ss.BLUE if lo > 0 else ss.GRAY
            if hi < -lim:
                a2.annotate(
                    "",
                    xy=(-lim, i),
                    xytext=(-lim * 0.55, i),
                    arrowprops={"arrowstyle": "-|>", "color": ss.GRAY, "lw": 2.5},
                )
                a2.text(
                    -lim * 0.97,
                    i - 0.22,
                    f"{lo:.2f} ~ {hi:.2f} (축 밖)",
                    fontsize=8,
                    color=ss.MUTED,
                    bbox=BOX,
                    zorder=4,
                )
                continue
            a2.plot([lo, hi], [i, i], color=color, lw=3, solid_capstyle="round")
            a2.plot([d], [i], "o", color=color, ms=8, mec="white", mew=1.5, zorder=3)
            a2.text(
                (lo + hi) / 2,
                i - 0.22,
                f"{lo:+.3f} ~ {hi:+.3f}",
                ha="center",
                fontsize=8,
                color=ss.MUTED,
                bbox=BOX,
                zorder=4,
            )
        a2.axvline(0, color=ss.DARK, lw=1)
        a2.set_xlim(-lim, lim)
        a2.set_xticks([-0.04, -0.02, 0, 0.02, 0.04])
        a2.set_ylim(len(m) - 0.5, -0.5)
        a2.set_yticks(range(len(m)))
        a2.set_yticklabels([names[n] for n in m["model"]] if k == 0 else [])
        a2.tick_params(axis="y", length=0)
        a2.grid(axis="x")
        a2.set_xlabel(f"{label}, 95% 구간")
        if k == 0:
            a2.set_title("9월 22일 뒤 알림에서 시각대 + 요일 기준을 넘은 모델은 없다")
    ss.save(fig, "fig3_alert_type")


def main():
    ss.setup()
    fig1()
    fig2()
    fig3()


if __name__ == "__main__":
    main()
