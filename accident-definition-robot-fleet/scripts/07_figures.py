"""그림 9장. 값은 outputs/results 의 CSV

CSV에 없어 여기서 집계하는 것 둘
- fig4 곡선: accidents.csv 의 사건 간격으로 K를 하루씩 바꿔 센 사고 건수. 7, 14, 30일은 k_sensitivity.csv 와 같음
- fig5b 오른쪽: 2~3월과 9~10월의 경과 구간별 기기-일 비중. 05의 노출 함수를 그대로 씀
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import DATA, K_DAYS, RES, SPLIT, TIER_ORDER, X_MIN

rates = __import__("05_rates")  # 파일명이 숫자로 시작해 import 문으로는 못 씀

TIER_COLOR = {TIER_ORDER[0]: ss.RED, TIER_ORDER[1]: ss.BLUE, TIER_ORDER[2]: ss.GRAY}
RATE_UNIT = "기기 1,000대당 하루 사고 건수"


def month_axis(ax, idx):
    ax.set_xticks(idx)
    ax.set_xticklabels([f"{m.month}월" for m in idx])


def bare(ax, *sides):
    """값 라벨이 있는 막대에서 눈금과 축선을 뺌"""
    for s in sides:
        ax.spines[s].set_visible(False)
    if "bottom" in sides:
        ax.set_xticks([])
    if "left" in sides:
        ax.tick_params(axis="y", length=0)


def log_parts():
    """단계별 코드 수와 로그 행. C만 주행 4종과 나머지로 나눔"""
    p = pd.read_csv(RES / "code_profile.csv")
    part = p["tier"].where(p["category"] != "주행", "주행 판단 기록")
    part = part.replace(TIER_ORDER[2], "그 밖의 운영 기록")
    t = p.groupby(part).agg(codes=("code", "size"), rows=("rows", "sum"))
    return t.reindex([TIER_ORDER[0], TIER_ORDER[1], "주행 판단 기록", "그 밖의 운영 기록"])


def fig1():
    """위 코드 수, 아래 로그 행. 같은 단계를 띠로 이음"""
    t = log_parts()
    code, row = t["codes"] / t["codes"].sum(), t["rows"] / t["rows"].sum()
    c0, r0 = code.cumsum() - code, row.cumsum() - row
    cols = [ss.RED, ss.BLUE, ss.GRAY, ss.LIGHT]
    fig, ax = plt.subplots(figsize=(ss.W, 3.2))
    top, bot, h = 1.0, 0.0, 0.26
    for i, c in enumerate(cols):
        ax.barh(top, code.iloc[i], left=c0.iloc[i], height=h, color=c, edgecolor="white")
        ax.barh(bot, row.iloc[i], left=r0.iloc[i], height=h, color=c, edgecolor="white" if row.iloc[i] > 0.01 else c)
        x = [c0.iloc[i], c0.iloc[i] + code.iloc[i], r0.iloc[i] + row.iloc[i], r0.iloc[i]]
        ax.fill(x, [top - h / 2, top - h / 2, bot + h / 2, bot + h / 2], color=c, alpha=0.18, lw=0)
    for i, (name, fg) in enumerate(
        [("막아야 할 사건", "white"), ("고장, 기능 정지", "white"), ("주행", ss.DARK), ("", "")]
    ):
        if name:
            ax.text(c0.iloc[i] + code.iloc[i] / 2, top + h / 2 + 0.05, name, ha="center", va="bottom")
        n = t["codes"].iloc[i]
        ax.text(c0.iloc[i] + code.iloc[i] / 2, top, f"{n}종", ha="center", va="center", color=fg or ss.DARK)
    ax.text(1, top + h / 2 + 0.05, "그 밖의 운영", ha="right", va="bottom")
    ax.text(
        r0.iloc[2] + row.iloc[2] / 2,
        bot,
        f"주행 판단 기록 4종  {row.iloc[2]:.1%}",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="semibold",
        color=ss.DARK,
    )
    y = bot - h / 2 - 0.05
    ax.text(0, y, f"막아야 할 사건 {row.iloc[0]:.1%}", va="top", color=ss.RED, fontweight="semibold")
    ax.text(0.21, y, f"고장, 기능 정지 {row.iloc[1]:.1%}", va="top", color=ss.BLUE)
    ax.text(1, y, f"그 밖의 운영 {row.iloc[3]:.1%}", va="top", ha="right", color=ss.MUTED)
    ax.set_yticks([top, bot])
    ax.set_yticklabels([f"코드\n{t['codes'].sum()}종", f"로그\n{t['rows'].sum() / 1e4:.0f}만 행"], fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.32, 1.32)
    bare(ax, "left", "bottom")
    ss.save(fig, "fig1_code_vs_log_share")


def fig2():
    """막대 전체가 코드 기준, 붉은 부분이 등급 1 기준"""
    lv = pd.read_csv(RES / "level_timeline.csv", parse_dates=["month"])
    cmp = pd.read_csv(RES / "definition_compare.csv", parse_dates=["month"])
    fig, ax = plt.subplots(figsize=(ss.W, 3.9))
    x = np.arange(len(lv))
    bottom = np.zeros(len(lv))
    for col, c in [("level_4", ss.LIGHT), ("level_3", ss.GRAY), ("level_1", ss.RED)]:
        ax.bar(x, lv[col], bottom=bottom, width=0.74, color=c)
        bottom += lv[col].to_numpy()
    top = lv["rows"].max() * 1.13
    for a, b, lab, c in [(0, 2, "등급 4", ss.MUTED), (3, 6, "등급 3", ss.MUTED), (7, 10, "등급 1", ss.RED)]:
        ax.plot([a - 0.37, b + 0.37], [top, top], color=c, lw=1.2)
        ax.text((a + b) / 2, top * 1.025, lab, ha="center", va="bottom", color=c, fontweight="semibold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m.month}월" for m in lv["month"]])
    ax.tick_params(axis="x", length=0)
    tr = ax.get_xaxis_transform()
    for y, col, lab, c in [
        (-0.17, "by_code_rows", "코드 기준", ss.DARK),
        (-0.27, "by_level1_rows", "등급 1 기준", ss.RED),
    ]:
        ax.text(-0.75, y, lab, transform=tr, ha="right", va="center", color=c, fontweight="semibold")
        for xi, v in zip(x, cmp[col]):
            ax.text(xi, y, f"{v:,}", transform=tr, ha="center", va="center", color=c)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylim(0, top * 1.12)
    ax.set_yticks([])
    bare(ax, "left")
    ss.head(ax, unit="전도, 낙하 로그 행 수와 그 달의 관제 등급")
    ss.save(fig, "fig2_level_vs_code_definition")


def draw_gap(ax, small=False):
    """구간을 실제 시간 위치(log)에 놓은 히스토그램. 막대 넓이가 비중"""
    g = pd.read_csv(RES / "gap_bins.csv")
    d = g.dropna(subset=["density"])
    lo, hi = np.log10(d["lo_min"].clip(lower=1 / 60)), np.log10(d["hi_min"])  # 0~1분은 04와 같이 1초부터
    x_cut = np.log10(X_MIN["TIP"])
    ax.bar(lo, d["density"], width=hi - lo, align="edge", edgecolor="white", linewidth=0.8, color=ss.GRAY)
    for p, h in zip(ax.patches, hi):
        if h <= x_cut + 1e-9:
            p.set_facecolor(ss.BLUE)
    ax.plot([x_cut, x_cut], [0, 0.36], color=ss.RED, lw=1.6)
    ax.text(x_cut + 0.08, 0.36, f"X = {X_MIN['TIP']}분", ha="left", va="top", color=ss.RED, fontweight="semibold")
    ticks = [(1, "1분"), (60, "1시간"), (1440, "1일"), (43200, "30일")]
    if not small:
        ticks += [(1 / 60, "1초"), (10, "10분"), (360, "6시간"), (10080, "7일")]
    ax.set_xticks([np.log10(m) for m, _ in ticks])
    ax.set_xticklabels([s for _, s in ticks])
    ax.set_yticks([])
    ax.set_ylim(0, 0.44 if small else 0.58)
    bare(ax, "left")
    return g, d, lo, hi


def fig3():
    fig, ax = plt.subplots(figsize=(ss.W, 3.5))
    g, d, lo, hi = draw_gap(ax)
    for lab in ["10~20분", "2~3일"]:
        i = d.index[d["bin_label"] == lab][0]
        name = lab.replace("~", " ~ ")
        ax.text((lo[i] + hi[i]) / 2, d.loc[i, "density"] + 0.008, f"{name}\n{d.loc[i, 'density']:.2f}", ha="center")
    v = d.loc[d["bin_label"].isin(["1~2시간", "2~3시간"]), "density"].max()
    ax.text(np.log10(X_MIN["TIP"]) + 0.08, 0.07, f"1 ~ 3시간\n{v:.3f}", ha="left")
    left = g.loc[g["hi_min"] <= X_MIN["TIP"], "share"].sum()
    ax.text(0.9, 0.505, f"연달아 찍힌 기록 {left:.0%}", ha="center", va="bottom", color=ss.BLUE, fontweight="semibold")
    ax.text(
        3.8, 0.345, f"다시 넘어진 것 {1 - left:.0%}", ha="center", va="bottom", color=ss.MUTED, fontweight="semibold"
    )
    ax.set_xlabel(f"같은 기기의 직전 전도 로그와의 간격 (log 눈금, {g['gaps'].sum():,}개)")
    ss.save(fig, "fig3_gap_density")


def fig4():
    k = pd.read_csv(RES / "k_sensitivity.csv").set_index("k_days")
    gap = pd.read_csv(RES / "accidents.csv")["days_since_prev"]
    days = np.arange(0, 46)
    n = np.array([(gap.isna() | (gap > d)).sum() for d in days])
    assert all(n[int(d)] == k.loc[d, "accidents"] for d in k.index if d != "none")
    fig, ax = plt.subplots(figsize=(ss.W, 3.6))
    none, base = k.loc["none", "accidents"], k.loc[str(K_DAYS), "accidents"]
    ax.axhline(k["devices"].iloc[0], color=ss.MUTED, lw=1, ls="--")
    ax.text(
        45,
        k["devices"].iloc[0] + 20,
        f"사고를 낸 기기 {k['devices'].iloc[0]}대",
        ha="right",
        va="bottom",
        color=ss.MUTED,
    )
    ax.plot([-3, 0], [none, n[0]], color=ss.BLUE, lw=1.4, ls=":")
    ax.plot(days, n, color=ss.BLUE, lw=2.2)
    ax.scatter([-3], [none], s=42, color=ss.BLUE, zorder=3)
    ax.text(-2.2, none + 25, f"{none:,}", va="bottom")
    for d in ["7", "14", "30"]:
        v, on = k.loc[d, "accidents"], int(d) == K_DAYS
        ax.scatter([int(d)], [v], s=70 if on else 42, color=ss.RED if on else ss.BLUE, zorder=3)
        s = f"{v}" if on else f"{v} ({v / base - 1:+.0%})".replace("-", "−")
        ax.text(
            int(d) + 0.4,
            v + 40,
            s,
            va="bottom",
            color=ss.RED if on else ss.DARK,
            fontweight="semibold" if on else "normal",
        )
    ax.set_xticks([-3, 0, 7, 14, 30, 45])
    ax.set_xticklabels(["없음", "0", "7일", "14일", "30일", "45일"])
    ax.set_xlabel("재발을 새로 세지 않는 기간 K")
    ax.set_ylim(0, 1500)
    ax.set_yticks([0, 500, 1000, 1500])
    ax.set_yticklabels(["0", "500", "1,000", "1,500"])
    ax.grid(axis="y")
    ss.head(ax, unit="사고 건수")
    ss.save(fig, "fig4_k_sensitivity")


def draw_monthly(ax, small=False):
    mon = pd.read_csv(RES / "monthly_rate.csv", parse_dates=["month"]).set_index("month")
    mon = mon[~mon["partial"]]
    post = mon.index >= SPLIT - pd.DateOffset(months=1)
    ax.fill_between(mon.index[post], mon.loc[post, "rate"], mon.loc[post, "rate_lift"], color=ss.BLUE, alpha=0.12, lw=0)
    ax.plot(mon.index[post], mon.loc[post, "rate_lift"], color=ss.BLUE, lw=2, ls="--", marker="o", ms=4.5)
    ax.plot(mon.index, mon["rate"], color=ss.RED, lw=2.4, marker="o", ms=5)
    ax.set_ylim(0, 6.6)
    ax.set_yticks([0, 2, 4, 6])
    ax.grid(axis="y")
    month_axis(ax, mon.index[::2] if small else mon.index)
    return mon


def fig5a():
    fig, ax = plt.subplots(figsize=(ss.W, 3.7))
    mon = draw_monthly(ax)
    end, off = mon.index[-1], pd.Timedelta(days=6)
    ax.text(
        end + off, mon["rate_lift"].iloc[-1], f"{mon['rate_lift'].iloc[-1]:.2f} 들림 포함", va="center", color=ss.BLUE
    )
    ax.text(end + off, mon["rate"].iloc[-1], f"{mon['rate'].iloc[-1]:.2f} 기본", va="center", color=ss.RED)
    for m, col, dy, c in [
        ("2025-02-01", "rate", 0.25, ss.RED),
        ("2025-05-01", "rate", -0.62, ss.RED),
        ("2025-06-01", "rate", 0.25, ss.RED),
        ("2025-07-01", "rate", -0.62, ss.RED),
        ("2025-07-01", "rate_lift", -0.62, ss.BLUE),
    ]:
        v = mon.loc[m, col]
        ax.text(pd.Timestamp(m), v + dy, f"{v:.2f}", ha="center", va="bottom", color=c)
    ax.plot([SPLIT, SPLIT], [4.45, 5.55], color=ss.MUTED, lw=1)
    ax.text(SPLIT, 5.65, "7월 배포: 들림, 낙하 코드 분리", ha="center", va="bottom", color=ss.DARK)
    ax.set_xlim(mon.index[0] - pd.Timedelta(days=12), end + pd.Timedelta(days=52))
    ss.head(ax, unit=RATE_UNIT)
    ss.save(fig, "fig5a_monthly_rate")


def draw_tenure(ax, small=False):
    ten = pd.read_csv(RES / "tenure_rate.csv")
    mean = ten["accidents"].sum() / ten["device_days"].sum() * 1000
    y = np.arange(len(ten))[::-1]
    ax.barh(y, ten["rate"], height=0.66, color=[ss.RED] + [ss.GRAY] * (len(ten) - 1))
    ax.plot([mean, mean], [-0.45, len(ten) - 1.5], color=ss.DARK, lw=1.2, ls="--")
    for yi, r in zip(y, ten.itertuples()):
        x = r.rate if r.rate > mean else mean
        ax.text(x + 0.15, yi, f"{r.rate:.2f}" + ("" if small else f" ({r.accidents}건)"), va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(["270일 ~" if s == "270+" else s.replace("~", " ~ ") + "일" for s in ten["age_days"]])
    ax.set_ylim(-1.35, len(ten) - 0.4)
    ax.text(mean, -0.55, f"평균 {mean:.2f}", ha="center", va="top")
    bare(ax, "left", "bottom")
    return ten


def fig5b():
    """왼쪽 경과 구간별 사고율, 오른쪽 그 구간이 기기-일에서 차지하는 비중의 변화"""
    dev = pd.read_csv(DATA / "devices.csv", parse_dates=["install_date"])
    me = rates.age_month_exposure(rates.obs_window(dev))
    mix = [
        me.loc[w].sum() / me.loc[w].sum().sum() for w in (["2025-02-01", "2025-03-01"], ["2025-09-01", "2025-10-01"])
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ss.W, 3.7), gridspec_kw={"width_ratios": [1.15, 1]})
    ten = draw_tenure(a)
    a.set_xlim(0, 10.2)
    ss.head(a, "사고율", RATE_UNIT)
    y = np.arange(len(ten))[::-1]
    for i, yi in enumerate(y):
        p, q = mix[0].iloc[i], mix[1].iloc[i]
        b.plot([p, q], [yi, yi], color=ss.RED if i == 0 else ss.GRAY, lw=2, zorder=1)
        b.scatter([p], [yi], s=46, facecolor="white", edgecolor=ss.RED if i == 0 else ss.MUTED, lw=1.6, zorder=2)
        b.scatter([q], [yi], s=46, color=ss.RED if i == 0 else ss.MUTED, zorder=2)
        for v, side in [(min(p, q), "right"), (max(p, q), "left")]:
            b.text(v + (0.025 if side == "left" else -0.025), yi, f"{v:.0%}", ha=side, va="center")
    b.set_yticks([])
    b.set_ylim(a.get_ylim())
    b.set_xlim(-0.12, 0.72)
    b.scatter([0.02, 0.36], [-1, -1], s=46, facecolor=["white", ss.MUTED], edgecolor=ss.MUTED, lw=1.6)
    b.text(0.05, -1, "2 ~ 3월", va="center", color=ss.MUTED)
    b.text(0.39, -1, "9 ~ 10월", va="center", color=ss.MUTED)
    bare(b, "left", "bottom")
    ss.head(b, "기기 구성", "그 기간 기기-일 중 비중")
    print(pd.DataFrame({"feb_mar": mix[0], "sep_oct": mix[1]}).round(3).to_string())
    ss.save(fig, "fig5b_tenure_mix")


def fig6():
    """띠는 위험이 달력 시간에 불변인 ground truth 사고의 월별 SIR 최소, 최대"""
    s = pd.read_csv(RES / "sir.csv", parse_dates=["month"]).set_index("month")
    t = pd.read_csv(RES / "eval_truth_sir.csv", parse_dates=["month"]).set_index("month")
    s, t = s[~s["partial"]], t[~t["partial"]]["sir_truth"]
    fig, ax = plt.subplots(figsize=(ss.W, 3.7))
    x0, x1 = s.index[0] - pd.Timedelta(days=12), s.index[-1] + pd.Timedelta(days=52)
    ax.fill_between([x0, x1], t.min(), t.max(), color=ss.LIGHT, alpha=0.7, lw=0)
    ax.text(x0 + pd.Timedelta(days=3), t.max() + 0.01, f"{t.max():.2f}", va="bottom", color=ss.MUTED)
    ax.text(x0 + pd.Timedelta(days=3), t.min() - 0.01, f"{t.min():.2f}", va="top", color=ss.MUTED)
    ax.text(
        x0 + pd.Timedelta(days=3),
        t.min() + 0.02,
        "위험이 그대로일 때의 흔들림",
        va="bottom",
        color=ss.MUTED,
        fontweight="semibold",
    )
    ax.plot([x0, x1], [1, 1], color=ss.MUTED, lw=1)
    ax.plot(s.index, s["sir_lift_included"], color=ss.BLUE, lw=2, ls="--", marker="o", ms=4.5)
    ax.plot(s.index, s["sir_basic"], color=ss.RED, lw=2.4, marker="o", ms=5)
    off = pd.Timedelta(days=6)
    for col, lab, c in [("sir_lift_included", "들림 포함", ss.BLUE), ("sir_basic", "기본", ss.RED)]:
        ax.text(s.index[-1] + off, s[col].iloc[-1], f"{s[col].iloc[-1]:.2f} {lab}", va="center", color=c)
    for m, col, dy, c in [
        ("2025-06-01", "sir_basic", 0.03, ss.RED),
        ("2025-07-01", "sir_basic", -0.085, ss.RED),
        ("2025-08-01", "sir_basic", -0.085, ss.RED),
    ]:
        ax.text(pd.Timestamp(m), s.loc[m, col] + dy, f"{s.loc[m, col]:.2f}", ha="center", va="bottom", color=c)
    month_axis(ax, s.index)
    ax.set_xlim(x0, x1)
    ax.set_ylim(0.6, 1.45)
    ax.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    ss.head(ax, unit="SIR (실제 ÷ 경과 구성으로 기대되는 사고율)")
    ss.save(fig, "fig6_sir")


def fig7():
    """코드 하나가 점 하나. 행 수는 가로 x 세로 x 1,200대라 크기로 따로 싣지 않음"""
    prof = pd.read_csv(RES / "code_profile.csv").set_index("code")
    con = pd.read_csv(RES / "concentration.csv").set_index("group")["top10pct_share"]
    fig, ax = plt.subplots(figsize=(ss.W, 4.4))
    for t in reversed(TIER_ORDER):
        d = prof[prof["tier"] == t]
        ax.scatter(
            d["coverage"],
            d["rows_per_device"],
            s=52,
            color=TIER_COLOR[t],
            edgecolor="white",
            linewidth=0.8,
            zorder=3 if t == TIER_ORDER[0] else 2,
            label=f"{t[2:]} {len(d)}종",
            clip_on=False,
        )
    drive = prof[prof["category"] == "주행"]
    ax.text(
        0.96,
        105,
        f"주행 판단 기록 4종\n로그의 {drive['share'].sum():.1%}",
        ha="right",
        va="center",
        fontweight="semibold",
    )
    r = prof.loc["W1"]
    ax.text(
        r["coverage"] - 0.025,
        r["rows_per_device"],
        f"WIFI 감도 불량\n상위 10% 기기가 행의 {con['wifi']:.0%}",
        ha="right",
        va="center",
        color=ss.BLUE,
    )
    r = prof.loc["TIP"]
    ax.text(
        r["coverage"] + 0.025,
        r["rows_per_device"],
        f"전도: 기기 {r['coverage']:.0%}, {r['rows_per_device']:.1f}행",
        va="center",
        color=ss.RED,
        fontweight="semibold",
    )
    r = prof.loc["DROP"]
    ax.plot([r["coverage"], 0.04], [r["rows_per_device"], 1.0], color=ss.RED, lw=0.9, zorder=1)
    ax.text(
        0,
        0.88,
        f"낙하: 기기 {r['coverage']:.0%}, {r['rows_per_device']:.1f}행",
        va="center",
        color=ss.RED,
        fontweight="semibold",
    )
    ax.set_yscale("log")
    ax.set_yticks([1, 3, 10, 30, 100, 300])
    ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
    ax.minorticks_off()
    ax.set_ylim(0.75, 300)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("그 코드를 한 번이라도 남긴 기기 비율 (coverage)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), handletextpad=0.2, borderaxespad=0.2)
    ax.grid(axis="y")
    ss.head(ax, unit="그 기기들의 기기당 로그 행 (log 눈금)")
    ss.save(fig, "fig7_code_bubble")


def fig8():
    """전달용 한 장. 여섯 칸 모두 앞 그림과 같은 값"""
    fig, axes = plt.subplots(3, 2, figsize=(ss.W, 7.6))

    def hbar(ax, names, vals, fmt, hot):
        y = np.arange(len(vals))[::-1]
        ax.barh(y, vals, height=0.64, color=[ss.RED if i == hot else ss.GRAY for i in range(len(vals))])
        for yi, v in zip(y, vals):
            ax.text(v + max(vals) * 0.03, yi, fmt.format(v), va="center")
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.set_xlim(0, max(vals) * 1.28)
        bare(ax, "left", "bottom")

    t = log_parts()["rows"]
    t = (t / t.sum()).sort_values(ascending=False)
    names = {"그 밖의 운영 기록": "그 밖의 운영"}
    hbar(axes[0, 0], [names.get(i, i.removeprefix("A ").removeprefix("B ")) for i in t.index], list(t), "{:.1%}", 3)
    ss.head(axes[0, 0], "1. 로그의 정체", "로그 행 비중")

    fun = pd.read_csv(RES / "funnel.csv")["count"]
    hbar(axes[0, 1], ["사고 코드 로그", "설치 후 로그", "사건 (묶음)", "사고 (K 14일)"], list(fun), "{:,}", 3)
    ss.head(axes[0, 1], "2. 로그에서 사고까지", "건수")

    ax = axes[1, 0]
    mon = draw_monthly(ax, small=True)
    ax.text(mon.index[-3], 4.0, "들림 포함", ha="center", va="bottom", color=ss.BLUE)
    ax.text(mon.index[-3], 1.65, "기본", ha="center", va="top", color=ss.RED)
    ss.head(ax, "3. 월별 사고율", "1,000대당 하루")

    ax = axes[1, 1]
    draw_tenure(ax, small=True)
    ax.set_xlim(0, 9)
    ss.head(ax, "4. 설치 후 경과별 사고율", "1,000대당 하루")

    ax = axes[2, 0]
    draw_gap(ax, small=True)
    ss.head(ax, "5. 묶는 간격 X", "전도 로그 간격 분포 (log 눈금)")

    k = pd.read_csv(RES / "k_sensitivity.csv")
    names = ["없음" if v == "none" else f"{v}일" for v in k["k_days"]]
    hbar(axes[2, 1], names, list(k["accidents"]), "{:,}", list(k["k_days"]).index(str(K_DAYS)))
    ss.head(axes[2, 1], "6. 재발 제외 기간 K", "K별 사고 건수")
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.1)
    ss.save(fig, "fig8_summary")


if __name__ == "__main__":
    ss.setup()
    for f in [fig1, fig2, fig3, fig4, fig5a, fig5b, fig6, fig7, fig8]:
        f()
