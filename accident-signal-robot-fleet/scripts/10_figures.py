"""그림 8장. 값은 outputs/results 의 CSV에서 읽기만 함

fig4b 의 옅은 점은 11이 만드는 seed_check.csv 에서 옴 (저장소에 있는 파일을 읽음)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import BASELINE, CODE_NAME, MIN_RATIO, MIN_SUPPORT, RES
from matplotlib.ticker import NullLocator


def log_ticks(axis, values):
    axis.set_minor_locator(NullLocator())
    axis.set_ticks(values, [f"{v:,g}" for v in values])


def swarm(x, d):
    """x (인치) 가 겹치면 위아래로 d 만큼씩 비켜 놓음"""
    y = np.zeros(len(x))
    done = []
    for i in np.argsort(x):
        k = 0
        while any((x[i] - x[j]) ** 2 + (k * d / 2 - y[j]) ** 2 < d**2 * 0.98 for j in done):
            k = -k if k > 0 else -k + 1
        y[i] = k * d / 2
        done.append(i)
    return y


def fig1():
    cat = pd.read_csv(RES / "log_by_category.csv")
    cat["pct"] = cat["logs"] / cat["logs"].sum() * 100
    fig, ax = plt.subplots(figsize=(ss.W, 4.3))
    y, ticks, names = 0.0, [], []
    for stage, g in cat.groupby("stage", sort=False):
        name = stage.replace("운영, 사용", "운영과 사용").replace("고장, 기능", "고장과 기능")
        total = "" if len(g) == 1 else f"  {g['pct'].sum():.1f}%"
        ax.text(0, y, name + total, va="center", fontsize=10.5, fontweight="semibold", color=ss.DARK)
        for _, r in g.iterrows():
            y += 0.85
            color = ss.RED if r["category"] == "사고" else ss.BLUE
            ax.barh(y, r["pct"], color=color, height=0.56)
            digit = 1 if r["pct"] >= 1 else 2
            ax.text(r["pct"] + 1, y, f"{r['pct']:.{digit}f}%", va="center", color=color, fontweight="semibold")
            ticks.append(y)
            names.append(f"{r['category']} {r['codes']}종")
        y += 1.05
    ax.set_yticks(ticks, names)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y - 0.5, -0.5)
    ax.set_xlim(0, 103)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xlabel("전체 로그 중 비중")
    ss.save(fig, "fig1_log_mix")


def fig2():
    t = pd.read_csv(RES / "lift.csv")
    t = t[t["window"] == 7]
    cal, op = (t[t["denom"] == d].set_index("code") for d in ("달력일", "가동일"))
    rows = [cal["lift"], op["lift"], op["ratio"]]
    names = ["달력일 분모\n(꺼진 날 포함)", "가동일 분모\n(켜진 날만)", "가동일 배수 ÷\n배터리 경고 배수"]
    lo, hi, d = 0.42, 9.5, 0.115
    fig, ax = plt.subplots(figsize=(ss.W, 4.4))
    inch = 5.5 / np.log(hi / lo)
    ax.axvline(1, color=ss.GRAY, lw=1)
    ax.axvline(MIN_RATIO, color=ss.DARK, lw=1, ls="--")
    for i, v in enumerate(rows):
        off = swarm(np.log(v.to_numpy()) * inch, d) / 1.15
        for code, x, o in zip(v.index, v, off):
            face = ss.RED if code == "M1" else "white" if code in BASELINE else ss.BLUE
            edge = ss.RED if code == "M1" else ss.DARK if code in BASELINE else "white"
            ax.scatter(x, i + o, s=62, color=face, edgecolor=edge, lw=1.2 if code in BASELINE else 0.5, zorder=3)
        ax.text(2.35, i - 0.3, f"2배 이상 {(v >= MIN_RATIO).sum()}종", va="center", color=ss.DARK)
        m1 = f"모터 구속 {v['M1']:.1f}배"
        ax.text(v["M1"], i + 0.24, m1, ha="center", va="center", color=ss.RED, fontweight="semibold")
    near = rows[2][(rows[2] >= 0.8) & (rows[2] < MIN_RATIO)]
    ax.text(1.13, 2.02, f"{len(near)}종이\n{near.min():.2f}~{near.max():.2f}배", va="center", color=ss.DARK)
    ax.scatter(0.47, -0.3, s=62, color="white", edgecolor=ss.DARK, lw=1.2)
    ax.text(0.5, -0.3, "배터리 경고 2종", va="center", color=ss.DARK)
    ax.text(1, -0.62, "1배", ha="center", va="bottom", color=ss.MUTED)
    ax.text(MIN_RATIO, -0.62, "후보 기준 2배", ha="center", va="bottom", color=ss.DARK)
    ax.set_yticks(range(3), names)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(2.5, -0.6)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    log_ticks(ax.xaxis, [0.5, 1, 2, 4, 8])
    ax.set_xlabel("직전 7일 배수 (로그 축), 점 하나가 코드 하나")
    ss.save(fig, "fig2_lift")


def fig3():
    r = pd.read_csv(RES / "random_baseline.csv")
    r = r[r["support"] > 0]  # 직전 1일 창에 한 번도 안 찍힌 부품 6
    fig, ax = plt.subplots(figsize=(ss.W, 4.4))
    ax.fill_between([MIN_SUPPORT, 3000], MIN_RATIO, 8, color=ss.LIGHT, alpha=0.6, lw=0)
    ax.plot([MIN_SUPPORT] * 2, [0.28, 8], color=ss.DARK, lw=1, ls="--")
    ax.plot([1.4, 3000], [MIN_RATIO] * 2, color=ss.DARK, lw=1, ls="--")
    ax.scatter(r["support"], r["random_q95_ratio"], marker="_", s=70, color=ss.GRAY, lw=1.4, zorder=2)
    m1, e2 = r["code"] == "M1", (r["code"] == "E2") & r["above_random"]
    rest = r[~m1 & ~e2]
    ax.scatter(rest["support"], rest["ratio"], s=34, color=ss.BLUE, edgecolor="white", lw=0.5, zorder=3)
    ax.scatter(r.loc[e2, "support"], r.loc[e2, "ratio"], s=48, color=ss.DARK, zorder=4)
    ax.scatter(r.loc[m1, "support"], r.loc[m1, "ratio"], s=60, color=ss.RED, zorder=4)
    for _, x in r[m1].iterrows():
        text = f"{x['window']}일\n{x['support']}건"
        up = x["window"] < 7
        ax.annotate(
            text,
            (x["support"], x["ratio"]),
            xytext=(0, 8 if up else -8),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            color=ss.RED,
        )
    ax.text(7, 3.9, "모터 구속", ha="right", va="center", color=ss.RED, fontweight="semibold")
    ax.text(1.65, 2.25, "가로줄: 무작위 기준\n시점의 상위 5%", va="bottom", fontsize=10, color=ss.MUTED)
    ax.text(300, 4, "후보 영역: 비어 있음", ha="center", va="center", color=ss.DARK, fontweight="semibold")
    ax.text(330, 1.3, "배터리 방전 경고 (3일, 7일)", ha="center", va="bottom", color=ss.DARK)
    ax.text(1000, 0.5, "주행 기록 4종", ha="center", va="top", color=ss.BLUE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.4, 3000)
    ax.set_ylim(0.28, 8)
    log_ticks(ax.xaxis, [3, 10, 30, 100, 300, 1000])
    log_ticks(ax.yaxis, [0.5, 1, 2, 4, 8])
    ax.set_xlabel("support: 창에 그 코드가 찍힌 기준 시점 수 (로그 축)")
    ss.head(ax, unit="활동량 baseline 대비 배수 (로그 축)")
    ss.save(fig, "fig3_candidates")


def fig4():
    m = pd.read_csv(RES / "matching.csv")
    designs = list(dict.fromkeys(m["design"]))[:3]  # 1:10 은 셋째와 같은 매칭이라 글의 표에만
    v = m.pivot(index="code", columns="design", values="ratio")[designs]
    strict = m[m["design"] == designs[-1]].set_index("code")
    group = ["U1", "U2", "U3", "P1", "V1", "M2", "C2"]
    fig, ax = plt.subplots(figsize=(ss.W, 4.4))
    x = np.arange(3)
    ax.plot([-0.15, 2.05], [1, 1], color=ss.GRAY, lw=1)
    for code in group:
        ax.plot(x, v.loc[code], color=ss.BLUE, marker="o", ms=5, lw=1.2, alpha=0.75)
    ax.plot(x, v.loc["E2"], color=ss.DARK, marker="o", ms=6, mfc="white", lw=1.2)
    ax.plot(x, v.loc["M1"], color=ss.RED, marker="o", ms=7, lw=2)
    lo, hi = strict.loc["M1", ["ratio_lo", "ratio_hi"]]
    ax.plot([2, 2], [lo, hi], color=ss.RED, lw=1.4)
    g = v.loc[group]
    ax.text(
        2.1,
        v.loc["M1"].iloc[2],
        f"모터 구속 {v.loc['M1'].iloc[2]:.2f}배",
        va="bottom",
        color=ss.RED,
        fontweight="semibold",
    )
    note = f"95% 구간 {lo:.2f}~{hi:.2f}\n찍힌 기준 시점 {strict.loc['M1', 'anchors_with_code']}건"
    ax.text(2.1, v.loc["M1"].iloc[2] * 0.985, note, va="top", color=ss.RED, fontsize=10)
    ax.text(
        2.1, v.loc["E2"].iloc[2] * 1.02, f"배터리 방전 경고 {v.loc['E2'].iloc[2]:.2f}배", va="center", color=ss.DARK
    )
    text = f"유저 조작, 기능 정지, 통신\n7종 {g.iloc[:, 2].min():.2f}~{g.iloc[:, 2].max():.2f}배"
    ax.text(2.1, 1.05, text, va="top", color=ss.BLUE, fontweight="semibold")
    ax.text(
        -0.08,
        g.iloc[:, 0].min() / 1.03,
        f"7종 {g.iloc[:, 0].min():.2f}~{g.iloc[:, 0].max():.2f}배",
        va="top",
        color=ss.BLUE,
    )
    ax.set_xticks(x, ["맞추지 않음", "같은 달", "같은 달, 주행 횟수,\n설치 30일 안팎"])
    ax.set_xlim(-0.15, 3.05)
    ax.spines["bottom"].set_bounds(-0.15, 2.05)
    ax.set_yscale("log")
    ax.set_ylim(0.85, 4.1)
    log_ticks(ax.yaxis, [1, 1.5, 2, 3, 4])
    ss.head(ax, unit="사건 창 출현율 ÷ 대조 창 출현율 (로그 축, 1이면 대조와 같음)")
    ss.save(fig, "fig4_matching")


def fig4b():
    d = pd.read_csv(RES / "driving_anomaly.csv").set_index("feature")
    s = pd.read_csv(RES / "seed_check.csv")
    s = s[s["seed"] != 42]
    rows = [
        ("drive_per_run", "driving_level_ratio", "수준\n(다른 기기와 비교)", ss.BLUE),
        ("drive_per_run_change", "driving_change_ratio", "변화\n(그 기기의 이전\n28일과 비교)", ss.RED),
    ]
    box = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    fig, ax = plt.subplots(figsize=(ss.W, 2.9))
    ax.axvline(1, color=ss.GRAY, lw=1)
    ax.axvline(1.5, color=ss.DARK, lw=1, ls="--")
    for i, (feature, seed_col, _, color) in enumerate(rows):
        r = d.loc[feature]
        ax.plot([r["ratio_lo"], r["ratio_hi"]], [i, i], color=color, lw=2.4, solid_capstyle="round")
        ax.scatter(r["ratio"], i, s=70, color=color, zorder=3)
        text = f"{r['ratio']:.2f}배 ({r['ratio_lo']:.2f}~{r['ratio_hi']:.2f})"
        ax.text(r["ratio"], i - 0.17, text, ha="center", va="bottom", color=color, fontweight="semibold", bbox=box)
        ax.scatter(s[seed_col], [i + 0.28] * len(s), s=30, color=ss.GRAY, zorder=3)
    ax.text(s["driving_change_ratio"].max() + 0.03, 1.28, "seed 1~5로 다시 만든 데이터", va="center", color=ss.MUTED)
    ax.text(1, -0.62, "대조와 같음", ha="center", va="bottom", color=ss.MUTED)
    ax.text(1.5, -0.62, "기준 1.5", ha="center", va="bottom", color=ss.DARK)
    ax.set_yticks(range(2), [r[2] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(1.55, -0.6)
    ax.set_xlim(0.75, 1.65)
    ax.set_xticks([0.8, 1, 1.2, 1.4, 1.6])
    ax.set_xlabel("주행 1회당 주행 기록이 대조 상위 20% 구간에 드는 비율의 비")
    ss.save(fig, "fig4b_driving")


def fig5():
    t = pd.read_csv(RES / "alarm_lift.csv")
    t = t[t["support"] >= 10].sort_values("ratio", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(ss.W, 4.4))
    ax.axvline(1, color=ss.GRAY, lw=1)
    ax.axvline(MIN_RATIO, color=ss.DARK, lw=1, ls="--")
    for i, r in t.iterrows():
        color = ss.RED if r["candidate"] else ss.BLUE
        base = r["code"] in BASELINE
        ax.plot([1, r["ratio"]], [i, i], color=color, lw=1.6)
        ax.scatter(
            r["ratio"], i, s=62, color="white" if base else color, edgecolor=ss.DARK if base else color, zorder=3
        )
        weight = "semibold" if r["candidate"] else "normal"
        ax.text(max(r["ratio"], 1) + 0.12, i, f"{r['ratio']:.2f}배", va="center", color=color, fontweight=weight)
    ax.text(1, -0.75, "배터리 경고와 같음", ha="center", va="bottom", color=ss.MUTED)
    ax.text(MIN_RATIO + 0.05, -0.75, "후보 기준 2배", ha="left", va="bottom", color=ss.DARK)
    ax.set_yticks(range(len(t)), [f"{CODE_NAME[c]} ({n}건)" for c, n in zip(t["code"], t["support"])])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(t) - 0.5, -0.7)
    ax.set_xlim(0, 6)
    ax.set_xlabel("사건 직전 30분 출현 비율 ÷ 대조 분, 배터리 경고 대비 배수")
    ss.save(fig, "fig5_alarm")


def fig5b():
    b = pd.read_csv(RES / "alarm_burden.csv").set_index("code")
    fig, axes = plt.subplots(1, 2, figsize=(ss.W, 3.3))
    cols = 14
    for ax, code in zip(axes, ["U3", "P1"]):
        r = b.loc[code]
        n, hit = round(r["alarms_per_day"]), r["alarms_per_day"] * r["precision"]
        i = np.arange(n)
        color = np.where(i < round(hit), ss.RED, ss.GRAY)
        ax.scatter(i % cols, i // cols, s=np.where(i < round(hit), 110, 62), color=color)
        ax.set_xlim(-0.6, cols - 0.4)
        ax.set_ylim(n // cols + 0.8, -0.8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("off")
        ax.set_title(f"{r['name']}: 하루 경보 {n}번", pad=24)
        ax.annotate(
            f"그중 맞은 것 {hit:.1f}번 ({r['precision']:.2%})",
            (0, 1),
            xytext=(0, 8),
            textcoords="offset points",
            xycoords="axes fraction",
            color=ss.RED,
            fontweight="semibold",
        )
    ss.save(fig, "fig5b_burden")


def fig6():
    """점은 PR-AUC 의 차이, 구간은 같은 기기 표본으로 짝지은 부트스트랩"""
    r = pd.read_csv(RES / "model_preview.csv").set_index("model")
    d = pd.read_csv(RES / "model_diff.csv")
    full = "로지스틱 회귀 전체"
    d = d[d["model"] == full].set_index("compared_to")
    rows = [
        (full, "전체 (42개)"),
        ("로지스틱 회귀 에러 뺀 모델", "에러 31개 뺌"),
        ("로지스틱 회귀 활동 뺀 모델", "활동 7개 뺌"),
        ("로지스틱 회귀 이력 뺀 모델", "이력 4개 뺌"),
        ("이력만 (로지스틱 회귀)", "이력 4개만"),
        ("단일 코드 규칙 (일시 정지)", "일시 정지 규칙"),
    ]
    fig, ax = plt.subplots(figsize=(ss.W, 3.7))
    ax.axvline(0, color=ss.GRAY, lw=1)
    for i, (model, _) in enumerate(rows):
        color = ss.RED if "이력 뺀" in model else ss.BLUE
        ax.text(-0.0225, i, f"{r.loc[model, 'pr_auc']:.3f}", va="center", ha="center", color=ss.DARK)
        ax.text(-0.0115, i, f"{r.loc[model, 'x_base']:.1f}배", va="center", ha="center", color=ss.DARK)
        if model != full:
            ax.plot(d.loc[model, ["diff_lo", "diff_hi"]], [i, i], color=color, lw=2.4, solid_capstyle="round")
        ax.scatter(r.loc[full, "pr_auc"] - r.loc[model, "pr_auc"], i, s=62, color=color, zorder=3)
    for x, text, ha in (
        (-0.0225, "PR-AUC", "center"),
        (-0.0115, "기저율의", "center"),
        (0, "전체 모델보다 낮은 폭 (PR-AUC 차이, 95% 구간)", "left"),
    ):
        ax.text(x, -0.75, text, ha=ha, va="bottom", color=ss.MUTED)
    ax.axhline(3.5, color=ss.LIGHT, lw=1)
    ax.set_yticks(range(len(rows)), [n for _, n in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(-0.004, 0.045)
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.set_xlim(-0.028, 0.046)
    ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04], ["0", "0.01", "0.02", "0.03", "0.04"])
    ss.save(fig, "fig6_model")


def main():
    ss.setup()
    for draw in (fig1, fig2, fig3, fig4, fig4b, fig5, fig5b, fig6):
        draw()


if __name__ == "__main__":
    main()
