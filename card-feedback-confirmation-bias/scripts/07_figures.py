"""그림 5장. 값은 outputs/results 의 CSV

fig5의 사람별 점만 data/feedback_axis.csv 를 그대로 펼침. fig3의 구간은 반복 횟수로 낸 윌슨 95%
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import ALPHA, RES, load_feedback, wilson
from matplotlib.patches import FancyBboxPatch

SIDE = {"match": "일치 쪽", "flexible": "유연", "twist": "반전 쪽"}


def fig1():
    k = pd.read_csv(RES / "kind_rates.csv")
    overall = k["yes"].sum() / k["n"].sum() * 100
    fig, ax = plt.subplots(figsize=(ss.W, 3.1))
    y = np.arange(len(k))
    cols = [ss.RED if "반전" in s else ss.BLUE if "일치" in s else ss.MUTED for s in k["label"]]
    ax.axvline(overall, ymax=0.9, color=ss.GRAY, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(overall, -0.62, f"전체 {overall:.1f}%", ha="center", va="center", fontsize=10, color=ss.MUTED)
    ax.hlines(y, k["lo"] * 100, k["hi"] * 100, color=cols, lw=2.2, alpha=0.45)
    ax.scatter(k["rate"] * 100, y, color=cols, s=70, zorder=3)
    for x, name, ha in [(108, "맞아요", "right"), (117, "피드백", "right"), (127, "아니에요", "right")]:
        ax.text(x, -0.62, name, ha=ha, va="center", fontsize=10, color=ss.MUTED)
    for yi, r, c in zip(y, k.itertuples(), cols):
        ax.text(108, yi, f"{r.rate:.1%}", ha="right", va="center", fontsize=11, weight="semibold", color=c)
        ax.text(117, yi, f"{r.n}건", ha="right", va="center", color=ss.DARK)
        ax.text(127, yi, f"{r.no}건", ha="right", va="center", color=ss.DARK)
    ax.set_yticks(y, k["label"], fontsize=11, color=ss.DARK)
    ax.set_ylim(len(k) - 0.5, -0.95)
    ax.set_xlim(49, 127.5)
    ax.set_xticks(range(50, 101, 10), [f"{v}%" for v in range(50, 101, 10)])
    ax.spines["bottom"].set_bounds(50, 100)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ss.save(fig, "fig1_kind_rates")


def fig2():
    null = pd.read_csv(RES / "perm_null.csv")["gap"] * 100
    side = pd.read_csv(RES / "side_rates.csv").set_index("kind3")["rate"]
    observed = (side["match"] - side["twist"]) * 100
    # 막대 경계를 관측값에 맞춰 넘은 횟수가 막대 색으로 갈리게. perm_null 은 소수 넷째 자리까지라 그만큼 뺌
    cut, width = observed - 0.01, 2
    edges = cut + width * np.arange(-12, 4)
    n, _ = np.histogram(null, edges)
    over = int((null >= cut).sum())
    fig, ax = plt.subplots(figsize=(ss.W, 3.1))
    ax.bar(edges[:-1], n, width=width * 0.94, align="edge", color=[ss.RED if e >= cut else ss.GRAY for e in edges[:-1]])
    top = n.max()
    ax.vlines(null.mean(), 0, top * 1.08, color=ss.DARK, lw=1.2, ls=(0, (4, 3)))
    ax.text(null.mean(), top * 1.12, f"섞은 결과의 평균 {null.mean():.1f}%p", ha="center", va="bottom", color=ss.DARK)
    ax.vlines(observed, 0, top * 0.45, color=ss.RED, lw=2)
    ax.text(observed, top * 0.6, f"관측 {observed:.1f}%p", ha="center", color=ss.RED, fontsize=11.5, weight="semibold")
    ax.text(
        observed,
        top * 0.49,
        f"이 이상 벌어진 것은 {len(null):,}번 중 {over}번",
        ha="center",
        color=ss.RED,
    )
    ax.set_ylim(0, top * 1.24)
    ax.set_xlim(-10, 21)
    ax.set_xticks(range(-10, 21, 5), [f"{v}%p" if v else "0" for v in range(-10, 21, 5)])
    ax.set_yticks([0, 1000, 2000], ["0", "1,000", "2,000"])
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("맞아요 비율의 차이 (일치 쪽 - 반전 쪽)")
    ss.head(ax, unit="섞은 횟수")
    ss.save(fig, "fig2_perm_null")


def fig3():
    p = pd.read_csv(RES / "test_power.csv")
    order = ["sign test", "Fisher exact", "사람 안 permutation", "random intercept LR"]
    fig, axes = plt.subplots(1, 2, figsize=(ss.W, 2.9), sharey=True, width_ratios=[1, 1.35])
    y = np.arange(len(order))
    cols = [ss.RED if m == "sign test" else ss.BLUE for m in order]
    panels = [
        ("차이 없음", "차이가 없을 때 기각한 비율", 16.5, [0, 5, 10]),
        ("차이 있음", "차이가 있을 때 기각한 비율", 125, [0, 25, 50, 75, 100]),
    ]
    for ax, (scenario, name, right, ticks) in zip(axes, panels):
        d = p[p["scenario"] == scenario].set_index("method").loc[order]
        ci = np.array([wilson(round(r * n), n) for r, n in zip(d["reject_rate"], d["sims"])]) * 100
        ax.hlines(y, ci[:, 0], ci[:, 1], color=cols, lw=2.2, alpha=0.45)
        ax.scatter(d["reject_rate"] * 100, y, color=cols, s=60, zorder=3)
        for yi, v, c in zip(y, d["reject_rate"], cols):
            ax.text(right, yi, f"{v:.1%}", ha="right", va="center", fontsize=11, weight="semibold", color=c)
        ax.set_xlim(-right * 0.03, right)
        ax.set_xticks(ticks, [f"{t}%" for t in ticks])
        ax.spines["bottom"].set_bounds(0, ticks[-1])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ss.head(ax, name)
    axes[0].axvline(ALPHA * 100, color=ss.DARK, lw=1, ls=(0, (4, 3)), zorder=0)
    axes[0].set_yticks(y, order, color=ss.DARK, fontsize=10.5)
    axes[0].set_ylim(len(order) - 0.5, -0.5)
    ss.save(fig, "fig3_test_power")


def fig4():
    w = pd.read_csv(RES / "rank_worst.csv")
    mix = pd.read_csv(RES / "rank_mix.csv").set_index("method")
    methods = ["사전분포 하나", "묶음마다 따로", "평균만 묶음마다"]
    half, h = 0.36, 0.76
    fig, ax = plt.subplots(figsize=(ss.W, 5.0))
    at = {}
    for i, m in enumerate(methods):
        ax.text(i, -1.25, m, ha="center", va="center", fontsize=11.5, weight="semibold", color=ss.DARK)
        note = f"반전 쪽 {mix.loc[m, '반전 쪽']}칸\n5위 안에 1~2건짜리 {mix.loc[m, 'top5_n_le_2']}칸"
        ax.text(i, -0.35, note, ha="center", va="center", fontsize=10, color=ss.MUTED, linespacing=1.35)
        for r in w[w["method"] == m].itertuples():
            at[m, r.layer_key] = r.rank
            c = {"반전 쪽": ss.RED, "일치 쪽": ss.BLUE}.get(r.group)
            thin = r.n <= 2
            box = FancyBboxPatch(
                (i - half, r.rank - h / 2),
                2 * half,
                h,
                boxstyle="round,pad=0,rounding_size=0.06",
                fc="white" if thin else c or ss.LIGHT,
                ec=c or (ss.GRAY if thin else ss.LIGHT),
                lw=1.3,
                zorder=2,
            )
            ax.add_patch(box)
            ink = (c or ss.DARK) if thin or not c else "white"
            ax.text(i - half + 0.05, r.rank, r.group, va="center", color=ink)
            ax.text(i + half - 0.05, r.rank, f"{r.yes} / {r.n}", ha="right", va="center", color=ink)
    for i, (a, b) in enumerate(zip(methods, methods[1:])):
        for (m, key), rank in at.items():
            if m == a and (b, key) in at:
                ax.plot([i + half, i + 1 - half], [rank, at[b, key]], color=ss.GRAY, lw=1.2, zorder=1)
    for rank in range(1, 11):
        ax.text(-half - 0.06, rank, f"{rank}위", ha="right", va="center", color=ss.MUTED)
    ax.text(1, 11.0, "숫자는 맞아요 / 피드백 수, 속이 빈 칸은 피드백 1~2건", ha="center", va="center", color=ss.MUTED)
    ax.set_xlim(-0.62, 2 + half + 0.02)
    ax.set_ylim(11.4, -1.7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ss.save(fig, "fig4_rank_worst")


def fig5():
    df = load_feedback()
    df["no"] = 1 - df["yes"]
    no = df.pivot_table(index="person", columns="kind3", values="no", aggfunc="sum", fill_value=0)[list(SIDE)]
    who = no[no.sum(axis=1) > 0].sort_values(["twist", "match", "flexible"], ascending=False).index
    rest = df[~df["person"].isin(who)]
    m = pd.read_csv(RES / "glmm.csv").iloc[0]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(ss.W, 4.7), height_ratios=[3.1, 1])
    fig.get_layout_engine().set(hspace=0.06)

    right = len(who)
    for row, kind in enumerate(SIDE):
        if row:
            ax.axhline(row - 0.5, color=ss.LIGHT, lw=0.8)
        for col, person in enumerate(who):
            ys = df[(df["person"] == person) & (df["kind3"] == kind)]["yes"].sort_values().to_numpy()
            dy = (np.arange(len(ys)) - (len(ys) - 1) / 2) * 0.27
            c = [ss.RED if v == 0 else "white" for v in ys]
            ec = [ss.RED if v == 0 else ss.GRAY for v in ys]
            ax.scatter([col] * len(ys), row + dy, s=62, c=c, edgecolors=ec, linewidths=1.3, zorder=3)
        k = df[df["kind3"] == kind]
        ax.text(right + 1.1, row, f"맞아요 {(rest['kind3'] == kind).sum()}건", ha="center", va="center", color=ss.MUTED)
        ax.text(right + 3.9, row, f"{k['no'].sum()} / {len(k)}건", ha="center", va="center", fontsize=11)
        ax.texts[-1].set(color=ss.RED, weight="semibold")
    for x, s in [
        ((right - 1) / 2, f"아니에요를 남긴 {right}명 (세로 한 줄이 한 사람)"),
        (right + 1.1, f"나머지 {rest['person'].nunique()}명"),
        (right + 3.9, "아니에요 / 전체"),
    ]:
        ax.text(x, -0.72, s, ha="center", va="center", color=ss.DARK)
    ax.set_yticks(range(len(SIDE)), SIDE.values(), fontsize=11, color=ss.DARK)
    ax.set_xticks([])
    ax.set_xlim(-0.7, right + 5.2)
    ax.set_ylim(2.5, -0.95)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    ss.head(ax, "피드백 한 건씩: 채운 점이 아니에요, 빈 점이 맞아요")

    bx.hlines(0, m["or_lo"], m["or_hi"], color=ss.RED, lw=2.2, alpha=0.45)
    bx.scatter(m["odds_ratio"], 0, color=ss.RED, s=70, zorder=3)
    for v in ["or_lo", "odds_ratio", "or_hi"]:
        big = v == "odds_ratio"
        bx.text(m[v], -0.42, f"{m[v]:.2g}", ha="center", va="center", color=ss.RED, fontsize=12 if big else 10.5)
    bx.axvline(1, color=ss.DARK, lw=1, ls=(0, (4, 3)))
    bx.text(1.08, -0.42, "1 = 차이 없음", va="center", color=ss.DARK)
    bx.set_xscale("log")
    bx.set_xlim(0.005, 3)
    bx.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    bx.minorticks_off()
    bx.set_yticks([])
    bx.set_ylim(0.45, -0.8)
    bx.spines["left"].set_visible(False)
    ss.head(bx, "모형으로 추정한 odds ratio (반전 ÷ 일치)와 95% 범위, 로그 축")
    ss.save(fig, "fig5_no_by_person")


if __name__ == "__main__":
    ss.setup()
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
