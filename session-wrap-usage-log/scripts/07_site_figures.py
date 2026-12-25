"""사이트 그림 5장. 값은 outputs/results 의 CSV 에서 읽기만 함

군집별 그림 2장(fig2, fig4)은 겹침 허용 건수 상위 8개만 이름을 적고 나머지 7개는 범위 하나로 묶음.
후보 A~D 의 군집은 모두 상위 8개에 있음. 적갈색은 세션 마감 도구(A)에 해당하는 것
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import RES

A_CLUSTERS = {"commit", "wrapup"}
TOP = 8
METHODS = [
    ("sum_overlap", "겹침 허용 합"),
    ("union_overlap", "합집합"),
    ("first", "첫 일치"),
    ("first_ctx", "짧은 응답 포함"),
    ("truth", "ground truth"),
]
# 점에서 이름까지의 거리(pt)와 정렬. precision 1.0 에 7개가 몰려 있어 위아래로 벌림
P_R_LABEL = {
    "question": (9, 6, "left"),
    "wording": (9, -7, "left"),
    "sql": (9, -4, "left"),
    "mac": (9, 5, "left"),
    "files": (9, 4, "left"),
    "wrapup": (9, -4, "left"),
    "scrape": (9, 0, "left"),
    "career": (0, 12, "center"),
    "commit": (-9, 0, "right"),
    "relay": (-9, 0, "right"),
    "summary": (0, 13, "center"),
    "tooling": (-7, -8, "right"),
    "report": (-9, 0, "right"),
    "ui": (9, 0, "left"),
    "notebook": (9, 0, "left"),
}


def color(cluster):
    return ss.RED if cluster in A_CLUSTERS else ss.BLUE


def bare(ax, *sides):
    for s in sides:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def row_names(ax, y, names, clusters):
    ax.set_yticks(y, names, fontsize=10.5)
    for t, k in zip(ax.get_yticklabels(), clusters):
        if k in A_CLUSTERS:
            t.set(color=ss.RED, fontweight="semibold")


def fig1():
    f = pd.read_csv(RES / "funnel.csv").set_index("step")
    total = f["remaining"].iloc[0]
    human = f["remaining"].iloc[-1]
    tool = f.loc["tool_result", "removed"]
    ide = f.loc["IDE 자동 삽입", "removed"]
    bg = f.loc["다른 세션이 쓴 첫 지시문", "removed"]
    second = ide + bg
    other = total - human - tool - second

    fig, ax = plt.subplots(figsize=(ss.W, 1.9))
    left = 0
    for n, col in [(human, ss.BLUE), (second, ss.DARK), (other, ss.GRAY), (tool, ss.LIGHT)]:
        ax.barh(0, n, left=left, color=col, height=0.5, edgecolor="white", lw=1.2)
        left += n

    ax.text(0, 0.32, f"사람이 입력\n{human:,}개 ({human / total:.0%})", va="bottom", fontsize=11, fontweight="semibold")
    ax.text(human + second + 250, 0.32, f"1차에서 뺀 나머지\n{other:,}개", va="bottom", fontsize=10.5, color="#3f3f46")
    ax.text(
        human + second + other + tool / 2,
        0,
        f"도구 실행 결과 (tool_result) {tool:,}개 ({tool / total:.0%})",
        ha="center",
        va="center",
        fontsize=10.5,
    )
    mid = human + second / 2
    ax.plot([mid, mid], [-0.27, -0.44], color=ss.DARK, lw=1)
    ax.text(
        mid - 60,
        -0.48,
        f"2차에서 뺀 {second}개: IDE 자동 삽입 {ide}, 다른 세션이 쓴 첫 지시문 {bg}",
        va="top",
        fontsize=10.5,
    )
    ax.set_xlim(0, total)
    ax.set_ylim(-0.75, 0.72)
    ax.set(xticks=[], yticks=[])
    ax.axis("off")
    ss.save(fig, "fig1_composition")


def fig2():
    # perm_max 는 그 규칙이 맨 앞에 온 순서라 겹침 허용 건수와 같음
    c = pd.read_csv(RES / "cluster_counts.csv")
    c = c[c["cluster"] != "other"].sort_values("overlap_n", ascending=False).reset_index(drop=True)
    top, rest = c.head(TOP), c.iloc[TOP:]
    fig, ax = plt.subplots(figsize=(ss.W, 4.1))
    for y, r in enumerate(top.itertuples()):
        ax.barh(y, r.perm_max - r.perm_min, left=r.perm_min, height=0.42, color=color(r.cluster), alpha=0.28, lw=0)
        ax.scatter(r.first_n, y, color=color(r.cluster), s=62, zorder=3, edgecolors="white", lw=1)
        ax.text(r.perm_max + 9, y, f"{r.perm_min} ~ {r.perm_max}", va="center", fontsize=10.5)
    lo, hi = rest["perm_min"].min(), rest["perm_max"].max()
    ax.barh(TOP, hi - lo, left=lo, height=0.42, color=ss.LIGHT, lw=0)
    ax.text(hi + 9, TOP, f"모두 {hi}건 이하", va="center", fontsize=10.5, color=ss.MUTED)

    first = top.iloc[0]
    ax.text(first["first_n"], -0.42, f"기본 순서 {first['first_n']}", ha="center", va="bottom", fontsize=10.5)
    ax.text(first["perm_max"] + 9, -0.42, "순서를 바꾼 범위", va="bottom", fontsize=10.5, color=ss.MUTED)
    row_names(ax, range(TOP + 1), [*top["label"], f"나머지 {len(rest)}개 군집"], top["cluster"])
    ax.set_ylim(TOP + 0.5, -0.95)
    ax.set_xlim(0, 430)
    ax.set_xticks(range(0, 401, 100))
    ax.set_xlabel("첫 일치로 센 메시지 수")
    bare(ax, "left")
    ss.save(fig, "fig2_cluster_counts")


def fig3():
    e = pd.read_csv(RES / "eval_clusters.csv")
    fig, ax = plt.subplots(figsize=(ss.W, 4.7))
    ax.scatter(
        e["first_precision"],
        e["first_recall"],
        color=[color(k) for k in e["cluster"]],
        s=62,
        zorder=3,
        edgecolors="white",
        lw=1,
    )
    for r in e.itertuples():
        dx, dy, ha = P_R_LABEL[r.cluster]
        ours = r.cluster in A_CLUSTERS
        ax.annotate(
            r.label,
            (r.first_precision, r.first_recall),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=10,
            color=ss.RED if ours else ss.DARK,
            fontweight="semibold" if ours else "normal",
        )
    split = 0.827  # 두 무리 사이(0.741 과 0.913)의 가운데
    low = (e["first_precision"] < split).sum()
    ax.axvline(split, color=ss.GRAY, lw=1, ls=(0, (4, 3)))
    for x, s in [(0.4, f"다른 의도를 끌어오는 {low}개"), (split, f"잡으면 맞지만 많이 놓치는 {len(e) - low}개")]:
        ax.annotate(
            s,
            (x, 1),
            xytext=(0, 26),
            xycoords=ax.get_xaxis_transform(),
            textcoords="offset points",
            fontsize=11.5,
            fontweight="semibold",
        )
    ax.set_xlim(0.4, 1.2)
    ax.set_ylim(0.2, 0.85)
    ax.set_xticks(np.arange(0.4, 1.01, 0.1))
    ax.set_yticks(np.arange(0.2, 0.81, 0.2))
    ax.spines["bottom"].set_bounds(0.4, 1.0)
    ax.spines["left"].set_bounds(0.2, 0.8)
    ax.set_xlabel("precision (잡은 것 중 맞은 비율)", loc="left")
    ss.head(ax, unit="recall (실제 그 의도 중 잡은 비율)")
    ss.save(fig, "fig3_rule_precision_recall")


def fig4():
    e = pd.read_csv(RES / "eval_clusters.csv")
    e["before"] = e["first_n"] - e["truth_n"]
    e["after"] = e["ctx_n"] - e["truth_n"]
    is_top = e["overlap_n"].rank(ascending=False) <= TOP
    top = e[is_top].sort_values("after", ascending=False).reset_index(drop=True)
    rest = e[~is_top]
    fig, ax = plt.subplots(figsize=(ss.W, 4.3))
    ax.axvline(0, color=ss.DARK, lw=1, zorder=1)
    for y, r in enumerate(top.itertuples()):
        col = color(r.cluster)
        ax.plot([r.before, r.after], [y, y], color=col, lw=2.2, alpha=0.45, zorder=2)
        ax.scatter(r.before, y, facecolors="white", edgecolors=col, s=50, lw=1.5, zorder=3)
        ax.scatter(r.after, y, color=col, s=62, zorder=3, edgecolors="white", lw=1)
        x = 0 if -40 < r.after < 0 else r.after  # 0 바로 왼쪽 점은 값을 세로선 너머에
        ax.text(x + 7, y, f"{r.after:+d}", va="center", fontsize=10.5, fontweight="semibold", color=col)
    lo, hi = rest["after"].min(), rest["after"].max()
    ax.barh(TOP, hi - lo, left=lo, height=0.36, color=ss.LIGHT, lw=0, zorder=0)
    ax.text(hi + 7, TOP, f"{lo:+d} ~ {hi:+d}", va="center", fontsize=10.5, color=ss.MUTED)

    first = top.iloc[0]
    ax.text(first["before"] + 6, -0.4, "붙이기 전", ha="right", va="bottom", fontsize=10.5, color=ss.MUTED)
    ax.text(first["after"], -0.4, "붙인 뒤", ha="center", va="bottom", fontsize=10.5)
    row_names(ax, range(TOP + 1), [*top["label"], f"나머지 {len(rest)}개 군집"], top["cluster"])
    ax.set_ylim(TOP + 0.5, -0.95)
    ax.set_xlim(-205, 125)
    ax.set_xticks(range(-200, 101, 100), ["-200", "-100", "0 (ground truth)", "+100"])
    ax.set_xlabel("센 메시지 수 - ground truth (왼쪽은 작게, 오른쪽은 크게 셈)")
    bare(ax, "left")
    ss.save(fig, "fig4_context_truth")


def fig5():
    c = pd.read_csv(RES / "eval_candidates.csv").set_index("candidate")
    fig, ax = plt.subplots(figsize=(ss.W, 3.6))
    ys = [0, 1, 2, 3, 4.35]  # ground truth 줄은 정규식 네 줄과 띄움
    for y, (m, _) in zip(ys, METHODS):
        ax.plot([0, c[m].max()], [y, y], color=ss.LIGHT, lw=1.2, zorder=1)
        for k, n in c[m].items():
            top1 = n == c[m].max()
            col = ss.RED if k == "A" else ss.BLUE
            ax.scatter(n, y, color=col, s=110 if top1 else 62, zorder=3, edgecolors="white", lw=1)
            ax.text(
                n,
                y - 0.2,
                f"{k} {n}" if k in "AB" else k,
                ha="center",
                va="bottom",
                fontsize=11 if top1 else 10,
                color=col,
                fontweight="semibold" if top1 else "normal",
            )
    for x, (k, name) in zip([0, 0.283, 0.611, 0.872], c["name"].items()):
        ax.annotate(
            f"{k} {name}",
            (x, 1),
            xytext=(0, 8),
            xycoords="axes fraction",
            textcoords="offset points",
            fontsize=10.5,
            color=ss.RED if k == "A" else ss.BLUE,
            fontweight="semibold" if k == "A" else "normal",
        )
    ax.set_yticks(ys, [name for _, name in METHODS], fontsize=10.5)
    ax.set_ylim(4.75, -0.75)
    ax.set_xlim(0, 800)
    ax.set_xticks(range(0, 801, 200))
    ax.set_xlabel("후보에 해당하는 메시지 수")
    bare(ax, "left")
    ss.save(fig, "fig5_candidates")


ss.setup()
for f in [fig1, fig2, fig3, fig4, fig5]:
    f()
