"""사이트용 그림 6장. 값은 outputs/results 의 CSV에서 읽기만 함

fig2부터 빨강은 군집이나 규칙이 답하지 못한 사람에만 씀. 취업 완료는 슬레이트, 이탈은 회색
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import sitestyle as ss

RES = Path(__file__).resolve().parents[1] / "outputs" / "results"

GROUPS = [
    ("recent_career", "최근 경력\n신입"),
    ("newgrad", "경력 없는\n신입"),
    ("mover", "이직 준비"),
    ("explorer", "탐색형"),
    ("hired", "취업 완료"),
    ("lapsed", "이탈"),
]
# seed 42 기준 K-means 군집 번호. 구성(js_cluster_composition.csv)을 보고 붙인 이름
CLUSTER_NAMES = {0: "활동 신입", 1: "입력 빈약·저활동", 2: "탐색·이직", 3: "비활성", 4: "입력 빈약·활동"}
DORMANT = 3


def composition():
    comp = pd.read_csv(RES / "js_cluster_composition.csv", index_col="cluster")
    return comp[[k for k, _ in GROUPS]]


def bare(ax):
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def fig1():
    sw = pd.read_csv(RES / "js_k_sweep.csv").set_index("k")["silhouette"]
    fig, ax = plt.subplots(figsize=(ss.W, 2.9))
    ax.plot(sw.index, sw, color=ss.BLUE, marker="o", ms=5)
    ax.plot([5], [sw[5]], marker="o", ms=9, color=ss.RED)
    ax.annotate(
        f"k=5 채택  {sw[5]:.3f}",
        (5, sw[5]),
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        color=ss.RED,
        weight="semibold",
    )
    for k, name, dy in [(sw.idxmax(), "최대", 10), (sw.idxmin(), "최소", -20)]:
        ax.annotate(
            f"{name} {sw[k]:.3f}", (k, sw[k]), xytext=(0, dy), textcoords="offset points", ha="center", color=ss.DARK
        )
    ax.set_ylim(0, 0.5)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlim(1.6, 10.6)
    ax.set_xticks(sw.index)
    ax.set_xlabel("군집 수 k")
    ax.grid(axis="y")
    ss.head(ax, unit="silhouette (1에 가까울수록 군집이 뚜렷함)")
    ss.save(fig, "fig1_k_sweep")


def fig2():
    comp = composition()
    share = comp.div(comp.sum(axis=1), axis=0)
    total = comp.sum() / comp.to_numpy().sum()
    hot = {(0, "recent_career"), (4, "recent_career"), (DORMANT, "hired"), (DORMANT, "lapsed")}
    ys = {0: 0, 2: 1, 4: 2, 1: 3, DORMANT: 4}
    y_all = 5.35
    scale = 0.56 / share.to_numpy().max()  # 열 너비 1, 가장 긴 막대 0.56

    fig, ax = plt.subplots(figsize=(ss.W, 4.1))
    for i, (key, name) in enumerate(GROUPS):
        x0 = i + (0.15 if i >= 4 else 0)
        for c, y in ys.items():
            on = (c, key) in hot
            ax.barh(y, share.loc[c, key] * scale, left=x0, height=0.6, color=ss.RED if on else ss.GRAY)
            ax.text(
                x0 + 0.93,
                y,
                f"{share.loc[c, key]:.0%}",
                ha="right",
                va="center",
                color=ss.RED if on else "#3f3f46",
                weight="semibold" if on else "normal",
            )
        ax.barh(y_all, total[key] * scale, left=x0, height=0.6, color=ss.BLUE)
        ax.text(x0 + 0.93, y_all, f"{total[key]:.0%}", ha="right", va="center", color=ss.DARK, weight="semibold")
        ax.plot([x0 + total[key] * scale] * 2, [-0.4, y_all - 0.3], color=ss.BLUE, lw=0.9)
        ax.plot([x0, x0], [-0.4, y_all + 0.4], color="#d4d4d8", lw=0.8)
        ax.text(x0, -0.6, name, ha="left", va="bottom", color=ss.DARK, linespacing=1.15)
    for x0, x1, name in [(0, 3.93, "활동 중"), (4.15, 6.08, "활동을 멈춤")]:
        ax.plot([x0, x1], [-1.75, -1.75], color="#a1a1aa", lw=0.8)
        ax.text(x0, -1.85, name, ha="left", va="bottom", color=ss.MUTED)
    ax.set_yticks(
        [*ys.values(), y_all],
        [f"{CLUSTER_NAMES[c]}\n{comp.loc[c].sum():,}명" for c in ys] + [f"전체\n{comp.to_numpy().sum():,}명"],
    )
    ax.set_xlim(-0.05, 6.12)
    ax.set_ylim(y_all + 0.45, -2.35)
    bare(ax)
    ss.save(fig, "fig2_cluster_composition")


def fig2b():
    n = composition().sum(axis=1)
    cnt = pd.read_csv(RES / "js_article_counts.csv")
    by = cnt[cnt["item"] == "stopped_by_cluster"]
    stopped = pd.Series(by["n"].to_numpy(), index=by["key"].astype(int))
    outside = int(cnt.loc[cnt["item"] == "stopped_outside_dormant", "n"].iloc[0])
    total = int(cnt.loc[cnt["item"] == "stopped_total", "n"].iloc[0])
    order = [DORMANT, *stopped.drop(DORMANT).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(ss.W, 3.0))
    for y, c in enumerate(order):
        color = ss.BLUE if c == DORMANT else ss.RED
        ax.barh(y, n[c], height=0.62, color=ss.LIGHT)
        ax.barh(y, stopped[c], height=0.62, color=color)
        ax.text(n[c] + 25, y, f"{stopped[c]:,} / {n[c]:,}명 ({stopped[c] / n[c]:.0%})", va="center", color=ss.DARK)
    x = 2860
    ax.plot([x - 30, x, x, x - 30], [0.7, 0.7, 4.3, 4.3], color=ss.RED, lw=1.2)
    ax.text(
        x + 35,
        2.5,
        f"비활성 군집 밖\n{outside:,}명\n(멈춘 {total:,}명의 {outside / total:.0%})",
        va="center",
        color=ss.RED,
        weight="semibold",
        linespacing=1.35,
    )
    ax.set_yticks(range(len(order)), [CLUSTER_NAMES[c] for c in order])
    ax.set_xlim(0, 3900)
    ax.set_ylim(4.5, -0.5)
    bare(ax)
    ss.head(ax, unit=f"활동을 멈춘 사람 / 군집 전체 (6,000명 전체에서는 {total / n.sum():.0%})")
    ss.save(fig, "fig2b_stopped_by_cluster")


def fig3():
    prof = pd.read_csv(RES / "js_dormant_profile.csv", index_col="truth_outcome")
    metrics = [
        ("logins_180d", "로그인 (회)"),
        ("views_180d", "공고 조회 (회)"),
        ("applies_180d", "지원 (회)"),
        ("days_since_login", "마지막 로그인 뒤 (일)"),
        ("profile_completeness", "프로필 완성도"),
    ]
    fig, ax = plt.subplots(figsize=(ss.W, 3.7))
    for y, (col, _) in enumerate(metrics):
        h, la = prof.loc["hired", col], prof.loc["lapsed", col]
        for dy, v, name, color, txt in [
            (-0.19, h, "취업 완료", ss.BLUE, "white"),
            (0.19, la, "이탈", ss.GRAY, ss.DARK),
        ]:
            ax.barh(y + dy, v / h, height=0.36, color=color)
            ax.text(0.015, y + dy, name, va="center", color=txt)
            ax.text(v / h + 0.012, y + dy, f"{v:.2f}", va="center", color=ss.DARK)
        ax.text(1.28, y, f"{la / h:.0%}", ha="right", va="center", color=ss.DARK, weight="semibold", fontsize=11.5)
    ax.text(1.28, -0.58, "취업 완료 대비 이탈", ha="right", va="bottom", color=ss.MUTED)
    ax.set_yticks(range(len(metrics)), [m[1] for m in metrics])
    ax.set_xlim(0, 1.3)
    ax.set_ylim(4.5, -0.9)
    bare(ax)
    ss.save(fig, "fig3_dormant_split")


def fig3b():
    k = pd.read_csv(RES / "js_dormant_known.csv").iloc[0]
    n, seen, hired, lapsed = (int(k[c]) for c in ["hired_or_lapsed", "hired_by_offer_event", "hired", "lapsed"])
    unknown = int(k["unknown"])
    fig, ax = plt.subplots(figsize=(ss.W, 2.5))
    kw = {"height": 0.62, "edgecolor": "white", "linewidth": 1.5}
    ax.barh(0, seen, color=ss.BLUE, **kw)
    ax.barh(0, unknown, left=seen, color=ss.RED, **kw)
    ax.barh(1, hired, color=ss.BLUE, **kw)
    ax.barh(1, lapsed, left=hired, color=ss.GRAY, **kw)
    mid = {"ha": "center", "va": "center"}
    ax.text(seen / 2, 0, f"취업 확인\n{seen}명", color="white", linespacing=1.25, **mid)
    ax.text(
        seen + unknown / 2,
        0,
        f"확인할 수 없음 {unknown}명 ({unknown / n:.0%})",
        color="white",
        weight="semibold",
        **mid,
    )
    ax.text((seen + hired) / 2, 1, f"취업 완료 {hired}명", color="white", **mid)
    ax.text(hired + lapsed / 2, 1, f"이탈 {lapsed}명", color=ss.DARK, **mid)
    # 확인할 수 없는 683명이 실제로는 어떻게 나뉘는지
    for a, b in [(seen, hired), (hired, n)]:
        ax.plot([a + 4, a + 4, b - 4, b - 4], [1.4, 1.48, 1.48, 1.4], color=ss.RED, lw=1.2)
        ax.text((a + b) / 2, 1.56, f"{unknown}명 중 {(b - a) / unknown:.0%}", ha="center", va="top", color=ss.RED)
    ax.plot([seen, seen], [0.31, 1.48], color=ss.RED, lw=1, ls=(0, (3, 2)))
    ax.set_yticks([0, 1], ["채용 진행\n상태로 보면", "실제\n(가상데이터)"])
    ax.set_xlim(0, n)
    ax.set_ylim(1.95, -0.4)
    bare(ax)
    ss.save(fig, "fig3b_dormant_known")


def fig4():
    t = pd.read_csv(RES / "js_target_rule.csv").iloc[0]
    truth, picked, hit, missed = (
        int(t[c]) for c in ["truth_recent_career", "rule_hit", "rule_hit_true", "missed_sparse"]
    )
    fig, ax = plt.subplots(figsize=(ss.W, 2.5))
    kw = {"height": 0.7, "edgecolor": "white", "linewidth": 1.5}
    # 둘 다 맞은 1,021명이 같은 자리에 오게 놓음
    ax.fill_between([missed, truth], 0.35, 0.57, color=ss.LIGHT, lw=0)
    ax.barh(0, missed, color=ss.RED, **kw)
    ax.barh(0, hit, left=missed, color=ss.BLUE, **kw)
    ax.barh(0.92, hit, left=missed, color=ss.BLUE, **kw)
    ax.barh(0.92, picked - hit, left=truth, color=ss.GRAY, **kw)
    mid = {"ha": "center", "va": "center", "linespacing": 1.25}
    ax.text(missed / 2, 0, f"놓침\n경력 칸 빔\n{missed}명", color="white", weight="semibold", **mid)
    ax.text(missed + hit / 2, 0, f"규칙이 잡음 {hit:,}명", color="white", **mid)
    ax.text(missed + hit / 2, 0.92, f"맞음 {hit:,}명", color="white", **mid)
    ax.text(truth + (picked - hit) / 2, 0.92, f"틀림\n탐색형\n{picked - hit}명", color=ss.DARK, **mid)
    ax.text(truth + 25, 0, f"recall {t['recall']:.3f}", va="center", color=ss.DARK, weight="semibold")
    ax.text(
        missed - 25,
        0.92,
        f"precision\n{t['precision']:.3f}",
        ha="right",
        va="center",
        color=ss.DARK,
        weight="semibold",
        linespacing=1.25,
    )
    ax.set_yticks([0, 0.92], [f"실제 최근\n경력 신입\n{truth:,}명", f"규칙이\n고른 사람\n{picked:,}명"])
    ax.set_xlim(0, truth + picked - hit)
    ax.set_ylim(1.32, -0.4)
    bare(ax)
    ss.save(fig, "fig4_target_rule")


if __name__ == "__main__":
    ss.setup()
    for f in (fig1, fig2, fig2b, fig3, fig3b, fig4):
        f()
