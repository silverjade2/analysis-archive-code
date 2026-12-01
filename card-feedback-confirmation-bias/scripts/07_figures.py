"""그림 4장. 값은 outputs/results 의 CSV에서 읽기만 함"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import ALPHA, RES

GROUP_COLOR = {
    "반전 쪽": ss.ORANGE,
    "유연": ss.LIGHT_ORANGE,
    "일치 쪽": ss.BLUE,
    "강한 십성": ss.GRAY,
    "약한 십성": "#d4d4d8",
    "일간": ss.LIGHT,
    "합": ss.MUTED,
}


def fig1():
    k = pd.read_csv(RES / "kind_rates.csv")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(k))
    ax.vlines(x, k["lo"] * 100, k["hi"] * 100, color=ss.LIGHT, lw=7)
    cols = [ss.ORANGE if "반전" in name else ss.BLUE for name in k["label"]]
    ax.scatter(x, k["rate"] * 100, color=cols, s=55, zorder=3)
    for xi, r in zip(x, k.itertuples()):
        ax.text(xi + 0.13, r.rate * 100, f"{r.rate:.1%}\n{r.yes}/{r.n}", va="center", fontsize=9, color=ss.DARK)
    ax.set_xticks(x)
    ax.set_xticklabels(k["label"])
    ax.set_xlim(-0.5, len(k) - 0.3)
    ax.set_ylim(45, 103)
    ax.set_ylabel("맞아요 비율 (%)")
    ax.set_title("카드 종류별 맞아요 비율과 윌슨 95% 범위")
    ax.grid(axis="y")
    ss.save(fig, "fig1_kind_rates")


def fig2():
    null = pd.read_csv(RES / "perm_null.csv")["gap"] * 100
    t = pd.read_csv(RES / "tests.csv").set_index("method")
    side = pd.read_csv(RES / "side_rates.csv").set_index("kind3")["rate"]
    observed = (side["match"] - side["twist"]) * 100
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.hist(null, bins=40, color=ss.GRAY)
    ax.axvline(observed, color=ss.ORANGE, lw=2)
    ax.text(observed - 0.4, ax.get_ylim()[1] * 0.9, f"관측 {observed:.1f}%p", ha="right", color=ss.ORANGE, fontsize=10)
    ax.set_xlabel("일치 맞아요 비율 - 반전 맞아요 비율 (%p)")
    ax.set_ylabel("섞은 횟수")
    ax.set_title(f"사람 안에서 카드 종류만 섞은 {len(null):,}회. 단측 p = {t.loc['사람 안 permutation', 'p']:.3f}")
    ss.save(fig, "fig2_perm_null")


def fig3():
    p = pd.read_csv(RES / "test_power.csv").pivot(index="method", columns="scenario", values="reject_rate")
    order = ["sign test", "Fisher exact", "사람 안 permutation", "random intercept LR"]
    p = p.loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
    for ax, col, title in zip(
        axes, ["차이 없음", "차이 있음"], ["차이가 없을 때 기각한 비율", "차이가 있을 때 기각한 비율"]
    ):
        y = np.arange(len(order))
        cols = [ss.ORANGE if m == "sign test" else ss.BLUE for m in order]
        ax.barh(y, p[col], color=cols, height=0.6)
        for yi, v in zip(y, p[col]):
            ax.text(v + 0.01, yi, f"{v:.1%}", va="center", fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(order)
        ax.set_title(title)
        ax.set_xlim(0, 0.2 if col == "차이 없음" else 1.05)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].axvline(ALPHA, color=ss.DARK, lw=1, ls="--")
    axes[0].invert_yaxis()
    axes[0].text(ALPHA + 0.004, 0.2, "유의수준 5%", fontsize=8, va="center")
    ss.save(fig, "fig3_test_power")


def fig4():
    w = pd.read_csv(RES / "rank_worst.csv")
    methods = ["사전분포 하나", "묶음마다 따로", "평균만 묶음마다"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, m in enumerate(methods):
        d = w[w["method"] == m]
        ax.scatter(d["rank"], [i] * len(d), s=420, color=[GROUP_COLOR[g] for g in d["group"]], edgecolor="white")
        for r in d.itertuples():
            ax.text(r.rank, i, f"{r.yes}/{r.n}", ha="center", va="center", fontsize=8, color=ss.DARK)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("하위 순위 (1 = 가장 덜 동의받은 문장). 원 안은 맞아요 / 피드백 수")
    ax.set_title("사전분포를 두는 방식에 따른 하위 10칸")
    used = [g for g in GROUP_COLOR if g in set(w["group"])]
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=GROUP_COLOR[g]) for g in used]
    ax.legend(handles, used, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=len(used))
    ss.save(fig, "fig4_rank_worst")


if __name__ == "__main__":
    ss.setup()
    fig1()
    fig2()
    fig3()
    fig4()
