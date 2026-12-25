"""그림 5장

- fig1~3: 02, 04의 결과 CSV
- fig4, fig5: 막대 높이는 03이 쓴 data/scored_synthetic.csv에서 다시 집계, 인원 라벨은 04의 결과 CSV
- fig3, fig5 색: LIGHT 항목 단계와 같음, GRAY 한 단계 좋게 나옴, RED 경고인데 안정으로 / 주의뿐인데 경고로 나옴
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import DATA, PARAMS, RES
from sitestyle import BLUE, DARK, GRAY, LIGHT, MUTED, RED, W, head, save, setup

setup()

# fig1. 체온 항목 점수
cv = pd.read_csv(RES / "item_curves.csv")
t = cv[cv.item == "temperature"]
p = PARAMS["temperature"]
steps = pd.read_csv(RES / "boundary_steps.csv").query("item == 'temperature'").set_index("over_by")
drop, limit = steps.loc[0.01], steps.loc[2.5]

fig, ax = plt.subplots(figsize=(W, 3.7))
ax.axvspan(p["normal_low"], p["normal_high"], color=LIGHT, alpha=0.6, lw=0)
for x in (p["lower_limit"], p["upper_limit"]):
    ax.plot([x, x], [0, 104], color=MUTED, ls=":", lw=1)
    ax.text(x, 106, f"위험 임계치\n{x:.1f}℃", ha="center", va="bottom", fontsize=10, color=MUTED)
ax.text(36.75, 106, "정상범위\n36.0 ~ 37.5℃", ha="center", va="bottom", fontsize=10, color=MUTED)
ax.plot(t.value, t.score_current, color=GRAY, lw=2.4)
ax.plot(t.value, t.score_v2, color=BLUE, lw=2.4)
ax.plot([p["normal_high"], drop.value], [100, drop.score_current], color=RED, lw=3)
ax.plot(drop.value, drop.score_current, "o", color=RED, ms=6)
ax.plot(limit.value, limit.score_v2, "o", color=BLUE, ms=6)
ax.text(37.42, 53, f"37.51℃에서\n{drop.score_current:.1f}점", ha="right", va="center", color=RED, fontweight="semibold")
ax.text(38.02, 10, "원본", color=MUTED, fontsize=11.5, fontweight="semibold")
ax.text(38.72, 64, "재설계", color=BLUE, fontsize=11.5, fontweight="semibold")
ax.text(40.08, 9, f"{limit.score_v2:.1f}점", color=BLUE, fontweight="semibold")
ax.set_xlim(34.4, 40.7)
ax.set_ylim(0, 104)
ax.set_yticks([0, 50, 100])
ax.set_xlabel("체온 (℃)")
ax.grid(axis="y")
ax.annotate("항목 점수", (0, 1), xytext=(-24, 10), textcoords="offset points", xycoords="axes fraction", color=MUTED)
save(fig, "fig1_boundary_cliff")

# fig2. k별 재설계 곡선
kc = pd.read_csv(RES / "k_curves.csv")
marks = pd.read_csv(RES / "k_curve_marks.csv").set_index("k")
fig, ax = plt.subplots(figsize=(W, 3.5))
ax.axvline(1, color=MUTED, ls=":", lw=1)
ax.text(1.06, 62, "위험 임계치에 닿았을 때 점수", color=DARK, fontweight="semibold")
for k, color, lw, ls, y in ((4, GRAY, 2, "-", 50), (6, BLUE, 3.2, "-", 40), (8, DARK, 1.6, (0, (4, 2)), 30)):
    c = kc[kc.k == k]
    ax.plot(c.d, c.score, color=color, lw=lw, ls=ls)
    ax.plot(1, marks.loc[k, "1.0"], "o", color=color, ms=5)
    ax.plot([1.06, 1.14], [y, y], color=color, lw=lw, ls=ls)
    used = " (사용)" if k == 6 else ""
    weight = "semibold" if k == 6 else "normal"
    ax.text(1.17, y, f"k = {k}{used}", va="center", color=DARK, fontweight=weight)
    ax.text(1.49, y, f"{marks.loc[k, '1.0']:.1f}점", va="center", ha="right", color=DARK, fontweight=weight)
mid = marks["0.5"]
ax.text(0.54, 74, f"중간 지점에서는\n셋 다 {mid.min():.0f} ~ {mid.max():.0f}점", va="center", color=MUTED)
ax.plot([0.5, 0.5], [0, mid.max()], color=MUTED, ls=":", lw=1)
ax.plot([0.505, 0.55], [59, 67], color=MUTED, lw=0.8)
ax.set_xlim(0, 1.5)
ax.set_ylim(0, 103)
ax.set_xticks([0, 0.5, 1, 1.5], ["0\n정상 경계", "0.5\n중간", "1\n위험 임계치", "1.5"])
ax.set_yticks([0, 50, 100])
ax.set_xlabel("정규화 편차 d")
head(ax, unit="항목 점수")
save(fig, "fig2_k_curves")

# fig3. 방식 4종의 점수 단계. 항목 단계 안정 120명은 네 방식 모두 안정이라 뺌
ct = pd.read_csv(RES / "stage_crosstab.csv").set_index(["item_stage", "method"])
METHODS = {
    "current": "원본 점수",
    "current_penalized": "원본 + 보정계수",
    "v2": "재설계 점수",
    "v2_capped": "재설계 + 단계 캡",
}
FILL = {
    "경고": {"안정": RED, "주의": GRAY, "경고": LIGHT},
    "주의": {"안정": GRAY, "주의": LIGHT, "경고": RED},
}
fig, axes = plt.subplots(2, 1, figsize=(W, 5.3))
for ax, stage, name in zip(
    axes, FILL, ("위험한 항목이 있는 사람 (항목 단계 경고)", "주의 항목만 있는 사람 (항목 단계 주의)")
):
    for i, m in enumerate(METHODS):
        n = ct.loc[(stage, m)]
        total, left = n.sum(), 0
        for shown, fill in FILL[stage].items():
            v = n[f"score_{shown}"]
            if v == 0:
                continue
            ax.barh(i, v, left=left, color=fill, height=0.68, edgecolor="white", lw=1 if v > 1 else 0)  # 1명도 보이게
            wide = v / total > 0.1
            if wide or shown != "경고":
                txt = f"{shown} {v}" if wide else f"{v}"
                ax.text(left + v / 2, i, txt, ha="center", va="center", color="white" if fill == RED else DARK)
            else:  # 막대 끝의 좁은 칸은 바깥에
                ax.text(total * 1.012, i, f"{shown} {v}", va="center", color=RED if fill == RED else MUTED)
            left += v
    ax.set_yticks(range(4), METHODS.values(), fontsize=10.5, color=DARK)
    ax.set_xlim(0, total * 1.1)
    ax.set_ylim(3.5, -0.5)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    head(ax, f"{name} {total}명", "막대 안은 그 방식이 매긴 단계와 사람 수" if stage == "경고" else "")
save(fig, "fig3_stage_crosstab")

df = pd.read_csv(DATA / "scored_synthetic.csv")
comp = df[df.missing_count == 0]

# fig4. 주의 항목만 있는 사람의 원본 점수. x0.75 뒤 50 미만이 되는 자리는 원본 점수 200/3
co = comp[comp.item_stage_v2 == "주의"].score_current
over = pd.read_csv(RES / "penalty_overjudge.csv").iloc[0]
cut = 200 / 3
edges = np.linspace(0, 100, 31)  # 50과 200/3이 구간 경계에 걸리게
cnt, _ = np.histogram(co, edges)
fig, ax = plt.subplots(figsize=(W, 3.6))
colors = [RED if 49.9 < a < cut - 0.1 else GRAY for a in edges[:-1]]
ax.bar(edges[:-1], cnt, width=100 / 30, align="edge", color=colors, edgecolor="white", lw=0.8)
top = cnt.max() * 1.05
for x in (50, cut):
    ax.plot([x, x], [0, top * 1.22], color=MUTED, ls=":", lw=1.2)
for x, n, lab, c in (
    (30, over.n_base_below_50, "원래 경고", MUTED),
    ((50 + cut) / 2, over.n_base_50_to_66_7, "보정으로 경고", RED),
    ((cut + 100) / 2, over.n_caution_only - over.n_penalized_below_50, "보정 뒤 주의", MUTED),
):
    ax.text(x, top * 1.21, f"{lab}\n{n}명", ha="center", va="top", color=c, fontsize=11, fontweight="semibold")
ax.set_xlim(10, 100)
ax.set_ylim(0, top * 1.22)
ax.set_yticks([0, 50, 100])
ax.set_xticks([20, 40, 50, cut, 80, 100], ["20", "40", "50\n경고 기준", "66.7\n보정 뒤 기준", "80", "100"])
ax.set_xlabel("원본 점수 (보정 전)")
ax.grid(axis="y")
head(ax, unit="사람 수")
save(fig, "fig4_penalty_overjudge")

# fig5. 재설계 점수 분포. 항목 단계 안정 120명은 전부 100점이라 뺌
q = pd.read_csv(RES / "score_by_item_stage.csv").set_index("item_stage_v2")
edges = np.arange(10, 101, 5)
fig, axes = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True, sharey=True)
for ax, stage, name in zip(axes, FILL, ("항목 단계 경고", "항목 단계 주의")):
    n = ct.loc[(stage, "v2")]
    cnt, _ = np.histogram(comp[comp.item_stage_v2 == stage].score_v2, edges)
    shown = ["경고" if a < 50 else "주의" if a < 70 else "안정" for a in edges[:-1]]
    ax.bar(edges[:-1], cnt, width=5, align="edge", color=[FILL[stage][s] for s in shown], edgecolor="white", lw=0.8)
    for x in (50, 70):
        ax.axvline(x, color=MUTED, ls=":", lw=1.2)
    for x, s in ((30, "경고"), (60, "주의"), (85, "안정")):
        hot = stage == "경고" and s == "안정"
        ax.text(
            x,
            122,
            f"점수 단계 {s} {n[f'score_{s}']}명",
            ha="center",
            va="center",
            color=RED if hot else MUTED,
            fontweight="semibold" if hot else "normal",
        )
    ax.set_yticks([0, 50, 100])
    ax.grid(axis="y")
    head(ax, f"{name} {n.sum()}명 (중앙값 {q.loc[stage, '50%']:.1f}점)", "사람 수")
axes[0].set_ylim(0, 132)
axes[1].set_xlim(10, 100)
axes[1].set_xticks([10, 30, 50, 70, 90, 100])
axes[1].set_xlabel("재설계 종합 점수")
save(fig, "fig5_score_by_item_stage")
