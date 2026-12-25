"""사이트용 그림 7, 8, 10, 11. 09의 CSV만 읽음"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import RES
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patheffects import withStroke
from sitestyle import BLUE, DARK, GRAY, MUTED, RED, W, head, save, setup

SLATE = LinearSegmentedColormap.from_list("slate", ["#f1f2f4", BLUE, "#1f2830"])


def bare(ax, *sides):
    for s in sides:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


setup()
summary = pd.read_csv(RES / "leakage_anatomy_summary.csv").set_index("metric")["value"]

ev = pd.read_csv(RES / "login_around_consent.csv")
x, yc, yn = ev["rel_day"].to_numpy(), ev["consented_rate"].to_numpy(), ev["not_consented_rate"].to_numpy()
d1 = summary["consented: login rate on day +1"]
pre_c = summary["consented: mean daily login rate, day -30..-1"]
pre_n = summary["not_consented: mean daily login rate, day -30..-1"]
post_c = summary["consented: mean daily login rate, day +8..+60"]
post_n = summary["not_consented: mean daily login rate, day +8..+60"]
ratio = summary["ratio consented / not_consented: mean daily login rate, day +8..+60"]
fig, ax = plt.subplots(figsize=(W, 3.9))
post = x >= 0
ax.axvspan(-0.5, 60, color=RED, alpha=0.06, lw=0)
ax.fill_between(x[post], yn[post], yc[post], color=RED, alpha=0.18, lw=0)
ax.axvline(-0.5, color=BLUE, lw=1.6)
ax.plot(x, yn, color=GRAY, lw=2)
ax.plot(x, yc, color=DARK, lw=2)
ax.text(-15.2, 0.975, "v1과 v2가 모두 보는 구간", color=BLUE, ha="center", va="top", fontweight="semibold")
ax.text(29.7, 0.975, "v1만 보는 구간", color=RED, ha="center", va="top", fontweight="semibold")
ax.text(3.2, 0.82, f"동의 다음 이틀 {d1:.0%}, 결과표 확인 로그인", color=DARK, va="center")
ax.text(-15.2, 0.36, f"평균 {pre_c:.0%} 대 {pre_n:.0%}", color=DARK, ha="center")
ax.text(34, 0.36, f"8 ~ 60일 평균 {post_c:.0%} 대 {post_n:.0%}, {ratio:.1f}배", color=RED, ha="center")
ax.text(61, yc[-1], "동의", color=DARK, va="center", fontweight="semibold")
ax.text(61, yn[-1], "비동의", color=MUTED, va="center", fontweight="semibold")
ax.set_xlim(-30, 60)
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xticks([-20, 0, 20, 40, 60], ["20일 전", "동의일", "20일 뒤", "40일 뒤", "60일 뒤"])
ax.grid(axis="y")
bare(ax, "left")
head(ax, unit="그날 로그인한 유저 비율")
save(fig, "fig7_login_around_consent")

sc = pd.read_csv(RES / "oof_scores.csv")
neg = sc[sc["matching_use_yn"] == 0]
quad = pd.read_csv(RES / "score_quadrants.csv").set_index("quadrant")
t1 = summary["quadrants: v1 list threshold (min OOF score)"]
t2 = summary["quadrants: v2 list threshold (min OOF score)"]
fig, ax = plt.subplots(figsize=(W, 5.2))
hb = ax.hexbin(
    neg["score_v1"],
    neg["score_v2"],
    C=neg["truth_p_consent"],
    gridsize=28,
    cmap=SLATE,
    vmin=0.5,
    vmax=1.0,
    mincnt=3,
    linewidths=0.3,
    edgecolors="white",
)
CASE = [withStroke(linewidth=5, foreground="white")]  # 짙은 칸 위에서도 보이게
ax.axvline(t1, color=RED, lw=2, path_effects=CASE)
ax.axhline(t2, color=BLUE, lw=2, path_effects=CASE)


def tag(px, py, name, label, c, **kw):
    r = quad.loc[name]
    ax.annotate(
        f"{label}\n{int(r['n']):,}명, 확률 {r['mean_truth_p']:.2f}",
        (px, py),
        annotation_clip=False,
        color=c,
        fontweight="semibold",
        linespacing=1.35,
        **kw,
    )


tag(t1 / 2, 1.02, "v2 list only", "v2 리스트에만", BLUE, va="bottom", ha="center")
tag(1.02, 1.02, "both lists", "두 리스트 모두", DARK, va="bottom", ha="right")
tag(1.02, 0.7, "v1 list only", "v1 리스트에만", RED, va="center")
tag(0.4, 0.3, "neither", "어느 쪽도 아님", MUTED, va="center")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
ax.set_yticks([0.25, 0.5, 0.75, 1], ["0.25", "0.5", "0.75", "1"])
ax.set_xlabel("v1 점수")
head(ax, unit="v2 점수")
cax = ax.inset_axes([0.4, 0.1, 0.4, 0.035])
cb = fig.colorbar(hb, cax=cax, orientation="horizontal", ticks=[0.5, 0.75, 1.0])
cb.outline.set_visible(False)
cax.set_title("칸 안 유저의 ground truth 동의 확률", fontsize=10, fontweight="normal", color=MUTED, pad=5)
cax.tick_params(length=0)
ax.tick_params(length=0)
save(fig, "fig8_score_plane")

roc = pd.read_csv(RES / "roc_curves.csv")
auc = pd.read_csv(RES / "oof_auc_vs_oracle.csv").set_index("model")["AUC"]
KEYS = {"v1": "v1 snapshot", "v2": "v2 time cut", "oracle": "oracle (true propensity)"}
grid = np.linspace(0, 1, 501)
tpr = {k: np.interp(grid, *roc.loc[roc["model"] == m, ["fpr", "tpr"]].to_numpy().T) for k, m in KEYS.items()}
fig, ax = plt.subplots(figsize=(W, 4.6))
ax.fill_between(grid, tpr["oracle"], tpr["v1"], color=RED, alpha=0.12, lw=0)
ax.plot([0, 1], [0, 1], color=GRAY, lw=1)
ax.plot(grid, tpr["v2"], color=BLUE, lw=2.2)
ax.plot(grid, tpr["oracle"], color=DARK, lw=1.8, ls=(0, (4, 2)))
ax.plot(grid, tpr["v1"], color=RED, lw=2.4)
BIG = dict(fontsize=12, fontweight="semibold", va="center")
ax.text(0.14, 0.82, f"v1 snapshot  AUC {auc[KEYS['v1']]:.3f}", color=RED, **BIG)
ax.text(0.14, 0.7, "동의 결과를 미리 봐야\n갈 수 있는 구간", color=RED, va="center", linespacing=1.4)
for k, lab, note, c, at, (tx, ty) in (
    ("oracle", "oracle 상한", "동의 확률을 그대로 알고 줄 세운 값", DARK, 0.5, (0.6, 0.5)),
    ("v2", "v2 cutoff", "동의 전날까지만 본 모델", BLUE, 0.3, (0.4, 0.28)),
):
    ax.plot([at, tx + 0.02], [np.interp(at, grid, tpr[k]), ty + 0.04], color=c, lw=0.9)
    ax.text(tx, ty, f"{lab}  AUC {auc[KEYS[k]]:.3f}", color=c, **BIG)
    ax.text(tx, ty - 0.065, note, color=c, va="center")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
pct = ["0%", "25%", "50%", "75%", "100%"]
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], pct)
ax.set_yticks([0.25, 0.5, 0.75, 1], pct[1:])
ax.set_xlabel("비동의 유저를 동의로 잘못 고른 비율 (FPR)")
head(ax, unit="동의 유저를 찾아낸 비율 (TPR)")
ax.tick_params(length=0)
save(fig, "fig10_roc_curves")

dc = pd.read_csv(RES / "score_deciles.csv")
base = summary["deciles: non-consented mean truth propensity"]
fig, ax = plt.subplots(figsize=(W, 3.9))
ax.axhline(base, color=DARK, lw=1.2, ls=(0, (4, 2)))
ax.text(10.3, base + 0.006, f"비동의 전체 {base:.3f}", color=DARK, ha="right", va="bottom")
for key, c in (("v1", RED), ("v2", BLUE)):
    d = dc[dc["score"] == key]
    y = d["mean_truth_p"].to_numpy()
    ax.plot(d["decile"], y, marker="o", ms=6.5, color=c, lw=2)
    ax.text(0.8, y[0], f"{key} {y[0]:.3f}", color=c, ha="right", va="center", fontsize=12, fontweight="semibold")
ax.set_xlim(-0.35, 10.3)
ax.set_ylim(0.57, 0.92)
ax.set_xticks(range(1, 11), ["상위\n10%"] + [str(i) for i in range(2, 10)] + ["하위\n10%"])
ax.set_yticks([0.6, 0.7, 0.8])
ax.set_xlabel("각 점수로 나눈 10분위")
ax.grid(axis="y")
bare(ax, "left")
head(ax, unit="분위 안 유저의 ground truth 동의 확률 평균")
save(fig, "fig11_score_deciles")
