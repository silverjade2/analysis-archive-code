"""사이트용 그림 6장. 01~05의 그림은 분석 확인용이라 그대로 둠

- fig1, fig2: data/usage_profiles.csv에서 요일 평균 프로파일과 total_usage 분포. fig2의 군집 구간은 02의 CSV
- fig3: 세 전처리의 교차표를 한 장에 (02의 fig2, 03의 fig3, fig4를 합침). fig4 번호는 비워 둠
- fig5~7: 04, 05의 결과 CSV. fig5 위 패널은 inertia를 앞 k와 뺀 값
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sitestyle import BLUE, DARK, GRAY, LIGHT, MUTED, RED, W, head, save, setup

setup()
SEED = 42
N_THIN = 15  # 군집마다 얇게 그릴 기기 수. noise는 15대 전부
base = Path(__file__).resolve().parents[1]
res = base / "outputs" / "results"

KO = {
    "morning": "아침집중",
    "night": "야간집중",
    "intermittent": "간헐고강도",
    "allday_low": "종일저강도",
    "noise": "이상집단",
}
LABELS = ["morning", "night", "allday_low", "intermittent", "noise"]

df = pd.read_csv(base / "data" / "usage_profiles.csv")
hour_cols = [c for c in df.columns if c.startswith("u_")]
hourly = pd.DataFrame(df[hour_cols].to_numpy().reshape(len(df), 7, 24).mean(axis=1))
size = df["true_cluster"].value_counts()

# fig1. 정답 군집 4개 + 노이즈 15대. 마지막 칸은 선 설명
fig, axes = plt.subplots(2, 3, figsize=(W, 4.3), sharex=True, sharey=True)
for ax, lab in zip(axes.ravel(), ["morning", "night", "intermittent", "allday_low", "noise"]):
    sub = hourly[df["true_cluster"] == lab]
    ax.plot(sub.sample(N_THIN, random_state=SEED).T.to_numpy(), color=GRAY, lw=0.7, alpha=0.55)
    ax.plot(sub.mean().to_numpy(), color=RED if lab == "noise" else BLUE, lw=2.6)
    head(ax, KO[lab], f"{lab} {len(sub)}대")
    ax.set_xticks([0, 6, 12, 18], ["0시", "6시", "12시", "18시"])
    ax.set_yticks([0, 5, 10])
    ax.set_ylim(0, 10.3)
    ax.grid(axis="y")
axes[0, 2].tick_params(labelbottom=True)
key = axes[1, 2]
key.axis("off")
for y, c, lw, text in ((7.6, BLUE, 2.6, "군집 평균"), (5.6, GRAY, 0.9, f"기기 {N_THIN}대")):
    key.plot([1, 5], [y, y], color=c, lw=lw)
    key.text(6.5, y, text, va="center", color=DARK)
key.text(1, 2.6, "세로축은 사용 강도\n(0~10, 요일 평균)", va="center", fontsize=10, color=MUTED)
save(fig, "fig1_true_profiles")

# fig2. scaling 없는 군집 경계를 정답 군집별 total_usage 위에
rng = np.random.default_rng(SEED)
bands = pd.read_csv(res / "naive_usage_by_pred.csv")
fig, ax = plt.subplots(figsize=(W, 3.7))
for i, b in enumerate(bands.itertuples()):
    ax.axvspan(b.min, b.max, color=LIGHT if i % 2 == 0 else "#f1f1f3", alpha=0.8, lw=0)
    ax.text(np.sqrt(b.min * b.max), -0.62, f"군집 {b.pred_cluster}\n{b.count}대", ha="center", va="bottom", color=DARK)
for y, lab in enumerate(LABELS):
    x = df.loc[df["true_cluster"] == lab, "total_usage"]
    c = RED if lab == "noise" else BLUE
    ax.scatter(x, y + rng.uniform(-0.3, 0.3, len(x)), s=9, color=c, alpha=0.55, lw=0)
ax.set_xscale("log")
ax.set_xticks([250, 500, 1000, 2000, 4000], ["250", "500", "1,000", "2,000", "4,000"])
ax.minorticks_off()
ax.set_xlim(215, 5600)
ax.set_ylim(4.5, -0.5)
ax.set_yticks(range(5), [f"{KO[lab]}\n{lab}" for lab in LABELS])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("total_usage (로그 축)")
save(fig, "fig2_naive_kmeans")

# fig3. 전처리 세 가지의 교차표. 열은 예측 군집이고 최다 정답 라벨 순서로 맞춤
ari = pd.read_csv(res / "scaling_compare.csv")["ARI"]
SHADE = LinearSegmentedColormap.from_list("shade", ["#ffffff", BLUE])
PANELS = [
    ("scaling 없음", "naive_crosstab.csv", bands["pred_cluster"].astype(str).tolist(), None),
    ("표준화", "crosstab_standard.csv", ["3", "0", "1", "2"], (3, 2)),
    ("로그 + 표준화", "crosstab_log_standard.csv", ["2", "3", "1", "0"], (4, 2)),
]
fig, axes = plt.subplots(1, 3, figsize=(W, 3.6), sharey=True)
for ax, (name, csv, cols, absorbed), a in zip(axes, PANELS, ari):
    ct = pd.read_csv(res / csv, index_col=0)
    n = ct.loc[LABELS, cols].to_numpy()
    share = n / n.sum(axis=1, keepdims=True)
    for i in range(5):
        for j in range(4):
            hit = (i, j) == absorbed
            c = RED if hit else SHADE(share[i, j] * 0.95)
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, facecolor=c, edgecolor=LIGHT, lw=0.8))
            if n[i, j]:
                white = hit or share[i, j] > 0.7
                ax.text(j, i, n[i, j], ha="center", va="center", color="white" if white else DARK)
    head(ax, name, f"ARI {a:.3f}")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(4.5, -0.5)
    ax.set_xticks(range(4), ct.loc["All", cols])
    ax.set_yticks(range(5), [f"{KO[lab]}\n{lab}" for lab in LABELS])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
axes[1].set_xlabel("예측 군집 4개의 크기 (대)")
save(fig, "fig3_scaling_compare")

# fig5. k를 고른 두 지표
sweep = pd.read_csv(res / "k_sweep.csv").set_index("k")
drop = -sweep["inertia"].diff().dropna()
sil = sweep["silhouette"]
best = sil.idxmax()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W, 4.6), sharex=True)
ax1.bar(drop.index, drop, width=0.62, color=[RED if k == best else GRAY for k in drop.index])
for k, v in drop.items():
    ax1.text(k, v + 500, f"{v:,.0f}", ha="center", va="bottom", color=RED if k == best else DARK)
head(ax1, "inertia 감소폭", "k를 하나 늘렸을 때 군집 내 제곱합이 줄어든 양")
ax1.set_ylim(0, 32000)
ax1.set_yticks([])
ax1.spines["left"].set_visible(False)
ax2.plot(sil.index, sil, color=GRAY, lw=2, marker="o", ms=6)
ax2.plot(best, sil[best], "o", color=RED, ms=9)
for k, v in sil.items():
    ax2.text(k, v + 0.03, f"{v:.3f}", ha="center", va="bottom", color=RED if k == best else DARK)
head(ax2, "silhouette", "1에 가까울수록 군집이 잘 떨어짐")
ax2.set_ylim(0, 0.52)
ax2.set_yticks([0, 0.2, 0.4])
ax2.grid(axis="y")
ax2.set_xticks(sweep.index, [f"k={k}" for k in sweep.index])
save(fig, "fig5_k_sweep")

# fig6. 군집마다 k=4, k=5 막대 한 쌍. 회색이 최다 라벨, 색은 섞여 들어온 라벨
ct4, ct5 = (pd.read_csv(res / f"crosstab_k{k}.csv", index_col=0).drop(index="All", columns="All") for k in (4, 5))
fig, ax = plt.subplots(figsize=(W, 4.2))
for g, lab in enumerate(LABELS):
    for d, (k, ct) in enumerate(((4, ct4), (5, ct5))):
        y = g * 1.25 + d * 0.5
        ax.text(-4, y, f"k={k}", ha="right", va="center", fontsize=10, color=MUTED)
        col = next((c for c in ct.columns if ct[c].idxmax() == lab), None)
        if col is None:
            ax.text(3, y, "없음 (종일저강도 군집 안에 있음)", va="center", color=RED)
            continue
        main, rest = ct.loc[lab, col], ct[col].drop(lab)
        rest = rest[rest > 0].sort_values(ascending=False)
        ax.barh(y, main, height=0.42, color=RED if lab == "noise" else GRAY)
        if main > 100:
            ax.text(main / 2, y, f"{main}", ha="center", va="center", color=DARK)
        else:
            ax.text(main + 3, y, f"{main}대", va="center", color=RED)
        if rest.empty:
            continue
        big = rest.index[0] if rest.iloc[0] >= 10 else None
        c = RED if big == "noise" else BLUE
        ax.barh(y, rest.sum(), left=main, height=0.42, color=c)
        text = f"+ {KO[big]} {rest.iloc[0]}대" if big else f"+ 그 밖 {rest.sum()}대"
        ax.text(main + rest.sum() + 3, y, text, va="center", color=c)
ax.set_yticks([g * 1.25 + 0.25 for g in range(5)], [f"{KO[lab]}\n{lab}" for lab in LABELS])
ax.tick_params(axis="y", length=0, pad=34)
ax.set_xticks([])
ax.set_xlim(0, 330)
ax.set_ylim(5.85, -0.35)
ax.spines[["left", "bottom"]].set_visible(False)
save(fig, "fig6_k4_vs_k5")

# fig7. 군집별 평균 z-score. 색 범위는 자르지 않음 (이상집단 +6.4까지)
z = pd.read_csv(res / "cluster_zscore.csv", index_col=0)
info = pd.read_csv(res / "cluster_labels.csv").set_index("cluster")
order = [4, 1, 2, 0, 3]
COLS = [
    "새벽\n0~5시",
    "아침\n6~10시",
    "낮\n11~16시",
    "저녁\n17~20시",
    "밤\n21~23시",
    "주말\n비율",
    "버스트성",
    "총사용량",
]
DIV = LinearSegmentedColormap.from_list("div", [BLUE, "#ffffff", RED])
lim = z.abs().to_numpy().max()
fig, ax = plt.subplots(figsize=(W, 3.3))
ys = [0, 1, 2, 3, 4.25]
for y, c in zip(ys, order):
    for j, v in enumerate(z.loc[c]):
        ax.add_patch(
            plt.Rectangle((j - 0.48, y - 0.46), 0.96, 0.92, facecolor=DIV(0.5 + v / lim / 2), edgecolor=LIGHT, lw=0.8)
        )
        strong = abs(v) >= 1
        ax.text(
            j,
            y,
            f"{v:+.2f}".replace("-", "−"),
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold" if strong else "normal",
            color="white" if v > 4 else DARK if strong else MUTED,
        )
names = [info.loc[c, "label"].split(": ")[0].replace("[이상집단] ", "") for c in order]
units = ["", "", "", "", "이상집단 "]
ax.set_yticks(ys, [f"{n}\n{u}{info.loc[c, 'n']}대" for n, u, c in zip(names, units, order)])
ax.get_yticklabels()[-1].set_color(RED)
ax.set_xticks(range(8), COLS)
ax.xaxis.tick_top()
ax.tick_params(length=0)
ax.set_xlim(-0.5, 7.5)
ax.set_ylim(4.75, -0.5)
ax.spines[:].set_visible(False)
save(fig, "fig7_cluster_zscore")
