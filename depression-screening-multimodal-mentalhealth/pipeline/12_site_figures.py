"""사이트용 그림 9장. 값은 outputs/results CSV

CSV에 없어 여기서 계산하는 값
- fig5 "우연만으로" 선. 무관한 feature의 화자 η² 기댓값 (참가자 수 - 1) / (녹음 수 - 1)
- fig6 텍스트 모델의 참가자 점수 (OOF 확률을 free-speech 5과제에서 평균)
- fig8 "환자군이면 우울" 규칙의 AUC (그룹 x 라벨 교차표 네 칸)
"""

import _path  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import DATA, NARRATIVE_TASKS, PHQ_CUTOFF, RESULTS, SEED, TASK_KO, TASKS
from sitestyle import BLUE, DARK, GRAY, MUTED, RED, W, head, save, setup

setup()
R = RESULTS
# 글 전체에서 같은 색. 우울 BLUE, 우울 아님 GRAY, 환자군인데 우울 아님(remission) RED


# ---- fig1
hist = pd.read_csv(R / "eda_phq9_hist.csv")
ct = pd.read_csv(R / "eda_group_by_label.csv").set_index("group")
fig, axes = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True, sharey=True)
for ax, grp, name in zip(axes, ["control", "patient"], ["대조군", "환자군"]):
    h = hist[hist.group == grp]
    low = RED if grp == "patient" else GRAY
    ax.bar(h.phq9, h.n, width=0.82, color=[BLUE if v >= PHQ_CUTOFF else low for v in h.phq9])
    ax.axvline(PHQ_CUTOFF - 0.5, color=DARK, ls="--", lw=1)
    below, above = ct.loc[grp, "not_depressed"], ct.loc[grp, "depressed"]
    ax.text(9.1, 112, f"우울 아님 {below:,}명", ha="right", color=RED if grp == "patient" else DARK, weight="semibold")
    ax.text(9.9, 112, f"우울 {above:,}명", ha="left", color=BLUE, weight="semibold")
    head(ax, f"{name} {below + above:,}명", "점수별 사람 수")
    ax.set_yticks([0, 50, 100])
    ax.set_ylim(0, 135)
axes[1].set_xticks([0, 5, 10, 15, 20, 25])
axes[1].set_xlabel(f"PHQ-9 점수 (점선: 우울 라벨 기준 {PHQ_CUTOFF}점)")
save(fig, "fig1_cohort")

# ---- fig2
sc = pd.read_csv(R / "split_comparison.csv").set_index(["split", "model"]).par_auc_mean
rows = [("audio_knn", "음성 k-NN"), ("audio_gbm", "음성 GBM"), ("fusion", "융합"), ("text", "텍스트")]
fig, ax = plt.subplots(figsize=(W, 3.5))
for y, (m, name) in enumerate(rows):
    mixed, fair = sc["recording_random", m], sc["participant", m]
    c = RED if m == "audio_knn" else BLUE
    ax.plot([fair, mixed], [y, y], color=c, lw=5, alpha=0.3, solid_capstyle="butt", zorder=1)
    ax.scatter([mixed], [y], s=80, facecolor="white", edgecolor=c, lw=1.8, zorder=2)
    ax.scatter([fair], [y], s=80, color=c, zorder=3)
    ax.text(fair - 0.004, y, f"{fair:.3f}", ha="right", va="center", color=c, weight="semibold")
    ax.text(mixed + 0.004, y, f"{mixed:.3f}", ha="left", va="center", color=MUTED)
    ax.text(1.034, y, f"−{mixed - fair:.3f}", ha="right", va="center", color=c, weight="semibold", fontsize=12)
fair, mixed = sc["participant", "audio_knn"], sc["recording_random", "audio_knn"]
ax.text(fair, -0.42, "사람을 먼저 나눔", ha="center", va="bottom", color=RED)
ax.text(mixed, -0.42, "녹음을 섞어 나눔", ha="center", va="bottom", color=MUTED)
ax.text(1.034, -0.42, "내려간 폭", ha="right", va="bottom", color=MUTED)
prior = sc["recording_random", "speaker_prior"]
ax.plot([prior, prior], [-0.3, 3.4], color=MUTED, ls=":", lw=1.2)
ax.text(prior - 0.003, 3.4, "누가 말했는지만 알 때 1.000", ha="right", va="center", color=MUTED)
ax.set_yticks(range(4), [n for _, n in rows], fontsize=11)
ax.set_ylim(3.65, -0.8)
ax.set_xlim(0.82, 1.036)
ax.set_xticks([0.85, 0.9, 0.95, 1.0])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("참가자 단위 AUC (seed 3개 평균)")
save(fig, "fig2_split_leakage")

# ---- fig3
ta = pd.read_csv(R / "task_ablation.csv").pivot(index="task", columns="model", values="auc")
fig, ax = plt.subplots(figsize=(W, 4.6))
pos = {t: i + (0.9 if i >= len(NARRATIVE_TASKS) else 0) for i, t in enumerate(TASKS)}
for t, y in pos.items():
    r = ta.loc[t]
    speech = t in NARRATIVE_TASKS
    ax.scatter([r.audio], [y], s=70, color=GRAY, zorder=2)
    ax.text(r.audio - 0.0045, y, f"{r.audio:.2f}", ha="right", va="center", color="#52525b")
    ax.scatter([r.fusion], [y], s=150, facecolor="none", edgecolor=DARK, lw=1.4, zorder=3)
    if speech:
        ax.scatter([r.text], [y], s=70, color=BLUE, zorder=2)
        ax.text(r.text + 0.0045, y, f"{r.text:.2f}", ha="left", va="center", color=BLUE, weight="semibold")
        ax.text(r.fusion + 0.006, y, f"{r.fusion:.2f}", ha="left", va="center", color=DARK)
    else:
        ax.text(0.755, y, "텍스트 없음 (모두 같은 문장)", ha="left", va="center", color=RED)
first = ta.loc[TASKS[0]]
for v, name, c in [(first.audio, "음성", "#52525b"), (first.text, "텍스트", BLUE), (first.fusion, "융합", DARK)]:
    ax.text(v, -0.38, name, ha="center", va="bottom", color=c, weight="semibold")
ax.set_yticks(list(pos.values()), [TASK_KO[t] for t in pos])
ax.set_ylim(8.4, -1.7)
ax.set_xlim(0.7, 0.88)
ax.text(0.7, -1.15, "자기 말로 하는 과제 (free-speech)", ha="left", va="center", color=DARK, weight="semibold")
ax.text(0.7, 5.12, "정해진 문장을 읽는 과제 (read-speech)", ha="left", va="center", color=DARK, weight="semibold")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xticks([0.7, 0.75, 0.8, 0.85])
ax.set_xlabel("과제 하나로 학습한 AUC (무작위 0.5, 사람을 먼저 나눔)")
save(fig, "fig3_task_modality")

# ---- fig4
ld = pd.read_csv(R / "label_definition_comparison.csv")
q = pd.read_csv(R / "label_definition_prob_quantiles.csv")
mean = ld[ld.tokens == "full"].set_index("trained_on")
groups = [
    ("control", 0, "대조군, 우울 아님", GRAY, "mean_prob_control_not_depressed"),
    ("patient", 0, "환자군, 우울 아님\n(remission)", RED, "mean_prob_patient_not_depressed"),
    ("patient", 1, "환자군, 우울", BLUE, "mean_prob_patient_depressed"),
]
fig, axes = plt.subplots(2, 1, figsize=(W, 4.9), sharex=True, sharey=True)
for ax, trained, title in zip(
    axes, ["group_label", "phq_label"], ["환자군 여부로 학습한 모델", "PHQ-9 라벨로 학습한 모델"]
):
    ax.axvline(0.5, color=MUTED, ls="--", lw=1, zorder=0)
    for y, (g, lab, _, c, col) in enumerate(groups):
        p = q[(q.trained_on == trained) & (q.group == g) & (q.label_depressed == lab)].set_index("quantile").prob
        ax.plot([p[0.1], p[0.9]], [y, y], color=c, lw=1.6, zorder=1)
        ax.plot([p[0.25], p[0.75]], [y, y], color=c, lw=11, solid_capstyle="butt", zorder=2)
        ax.scatter([p[0.5]], [y], s=34, color="white", edgecolor=DARK, lw=1, zorder=3)
        ax.text(
            1.1,
            y,
            f"{mean.loc[trained, col]:.2f}",
            ha="right",
            va="center",
            fontsize=12,
            color=DARK if c == GRAY else c,
            weight="semibold",
        )
    ax.text(1.1, -0.72, "평균", ha="right", va="center", color=MUTED)
    ax.set_title(title, pad=6)
    ax.set_yticks(range(3), [g[2] for g in groups])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(2.6, -1.0)
axes[1].set_xlim(0, 1.1)
axes[1].set_xticks([0, 0.25, 0.5, 0.75, 1.0])
axes[1].set_xlabel("녹음마다 매긴 우울 확률 (흰 점 중앙값, 굵은 막대 25 ~ 75%, 가는 선 10 ~ 90%)")
save(fig, "fig4_label_definition")

# ---- fig5
va = pd.read_csv(R / "eda_audio_variance_decomposition.csv").set_index("feature")
mfcc = [f"mfcc{i}" for i in range(1, 7)]
va.loc["mfcc"] = va.loc[mfcc].mean()  # 여섯 개가 0.93 ~ 0.94라 한 줄로
va = va.drop(index=mfcc).sort_values("eta2_speaker", ascending=False)
NAME = {
    "mfcc": "MFCC 1 ~ 6 (평균)",
    "f0_mean": "f0 평균",
    "f0_sd": "f0 변동",
    "f0_range": "f0 범위",
    "loudness_mean": "음량 평균",
    "loudness_sd": "음량 변동",
    "hnr": "HNR",
    "speech_rate": "말속도",
    "pause_ratio": "쉼 비율",
    "mean_pause": "쉼 길이",
    "voiced_ratio": "유성음 비율",
    "spectral_flux": "spectral flux",
    "duration_sec": "녹음 길이",
}
n_p = ct.to_numpy().sum()
chance = (n_p - 1) / (n_p * len(TASKS) - 1)
fig, ax = plt.subplots(figsize=(W, 5.0))
for y, (f, r) in enumerate(va.iterrows()):
    ax.plot([r.eta2_label, r.eta2_speaker], [y, y], color=GRAY, lw=1.4, alpha=0.7, zorder=1)
    ax.scatter([r.eta2_label], [y], s=48, facecolor="white", edgecolor=BLUE, lw=1.6, zorder=3)
    ax.scatter([r.eta2_speaker], [y], s=56, color=RED, zorder=3)
    ax.text(r.eta2_speaker + 0.02, y, f"{r.eta2_speaker:.0%}", va="center", color=RED)
top = va.iloc[0]
ax.text(top.eta2_speaker, -0.6, "누가 말했는가", ha="center", va="bottom", color=RED, weight="semibold")
ax.text(-0.01, -0.6, "우울 라벨", ha="left", va="bottom", color=BLUE, weight="semibold")
ax.plot([chance, chance], [-0.3, len(va) - 0.1], color=MUTED, ls=":", lw=1.2, zorder=0)
ax.text(chance + 0.012, len(va) + 0.1, f"우연만으로 {chance:.0%}", va="center", color=MUTED)
ax.set_yticks(range(len(va)), [NAME.get(f, f) for f in va.index])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_ylim(len(va) + 0.6, -1.5)
ax.set_xlim(-0.02, 1.06)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("feature 분산 중 설명하는 비율 (η²)")
save(fig, "fig5_audio_variance")

# ---- fig6
emo = pd.read_csv(R / "emotion_transfer_participant_scores.csv")
oof = pd.read_csv(R / "split_comparison_oof_seed0.csv", usecols=["recording_id", "participant__text"])
oof[["participant_id", "task"]] = oof.recording_id.str.split("_", n=1, expand=True)
txt = oof[oof.task.isin(NARRATIVE_TASKS)].groupby("participant_id").participant__text.mean().rename("p").reset_index()
txt = txt.merge(pd.read_csv(DATA / "participants.csv")[["participant_id", "label_depressed"]], on="participant_id")
tr = pd.read_csv(R / "emotion_transfer.csv")
auc = tr[tr.level == "participant"].auc.tolist()
fig, axes = plt.subplots(2, 1, figsize=(W, 4.8), sharex=True, sharey=True)
bins = np.arange(0.1, 0.9001, 0.025)
for ax, v, y, name, a, at in [
    (axes[0], emo.neg, emo.y, "감정 모델의 부정 정서 점수", auc[0], [(0.45, 10.5, "right"), (0.71, 10.5, "left")]),
    (
        axes[1],
        txt.p,
        txt.label_depressed,
        "같은 발화로 직접 학습한 텍스트 모델",
        auc[1],
        [(0.3, 9, "center"), (0.7, 9.6, "center")],
    ),
]:
    for lab, c, word in [(0, GRAY, "우울 아님"), (1, BLUE, "우울")]:
        g = v[y == lab]
        w = np.full(len(g), 100 / len(g))
        ax.hist(g, bins=bins, weights=w, color=c, alpha=0.55)
        ax.hist(g, bins=bins, weights=w, histtype="step", color=c, lw=1.4)
        tx, ty, ha = at[lab]
        ax.text(tx, ty, f"{word} {len(g):,}명", ha=ha, color=c if lab else "#52525b", weight="semibold")
    head(ax, name, "집단 안 비율")
    ax.text(1.0, 0.84, f"AUC {a:.2f}", transform=ax.transAxes, ha="right", fontsize=14, color=DARK, weight="semibold")
    ax.set_yticks([0, 5, 10], ["0%", "5%", "10%"])
axes[0].set_xlim(0.08, 0.96)
axes[0].set_ylim(0, 15)
axes[1].set_xlabel("참가자별 점수 (0 ~ 1)")
save(fig, "fig6_emotion")

# ---- fig7
tf = pd.read_csv(R / "top_features_phq_label_kinds.csv")
tf = tf[tf.coef > 0].copy()
tf["label"] = [" ".join(t.split("/")[0] for t in f.split()) for f in tf.feature]
tf = tf.drop_duplicates("label").head(14).reset_index(drop=True)
care = tf.kind == "치료맥락"
fig, ax = plt.subplots(figsize=(W, 4.4))
ax.barh(tf.index, tf.coef, height=0.72, color=np.where(care, RED, GRAY))
for i, r in tf.iterrows():
    ax.text(r.coef + 0.02, i, f"{r.coef:.2f}", va="center", color=RED if care[i] else "#52525b")
ax.set_yticks(tf.index, tf.label, fontsize=10.5)
for lab, c in zip(ax.get_yticklabels(), care):
    lab.set_color(RED if c else "#52525b")
ax.invert_yaxis()
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 2.15)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.text(2.15, 11.2, "치료 어휘", ha="right", color=RED, weight="semibold", fontsize=12)
ax.text(2.15, 12.2, "그 밖의 형태소", ha="right", color="#52525b", weight="semibold", fontsize=12)
head(ax, "", "우울 쪽 계수 (logistic regression)")
save(fig, "fig7_text_features")

# ---- fig8
sg = pd.read_csv(R / "subgroup_auc.csv")
sg = sg[sg.model == "fusion"].set_index("subgroup")
seeds = pd.read_csv(R / "split_comparison_by_seed.csv")
rec_auc = seeds[(seeds.seed == SEED) & (seeds.split == "participant") & (seeds.model == "fusion")].rec_auc.iloc[0]
share = ct.loc["patient"] / ct.sum()
rule_auc = (1 + share.depressed - share.not_depressed) / 2
rows = [
    (0, "all", "전체 (녹음 8건 평균)", DARK),
    (1.5, "patient", "환자군 안에서만", RED),
    (2.5, "control", "대조군 안에서만", RED),
    (4, "직장인", "직장인", BLUE),
    (5, "비직장인", "비직장인", BLUE),
    (6, "F", "여성", BLUE),
    (7, "M", "남성", BLUE),
]
fig, ax = plt.subplots(figsize=(W, 4.6))
total = sg.loc["all"].auc
ax.plot([total, total], [0, 9.9], color=GRAY, ls="--", lw=1, zorder=0)
for y, key, _, c in rows:
    r = sg.loc[key]
    ax.plot([r.ci_low, r.ci_high], [y, y], color=c, lw=2, zorder=1)
    ax.scatter([r.auc], [y], s=70, color=c, zorder=2)
    ax.text(0.985, y, f"{r.auc:.3f}", ha="right", va="center", color=c, weight="semibold")
    ax.text(1.02, y, f"{int(r.n):,}명", ha="right", va="center", color=MUTED)
extra = [
    (8.5, rec_auc, "전체 (녹음 한 건씩)", "16,000건"),
    (9.5, rule_auc, "모델 없이 환자군이면 우울", "2,000명"),
]
for y, v, _, n in extra:
    ax.scatter([v], [y], s=70, facecolor="white", edgecolor=DARK, lw=1.6, zorder=2)
    ax.text(0.985, y, f"{v:.3f}", ha="right", va="center", color=DARK, weight="semibold")
    ax.text(1.02, y, n, ha="right", va="center", color=MUTED)
ax.set_yticks([r[0] for r in rows] + [e[0] for e in extra], [r[2] for r in rows] + [e[2] for e in extra])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_ylim(10.1, -0.7)
ax.set_xlim(0.8, 1.02)
ax.set_xticks([0.8, 0.85, 0.9, 0.95])
ax.set_xlabel("AUC (가로선 95% CI, 무작위 0.5)")
save(fig, "fig8_subgroup_auc")

# ---- fig9
cal = pd.read_csv(R / "calibration_deciles.csv")
fig, ax = plt.subplots(figsize=(W, 4.3))
ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
ax.plot(cal.mean_pred, cal.observed, color=BLUE, lw=2, marker="o", ms=7)
ax.text(0.93, 0.86, "예측 = 실제", ha="left", va="center", color=MUTED)
ax.text(0.48, 0.78, "실제가 예측보다 높음", ha="right", va="center", color=DARK)
ax.text(0.36, 0.09, "실제가 예측보다 낮음", ha="left", va="center", color=DARK)
for i, dy in [(0, -0.09), (9, 0.06)]:
    r = cal.iloc[i]
    side = "하위" if i == 0 else "상위"
    ax.text(r.mean_pred, r.observed + dy, f"{side} 10%, PHQ-9 평균 {r.mean_phq:.1f}", ha="center", color=BLUE)
ax.set_xlim(0, 1.08)
ax.set_ylim(-0.14, 1.13)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
head(ax, "", "실제 우울 비율")
ax.set_xlabel(f"예측 확률 평균 (확률 순서로 10묶음, 묶음마다 {cal.n.iloc[0]}명)")
save(fig, "fig9_calibration")
