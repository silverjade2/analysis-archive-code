"""사이트용 그림 1, 2, 3, 5, 6. 값은 data/, results/에서 읽음

fig3의 시즌 배수는 logins.npz에서 집계. 시즌 안 가장 높은 주 / 시즌 직전 4주 평균
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import DATA, RES, SEASONS, SERVICE_START, SNAPSHOT
from sitestyle import BLUE, DARK, GRAY, LIGHT, MUTED, RED, W, head, save, setup

# 색은 글 전체에서 같음. v1 RED, v2 BLUE, 동의한 유저 DARK, 비동의 GRAY
# 글의 위젯과 같은 라벨
NAMES = {
    "login_counts": "로그인 횟수 (6개월)",
    "days_since_last_login": "마지막 로그인 경과일",
    "user_cnt": "알림 응답 횟수",
    "total_apply_cnt": "전체 지원 횟수",
    "acca_t_score": "검사 점수",
    "pref_welfare_cnt": "복지 선호 개수",
    "pref_salary_default_yn": "연봉 기본값 여부",
    "marketing_consent_yn": "마케팅 수신 동의",
}


def bare(ax, *sides):
    for s in sides:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


setup()

funnel = pd.read_csv(RES / "journey_funnel.csv")
n = funnel["users"].to_numpy()
total = n[:4].sum()
# 다섯 상태가 서로 겹치지 않게 "검사 + 프로필"에서 동의한 유저를 뺌
rows = [
    ("가입만", n[0], GRAY),
    ("검사만", n[1], RED),
    ("프로필만", n[2], GRAY),
    ("검사 + 프로필, 동의 전", n[3] - n[4], GRAY),
    ("추천 동의까지 (핵심 유저)", n[4], DARK),
]
fig, ax = plt.subplots(figsize=(W, 2.9))
for i, (_, v, c) in enumerate(rows):
    ax.barh(i, v, color=c, height=0.62)
    strong = c != GRAY
    at = dict(xycoords="data", textcoords="offset points", va="center")
    ax.annotate(f"{v / total:.1%}", (v, i), xytext=(6, 0), color=c if strong else DARK, fontweight="semibold", **at)
    ax.annotate(f"{v:,}명", (v, i), xytext=(46, 0), fontsize=10, color=MUTED, **at)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=DARK, fontsize=10.5)
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xlim(0, total * 1.03)
ax.set_xticks([])
bare(ax, "bottom")
save(fig, "fig1_journey_funnel")

by_consent = pd.read_csv(RES / "journey_preference_by_consent.csv").set_index("matching_use_yn")
whole = pd.read_csv(RES / "journey_preference_fields.csv").set_index("metric")["share"]
rows = [
    ("연봉을 기본값으로 둠", "salary_default", "salary left at default"),
    ("복지 선호 5개 미만", "welfare_lt5", "welfare: fewer than 5 items"),
    ("선호 정보 완성", "pref_complete", "preference complete (salary set & welfare >= 5)"),
]
fig, ax = plt.subplots(figsize=(W, 2.7))
for i, (_, col, _) in enumerate(rows):
    a, b = by_consent.loc[0, col], by_consent.loc[1, col]
    ax.plot([a, b], [i, i], color=LIGHT, lw=5, zorder=1, solid_capstyle="round")
    for v, other, c, who in ((a, b, GRAY, "비동의"), (b, a, DARK, "동의")):
        ax.scatter(v, i, s=95, color=c, zorder=3)
        side = 1 if v > other else -1
        ax.text(
            v + side * 0.022,
            i,
            f"{who} {v:.0%}",
            ha="left" if side > 0 else "right",
            va="center",
            color=DARK if who == "동의" else MUTED,
            fontweight="semibold",
        )
ax.set_yticks(range(len(rows)), [f"{lab}\n전체 {whole[key]:.0%}" for lab, _, key in rows], linespacing=1.35)
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xlim(-0.13, 1.04)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
bare(ax, "left")
ax.spines["bottom"].set_bounds(0, 1)
save(fig, "fig2_preference_fields")

logins = np.load(DATA / "logins.npz")["logins"]
days = pd.date_range(SERVICE_START, SNAPSHOT, freq="D")
weekly = pd.Series(logins.sum(0), index=days).resample("W").sum()[:-1]
fig, ax = plt.subplots(figsize=(W, 3.2))
for a, b in SEASONS:
    # 주 단위 합계는 일요일에 찍히므로 마지막 주를 덮게 며칠 늘림
    ax.axvspan(a, b + pd.Timedelta(days=5), color=RED, alpha=0.1, lw=0)
    season = weekly[(weekly.index >= a) & (weekly.index <= b + pd.Timedelta(days=6))]
    ratio = season.max() / weekly[weekly.index < a][-4:].mean()
    ax.text(
        a + (b - a) / 2,
        season.max() + 2500,
        f"{ratio:.1f}배",
        color=RED,
        ha="center",
        va="bottom",
        fontweight="semibold",
    )
ax.plot(weekly.index, weekly.values, color=BLUE, lw=2)
ax.set_xlim(weekly.index[0], weekly.index[-1])
ax.set_ylim(0, 110_000)
ax.set_yticks(range(0, 90_001, 30_000), ["0", "3만", "6만", "9만"])
ax.text(SEASONS[1][1] + pd.Timedelta(days=12), 103_000, "공채 시즌", color=RED, va="center")
ticks = pd.to_datetime(["2021-07-01", "2022-01-01", "2022-07-01", "2023-01-01"])
ax.set_xticks(ticks, [f"{t.year}년 {t.month}월" for t in ticks])
ax.grid(axis="y")
bare(ax, "left")
head(ax, unit="주간 로그인 수 (회)")
save(fig, "fig3_weekly_logins")

imp1 = pd.read_csv(RES / "importance_v1_asis.csv", index_col=0)["importance"]
imp2 = pd.read_csv(RES / "importance_v2_pref.csv", index_col=0)["importance"]
TOP = 4  # 각 버전 상위 4개. 두 묶음이 겹치지 않음
groups = [(list(imp1.index[:TOP]), RED), (list(imp2.index[:TOP]), BLUE)]
feats = [(f, c) for fs, c in groups for f in fs]
ypos = [i + (0.7 if i >= TOP else 0) for i in range(len(feats))]
fig, axes = plt.subplots(1, 2, figsize=(W, 4.1), sharey=True)
for ax, imp, title in ((axes[0], imp1, "v1 snapshot"), (axes[1], imp2, "v2 cutoff")):
    rank = {f: i + 1 for i, f in enumerate(imp.index)}
    for y, (f, c) in zip(ypos, feats, strict=True):
        if f not in rank:
            ax.text(0.008, y, "feature에 없음", va="center", fontsize=10, color=MUTED)
            continue
        top = rank[f] <= TOP
        ax.barh(y, imp[f], color=c, height=0.66)
        ax.text(
            imp[f] + 0.012,
            y,
            f"{imp[f]:.2f}  {rank[f]}위",
            va="center",
            color=c if top else MUTED,
            fontweight="semibold" if top else "normal",
        )
    ax.set_xlim(0, 0.66)
    ax.set_xticks([])
    bare(ax, "bottom")
    head(ax, title)
axes[1].text(0.3, 1.5, "동의 뒤에도 쌓이는\n행동 기록", color=RED, va="center", linespacing=1.4)
axes[0].text(0.3, 6.2, "가상데이터에 넣은\n전환 신호", color=BLUE, va="center", linespacing=1.4)
axes[0].set_yticks(ypos, [NAMES[f] for f, _ in feats], color=DARK, fontsize=10.5)
axes[0].set_ylim(ypos[-1] + 0.5, -0.5)
save(fig, "fig5_importance_v1_vs_v2")

out = pd.read_csv(RES / "nudge_list_comparison.csv").set_axis(["v1", "v2", "all"])
rows = [
    ("최근 30일 안에 로그인", "logged in <= 30d (snapshot)"),
    ("선호 정보 완성", "preference complete"),
    ("연봉을 기본값으로 둠", "salary left at default"),
]
LISTS = [("v1", "v1 리스트", RED), ("v2", "v2 리스트", BLUE), ("all", "비동의 전체", GRAY)]
fig, ax = plt.subplots(figsize=(W, 3.7))
for i, (_, col) in enumerate(rows):
    for j, (key, lab, c) in enumerate(LISTS):
        y, v = i * 4 + j, out.loc[key, col]
        ax.barh(y, v, color=c, height=0.82)
        text = f"{v:.0%}  {lab}" if i == 0 else f"{v:.0%}"
        ax.text(v + 0.012, y, text, va="center", color=MUTED if key == "all" else c, fontweight="semibold")
ax.set_yticks([i * 4 + 1 for i in range(len(rows))], [r[0] for r in rows], color=DARK, fontsize=10.5)
ax.set_ylim(len(rows) * 4 - 1.4, -0.6)
ax.set_xlim(0, 1.2)
ax.set_xticks([])
bare(ax, "bottom")
save(fig, "fig6_nudge_lists")
print("font:", plt.rcParams["font.family"])
