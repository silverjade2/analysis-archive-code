"""그림 5장 (1~2: 04, 3: 05, 4~5: 06 결과 CSV)

fig2 건수는 비율에 원문 있는 발화 수(priority_all의 n 합)를 곱해 되돌림. fig4 구간은 Wilson 95%.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import RES, UNMATCHED
from sitestyle import BLUE, DARK, GRAY, LIGHT, MUTED, RED, W, head, save, setup

setup()

LINE = "#d4d4d8"
pa = pd.read_csv(RES / "priority_all.csv")
N_ALL = pa["n"].sum()


def pct(v):
    return f"{v:.2f}%" if v < 1 else f"{v:.1f}%"


def bare(ax, *sides):
    for s in sides:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


# fig1. 정보 부재 문구가 fallback에서 차지하는 몫
phr = pd.read_csv(RES / "fallback_phrases.csv")
info = phr["category"] == "정보 부재"
mid = phr["rank"].between(3, 15) & ~info
rest = phr["rank"] > 15
rest_fail = (rest & (phr["category"] == "인식/이해 실패")).sum()
assert info.sum() == 1 and not (info & rest).any()  # 15위 밖 막대 라벨은 정보 부재가 없다는 전제
rows = [
    ("1위 문구", "“죄송하지만 이해하기 어려워요…”", phr["rank"] == 1, BLUE),
    ("2위 문구", "“잘 못 알아들었어요…”", phr["rank"] == 2, BLUE),
    (f"3~15위 인식 실패 {mid.sum()}개", "“무슨 말씀인지 잘 모르겠어요.” 등", mid, BLUE),
    (f"15위 밖 {rest.sum()}개", f"인식 실패 {rest_fail}, 소음 · 오호출 {rest.sum() - rest_fail}", rest, GRAY),
    ("정보 부재 1개", "“요청하신 지역을 찾을 수 없어요.”", info, RED),
]
fig, ax = plt.subplots(figsize=(W, 3.5))
for y, (name, sub, m, color) in enumerate(rows):
    v = phr.loc[m, "share"].sum() * 100
    ax.barh(y, v, color=color, height=0.56)
    ax.text(v + 0.7, y, f"{v:.1f}%", va="center", fontsize=11, weight="semibold", color=RED if color == RED else DARK)
    ax.text(-1, y - 0.17, name, ha="right", va="center", fontsize=10.5, color=RED if color == RED else DARK)
    ax.text(-1, y + 0.2, sub, ha="right", va="center", fontsize=9.5, color=MUTED)
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xlim(0, 46)
ax.set_xticks([])
ax.set_yticks([])
bare(ax, "bottom")
save(fig, "fig1_fallback_phrases")

# fig2. 최신성 발화의 정상이 더 높고, 낡은 답은 그 정상에 들어 있음
sf = pd.read_csv(RES / "state_by_fresh.csv").set_index("fresh")
fig, ax = plt.subplots(figsize=(W, 3.0))
for y, (key, name) in enumerate([(True, "최신성 요구 있음"), (False, "최신성 요구 없음")]):
    r = sf.loc[key]
    nor, fb, no = r["normal"] * 100, r["fallback"] * 100, r["none"] * 100
    ax.barh(y, nor, color=BLUE, height=0.5)
    ax.barh(y, fb, left=nor, color=GRAY, height=0.5, edgecolor="white")
    ax.barh(y, no, left=nor + fb, color=LIGHT, height=0.5, edgecolor="white")
    ax.text(nor / 2, y, f"정상 {pct(nor)}", ha="center", va="center", color="white", fontsize=12, weight="semibold")
    ax.text(nor + fb / 2, y, f"fallback\n{pct(fb)}", ha="center", va="center", color=DARK, fontsize=10)
    ax.text(101, y, f"무응답\n{pct(no)}", va="center", color=DARK, fontsize=10)
    ax.text(-1.5, y - 0.08, name, ha="right", va="center", fontsize=10.5, color=DARK)
    ax.text(-1.5, y + 0.1, f"{r['n_share'] * N_ALL:,.0f}건", ha="right", va="center", fontsize=10, color=MUTED)
hi, lo = sf.loc[True, "normal"] * 100, sf.loc[False, "normal"] * 100
ax.plot([0, 0, hi, hi], [-0.31, -0.39, -0.39, -0.31], color=RED, lw=1.3)
ax.text(hi / 2, -0.47, "낡은 답이 있어도 여기에 정상으로 기록된다", ha="center", va="bottom", color=RED, fontsize=10.5)
ax.plot([lo, hi], [0.5, 0.5], color=RED, lw=1.3)
for x in (lo, hi):
    ax.plot([x, x], [0.44, 0.56], color=RED, lw=1.3)
ax.text(lo - 1.2, 0.5, f"정상 응답 차이 {hi - lo:.1f}%p", ha="right", va="center", color=RED, fontsize=10.5)
ax.set_ylim(1.35, -0.75)
ax.set_xlim(0, 111)
ax.set_xticks([])
ax.set_yticks([])
bare(ax, "bottom", "left")
save(fig, "fig2_state_by_fresh")

# fig3. 재시도율은 fallback 직후가 가장 낮음
rt = pd.read_csv(RES / "retry_by_prev_state.csv").set_index("prev_state").loc[["none", "normal", "fallback"]]
base = rt["n_retry"].sum() / rt["n_turns"].sum() * 100
fig, ax = plt.subplots(figsize=(W, 2.9))
ax.axvline(base, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
ax.text(base + 0.08, -0.62, f"전체 {base:.2f}%", color=MUTED, fontsize=10, va="center")
for y, (s, name) in enumerate([("none", "무응답 직후"), ("normal", "정상 직후"), ("fallback", "fallback 직후")]):
    r, hot = rt.loc[s], s == "fallback"
    v = r["retry_rate"] * 100
    ax.barh(y, v, color=RED if hot else GRAY, height=0.52)
    x = max(v, base) + 0.12  # 전체 선에 글자가 걸리지 않게
    ax.text(x, y, f"{v:.2f}%", va="center", fontsize=12, weight="semibold", color=RED if hot else DARK)
    ax.text(x + 0.85, y, f"{r['n_turns']:,.0f}건 중 {r['n_retry']:.0f}건", va="center", fontsize=10, color=MUTED)
    ax.text(-0.1, y, name, ha="right", va="center", fontsize=10.5, color=RED if hot else DARK)
ax.text(base + 0.12, 2.42, "설계할 때는 정상 직후보다 높을 것으로 봤다", va="center", fontsize=10, color=RED)
ax.set_ylim(2.65, -0.8)
ax.set_xlim(0, 9.75)
ax.set_xticks([])
ax.set_yticks([])
bare(ax, "bottom")
save(fig, "fig3_retry_by_prev_state")

# fig4. 실패율은 답의 유효 기간을 따라 움직이지 않음
pr = pa[pa["topic"] != UNMATCHED].sort_values("validity_h").reset_index(drop=True)
p, n, z = pr["fail_rate"], pr["n"], 1.96
center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
overall = (pa["fail_rate"] * pa["n"]).sum() / N_ALL * 100
validity = {3: "3시간", 24: "1일", 72: "3일", 336: "2주", 720: "1개월"}
fig, ax = plt.subplots(figsize=(W, 3.7))
ax.axhline(overall, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
ax.text(4.62, overall + 1, f"유저 발화 전체\n{overall:.1f}%", color=MUTED, fontsize=10, va="bottom", ha="center")
ax.vlines(pr.index, (center - half) * 100, (center + half) * 100, color=GRAY, lw=3)
ax.scatter(pr.index, p * 100, s=62, color=BLUE, zorder=3)
for i, v in enumerate(p * 100):
    ax.text(i + 0.1, v, f"{v:.1f}%", va="center", fontsize=11, weight="semibold", color=DARK)
ax.set_xticks(
    pr.index,
    [f"{validity[int(r.validity_h)]}\n{r.topic}\n{r.n}건" for r in pr.itertuples()],
    color=DARK,
    linespacing=1.45,
)
ax.set_xlim(-0.45, 5.05)
ax.set_ylim(0, 50)
ax.set_yticks([0, 20, 40], ["0%", "20%", "40%"])
ax.tick_params(length=0)
head(ax, unit="실패율 (fallback + 무응답)")
ax.set_xlabel("답의 유효 기간 (왼쪽이 짧음)")
save(fig, "fig4_validity_vs_fail")

# fig5. 미매칭 점수 57배를 세 축의 비로 나눔
um = pa.set_index("topic").loc[UNMATCHED]
top = pa[pa["topic"] != UNMATCHED].sort_values("score").iloc[-1]
fig, ax = plt.subplots(figsize=(W, 3.9))
mask = {"facecolor": "white", "edgecolor": "none", "pad": 1}  # 세로 눈금선이 글자를 지나지 않게
for y, (col, name) in enumerate(
    [("demand_share", "수요 비중"), ("fresh_rate", "최신성 요구율"), ("fail_rate", "실패율")]
):
    v = pa.set_index("topic")[col] * 100
    ax.plot([v.min(), v.max()], [y, y], color=LINE, lw=5, solid_capstyle="round", zorder=1)
    others = v.drop([UNMATCHED, top["topic"]])
    ax.scatter(others, [y] * len(others), s=34, color=GRAY, edgecolor="white", lw=0.6, zorder=2)
    ax.scatter(v[top["topic"]], y, s=70, color=BLUE, zorder=3)
    ax.scatter(v[UNMATCHED], y, s=110, color=RED, zorder=3)
    ax.text(v[UNMATCHED], y - 0.25, f"미매칭 {pct(v[UNMATCHED])}", ha="center", va="center", color=RED, bbox=mask)
    ax.text(
        v[top["topic"]],
        y + 0.25,
        f"{top['topic']} {pct(v[top['topic']])}",
        ha="center",
        va="center",
        color=BLUE,
        bbox=mask,
    )
    ax.text(0.085, y, name, ha="right", va="center", fontsize=11, color=DARK)
    ratio = um[col] / top[col]
    txt = f"{ratio:.0f}배" if ratio > 10 else f"{ratio:.2f}배"
    ax.text(420, y, txt, ha="center", va="center", fontsize=13, weight="semibold", color=RED if ratio > 10 else DARK)
ax.text(420, -0.62, f"미매칭 ÷\n{top['topic']}", ha="center", va="center", fontsize=10, color=MUTED)
ax.plot([230, 770], [2.5, 2.5], color=MUTED, lw=1, clip_on=False)
ax.text(
    420,
    2.78,
    f"곱 {um['score'] / top['score']:.0f}배",
    ha="center",
    va="center",
    fontsize=13,
    weight="semibold",
    color=RED,
)
ax.set_xscale("log")
ax.set_xlim(0.1, 800)
ax.set_ylim(3.0, -0.9)
ax.set_xticks([0.1, 1, 10, 100], ["0.1%", "1%", "10%", "100%"])
ax.minorticks_off()
ax.set_yticks([])
ax.vlines([0.1, 1, 10, 100], 3.0, -0.4, color=LIGHT, lw=0.8, zorder=0)
bare(ax, "left", "bottom")
ax.set_xlabel("각 축의 값 (로그 축, 회색 점은 나머지 네 주제)", loc="left")
save(fig, "fig5_score_factors")
