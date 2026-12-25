"""그림 5장. 값은 outputs/results 의 CSV에서 읽기만 함

fig3_grade 는 08이 만든 seed_check.csv 를 읽음 (저장소에 같이 있음)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import RES, SEED

RULE, MODEL, ENV_ONLY = "과거 사고율 (단순 규칙)", "과거 사고율 + 설치 환경 모델", "설치 환경 정보만 모델"
SCORE_COLOR = {RULE: ss.RED, MODEL: ss.BLUE, ENV_ONLY: ss.GRAY}
LEVEL_COLOR = {"상": ss.RED, "중": ss.BLUE, "하": ss.GRAY}
TYPE_NAME = {"A": "넘어짐 (A)", "B": "주행 실패 뒤 개입 (B)"}


def pct(v, _=None):
    return f"{v:.0%}"


def row_labels(ax, rows):
    """가로 그림의 행 이름. 값이 없는 행은 묶음 이름이라 굵게"""
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    for lab, r in zip(ax.get_yticklabels(), rows):
        if r[1] is None:
            lab.set_fontweight("semibold")
            lab.set_color(ss.DARK)


def fig1():
    cells = pd.read_csv(RES / "first_event_cells.csv").set_index(["early", "type"])
    data = pd.read_csv(RES / "first_event_data.csv").iloc[0]
    m = pd.read_csv(RES / "first_event_model.csv")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(ss.W, 5.3), gridspec_kw={"height_ratios": [7.2, 6]})

    rows = []
    for early, name in [(1, "설치 30일 안에 첫 사건"), (0, "설치 30일 뒤에 첫 사건")]:
        rows.append((name, None))
        rows += [(TYPE_NAME[t], cells.loc[(early, t)]) for t in "AB"]
    row_labels(ax, rows + [("같은 날 사건 없던 기기", 0)])
    y0 = len(rows) + 0.35  # 비교 기기는 묶음 밖이라 조금 띄움
    ax.set_yticks([*range(len(rows)), y0], ax.get_yticklabels())
    ax.set_ylim(y0 + 0.6, -0.6)
    for i, (_, r) in enumerate(rows):
        if r is not None:
            ax.barh(i, r["recur_rate"], color=ss.RED, height=0.62)
            ax.text(r["recur_rate"] + 0.01, i, f"{r['recur_rate']:.0%}  ({r['first_events']:.0f}대)", va="center")
    base = data["matched_new_event_rate"]
    ax.barh(y0, base, color=ss.GRAY, height=0.62)
    ax.text(base + 0.01, y0, f"{base:.0%}", va="center")
    ax.set_xlim(0, 0.75)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ss.head(ax, "90일 안에 또 사건이 난 비율")

    rule, rows = m.iloc[0], []
    for _, r in m.iloc[1:].iterrows():
        rows.append((r["model"], None))
        rows.append(("PR-AUC", (r["pr_auc"] - rule["pr_auc"], r["diff_lo"], r["diff_hi"])))
        rows.append(("상위 10% 정밀도", (r["p_top10"] - rule["p_top10"], r["diff10_lo"], r["diff10_hi"])))
    row_labels(ax2, rows)
    for i, (_, v) in enumerate(rows):
        if v is None:
            continue
        d, lo, hi = v
        color = ss.BLUE if lo > 0 else ss.GRAY
        ax2.plot([lo, hi], [i, i], color=color, lw=3, solid_capstyle="round")
        ax2.plot(d, i, "o", color=color, ms=8, mec="white", mew=1.2)
        ax2.text(hi + 0.008, i, "0 위" if lo > 0 else "0 포함", va="center", color=ss.DARK if lo > 0 else ss.MUTED)
    ax2.axvline(0, color=ss.DARK, lw=1)
    ax2.set_xlim(-0.06, 0.34)
    ax2.xaxis.set_major_formatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.1f}".replace("-", "−"))
    ax2.set_xticks([0, 0.1, 0.2, 0.3])
    ss.head(ax2, "모델과 단순 규칙의 차이", "점은 차이, 선은 95% 구간. 한 모델의 두 지표가 모두 0 위여야 통과")
    ss.save(fig, "fig1_first_event")


def fig2():
    t = pd.read_csv(RES / "concentration.csv").set_index("group")
    s = pd.read_csv(RES / "events_summary.csv").iloc[0]
    groups = ["반복 기기", "그 밖 사건 기기", "사건 없는 기기"]
    rows = [
        (f"사건 기기 {s['event_devices']:,.0f}대", "device_share"),
        (f"사건 {s['events']:,.0f}건", "event_share"),
        (f"상담 {s['consults']:,.0f}건", "consult_share"),
    ]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(ss.W, 4.2), gridspec_kw={"height_ratios": [3.6, 2]})
    for i, (_, col) in enumerate(rows):
        left = 0
        for g, c, tc in zip(groups, [ss.RED, ss.GRAY, ss.LIGHT], ["white", ss.DARK, ss.DARK]):
            v = np.nan_to_num(t.loc[g, col])
            ax.barh(i, v, left=left, color=c, height=0.62)
            if v > 0.1:
                name = f"{g} {v:.0%}" if i == 0 and g != "반복 기기" else f"{v:.0%}"
                ax.text(left + v / 2, i, name, ha="center", va="center", color=tc, fontweight="semibold")
            left += v
    ax.text(0, -0.42, f"{groups[0]} {t.loc[groups[0], 'devices']}대", color=ss.RED, fontweight="semibold", va="bottom")
    ax.text(1, 2.42, f"사건 없는 기기 {t.loc[groups[2], 'consult_share']:.0%}", color=ss.MUTED, ha="right", va="top")
    row_labels(ax, rows)
    ax.set_ylim(2.85, -0.8)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ss.head(ax, "반복 기기가 차지하는 몫")

    row_labels(ax2, [(g, 0) for g in groups[:2]])
    for i, g in enumerate(groups[:2]):
        v = t.loc[g, "consults_per_event"]
        ax2.barh(i, v, color=[ss.RED, ss.GRAY][i], height=0.62)
        ax2.text(v + 0.005, i, f"{v:.2f}건", va="center")
    ax2.set_xlim(0, 0.45)
    ax2.set_xticks([])
    ax2.spines["bottom"].set_visible(False)
    ss.head(ax2, "사건 1건당 상담")
    ss.save(fig, "fig2_concentration")


def fig3_grade():
    s = pd.read_csv(RES / "seed_check.csv")
    y = np.arange(len(s))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(ss.W, 3.7), sharey=True, gridspec_kw={"width_ratios": [1.45, 1]})
    for i, r in s.iterrows():
        bold = "semibold" if r["seed"] == SEED else "normal"
        ax.plot([r["model_x"], r["rule_x"]], [i, i], color=ss.LIGHT, lw=5, zorder=1)
        ax.plot(r["model_x"], i, "o", color=ss.BLUE, ms=9)
        ax.plot(r["rule_x"], i, "o", color=ss.RED, ms=9)
        ax.text(r["model_x"] - 0.09, i, f"{r['model_x']:.2f}", ha="right", va="center", color=ss.BLUE, fontweight=bold)
        ax.text(r["rule_x"] + 0.09, i, f"{r['rule_x']:.2f}", va="center", color=ss.RED, fontweight=bold)
        below = r["model_diff_hi"] < 0
        ax2.plot(
            [r["model_diff_lo"], r["model_diff_hi"]],
            [i, i],
            color=ss.BLUE if below else ss.GRAY,
            lw=4,
            solid_capstyle="round",
        )
        ax2.text(1.9, i, "0 아래" if below else "0 포함", va="center", color=ss.DARK if below else ss.MUTED)
    ax.text(s["model_x"][0], -0.42, "설치 환경을 더한 모델", ha="center", va="bottom", color=ss.BLUE)
    ax.text(s["rule_x"][0], -0.42, "과거 사고율", ha="center", va="bottom", color=ss.RED)
    ax.axvline(1, color=ss.DARK, lw=1, ls="--")
    ax.set_yticks(y, ["이 글의 데이터" if k == SEED else f"seed {k}" for k in s["seed"]])
    ax.get_yticklabels()[0].set_fontweight("semibold")
    ax.get_yticklabels()[0].set_color(ss.DARK)
    ax.set_ylim(len(s) - 0.5, -1)
    ax.set_xlim(0.85, 3.75)
    ax.set_xticks([1, 2, 3], ["1배 (평균)", "2배", "3배"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ss.head(ax, "상위 10%의 사고율", "전체 평균 대비 배수")
    ax2.axvline(0, color=ss.DARK, lw=1)
    ax2.set_xlim(-14.5, 7)
    ax2.set_xticks([-10, -5, 0], ["−10", "−5", "0"])
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ss.head(ax2, "두 사고율 차이의 95% 구간", "모델 빼기 과거 사고율, 1,000일당")
    ss.save(fig, "fig3_grade")


def fig3_capture():
    cap = pd.read_csv(RES / "grade_capture.csv")
    x = cap["device_share"]
    i10 = int(round(len(cap) * 0.1)) - 1  # 상위 10% (199대) 와 같은 자리
    fig, ax = plt.subplots(figsize=(ss.W, 4.1))
    ax.plot([0, 1], [0, 1], color=ss.MUTED, lw=1, ls="--")
    ax.axvline(x[i10], color=ss.GRAY, lw=0.8, ls=":")
    for k in [ENV_ONLY, MODEL, RULE]:
        ax.plot(x, cap[k], color=SCORE_COLOR[k], lw=2)
        ax.plot(x[i10], cap[k][i10], "o", color=SCORE_COLOR[k], ms=8, mec="white", mew=1.2)
    text = dict(va="center", fontweight="semibold")
    ax.text(x[i10] + 0.006, cap[RULE][i10] + 0.05, f"{cap[RULE][i10]:.0%}", color=ss.RED, **text)
    ax.text(x[i10] + 0.01, cap[MODEL][i10] - 0.025, f"{cap[MODEL][i10]:.0%}", color=ss.BLUE, **text)
    ax.text(x[i10] + 0.01, cap[ENV_ONLY][i10] - 0.035, f"{cap[ENV_ONLY][i10]:.0%}", color=ss.MUTED, **text)
    ax.text(0.2, 0.55, "과거 사고율", color=ss.RED, ha="right", **text)
    ax.text(0.36, 0.565, "과거 사고율 + 설치 환경 모델", color=ss.BLUE, **text)
    ax.text(0.375, 0.512, "설치 환경 정보만 모델", color=ss.MUTED, **text)
    ax.text(0.43, 0.385, "무작위로 볼 때", color=ss.MUTED, va="center")
    # 두 곡선에서 가장 크게 뛰는 자리는 7, 8월에 27건을 낸 같은 기기
    arrow = dict(arrowstyle="-", color=ss.DARK, lw=0.8, shrinkA=2, shrinkB=3)
    for k, label, pos in [(RULE, "한 대가 낸 27건", (0.012, 0.47)), (MODEL, "같은 기기", (0.245, 0.385))]:
        j = cap[k].diff().idxmax()
        ax.annotate(label, (x[j], (cap[k][j - 1] + cap[k][j]) / 2), pos, va="center", color=ss.DARK, arrowprops=arrow)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 0.8)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5], ["0%", "10%\n(199대)", "20%", "30%", "40%", "50%"])
    ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("점수 순으로 위에서부터 본 기기")
    ss.head(ax, unit="7, 8월 사건 중 잡힌 몫")
    ss.save(fig, "fig3_capture")


def fig4():
    s = pd.read_csv(RES / "stability.csv")
    n = pd.read_csv(RES / "grade_levels.csv").set_index("level")["devices"]
    x = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(ss.W, 3.9))
    ax.plot(x, s["전체"], color=ss.MUTED, lw=1.2, ls="--")
    ax.text(x[-1] + 0.15, s["전체"].iloc[-1], "전체", va="center", color=ss.MUTED)
    for k, c in LEVEL_COLOR.items():
        ax.plot(x, s[k], marker="o", ms=7, color=c, lw=2)
        ax.text(
            x[-1] + 0.15,
            s[k].iloc[-1],
            f"{k} ({n[k]:,}대)",
            va="center",
            color=ss.MUTED if k == "하" else c,
            fontweight="semibold",
        )
    for i, r in s.iterrows():
        dx = {0: -0.12, 3: 0.14}.get(i, 0)  # 가파른 선을 비켜 놓음
        ax.text(i + dx, r["상"] + 1.1, f"{r['x_top']:.1f}배", ha="center", va="bottom", color=ss.RED)
    days = [pd.Timestamp(f"2025-{d}") for d in s["start"]]
    lab = [f"{d.month}월 {d.day}일~" if i in (0, 4) else f"{d.day}일~" for i, d in enumerate(days)]
    ax.set_xticks(x, [f"{a}\n{e}건" for a, e in zip(lab, s["events"])])
    ax.set_xlim(-0.4, len(s) - 0.05)
    ax.set_ylim(0, 31)
    ss.head(ax, unit="가동 1,000일당 사건 (배수는 상 등급의 전체 대비)")
    ss.save(fig, "fig4_stability")


def main():
    ss.setup()
    fig1()
    fig2()
    fig3_grade()
    fig3_capture()
    fig4()


if __name__ == "__main__":
    main()
