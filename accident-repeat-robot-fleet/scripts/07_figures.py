"""그림 4장. 값은 outputs/results 의 CSV에서 읽기만 함"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import RES

LEVEL_COLOR = {"상": ss.ORANGE, "중": ss.BLUE, "하": ss.GRAY}


def fig2():
    t = pd.read_csv(RES / "concentration.csv").set_index("group")
    rows = [
        ("사건 기기 수", t.loc["반복 기기", "device_share"], 1 - t.loc["반복 기기", "device_share"], 0),
        ("사건", t.loc["반복 기기", "event_share"], t.loc["그 밖 사건 기기", "event_share"], 0),
        (
            "상담",
            t.loc["반복 기기", "consult_share"],
            t.loc["그 밖 사건 기기", "consult_share"],
            t.loc["사건 없는 기기", "consult_share"],
        ),
    ]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [2.2, 1]})
    y = np.arange(len(rows))
    for i, (name, a, b, c) in enumerate(rows):
        ax.barh(i, a, color=ss.ORANGE, height=0.55, label="반복 기기" if i == 0 else None)
        ax.barh(i, b, left=a, color=ss.GRAY, height=0.55, label="그 밖 사건 기기" if i == 0 else None)
        if c:
            ax.barh(i, c, left=a + b, color=ss.LIGHT, height=0.55, label="사건 없는 기기")
        ax.text(a / 2, i, f"{a:.0%}", va="center", ha="center", color="white", fontsize=10, fontweight="semibold")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    ax.set_title("사건 기기 5대 중 1대에 사건의 절반 넘게")

    g = ["반복 기기", "그 밖 사건 기기"]
    v = t.loc[g, "consults_per_event"]
    ax2.bar([0, 1], v, color=[ss.ORANGE, ss.GRAY], width=0.55)
    for i, x in enumerate(v):
        ax2.text(i, x + 0.01, f"{x:.2f}", ha="center", fontsize=10)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(g)
    ax2.set_ylim(0, 0.45)
    ax2.set_ylabel("사건 1건당 상담")
    ax2.set_title("사건 1건당 상담은 반복 기기가 더 많지 않다")
    ss.save(fig, "fig2_concentration")


def fig1():
    cells = pd.read_csv(RES / "first_event_cells.csv")
    data = pd.read_csv(RES / "first_event_data.csv").iloc[0]
    m = pd.read_csv(RES / "first_event_model.csv").iloc[1:]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.75})
    lab = [f"{t}, 설치 30일 {'안' if e else '뒤'}" for t, e in zip(cells["type"], cells["early"])]
    ax.barh(np.arange(len(cells)), cells["recur_rate"], color=ss.ORANGE, height=0.55)
    ax.axvline(data["matched_new_event_rate"], color=ss.DARK, ls="--", lw=1)
    ax.text(
        data["matched_new_event_rate"] + 0.01,
        0.5,
        f"같은 날 사건 없던 기기 {data['matched_new_event_rate']:.2f}",
        va="center",
        fontsize=8.5,
        color=ss.DARK,
    )
    for i, r in cells.iterrows():
        ax.text(r["recur_rate"] + 0.01, i, f"{r['recur_rate']:.2f} ({r['first_events']}건)", va="center", fontsize=9)
    ax.set_yticks(np.arange(len(cells)))
    ax.set_yticklabels(lab)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("첫 사건 뒤 90일 안 재발 비율")
    ax.set_title("첫 사건 기기는 칸마다 모두 높다")

    rows = []
    for _, r in m.iterrows():
        rows.append((f"{r['model']}: PR-AUC", r["diff_lo"], r["diff_hi"], r["passes"]))
        rows.append((f"{r['model']}: 상위 10% 정밀도", r["diff10_lo"], r["diff10_hi"], r["passes"]))
    y = np.arange(len(rows))
    for i, (_, lo, hi, _) in enumerate(rows):
        color = ss.BLUE if lo > 0 else ss.GRAY
        ax2.plot([lo, hi], [i, i], color=color, lw=3, solid_capstyle="round")
    ax2.axvline(0, color=ss.DARK, lw=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.invert_yaxis()
    ax2.set_xlabel("단순 규칙 대비 차이, 95% 구간 (기기 단위 부트스트랩)")
    ax2.set_title("둘 다 0 위여야 통과: 통과한 모델 없음")
    ss.save(fig, "fig1_first_event")


def fig3():
    c = pd.read_csv(RES / "grade_compare.csv")
    lv = pd.read_csv(RES / "grade_levels.csv").set_index("level")
    cap = pd.read_csv(RES / "grade_capture.csv")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    x = cap["device_share"]
    i10 = int(round(len(cap) * 0.1)) - 1  # 상위 10% (199대) 와 같은 자리
    ax.text(0.13, 0.95, "위 10%에서 잡은 몫", fontsize=9, color=ss.DARK, va="center")
    for j, (k, col) in enumerate(zip(c["score"], [ss.ORANGE, ss.BLUE, ss.GRAY])):
        ax.plot(x, cap[k], color=col, lw=1.8, label=k)
        ax.plot(x[i10], cap[k][i10], "o", color=col, ms=5)
        ax.text(0.13, 0.88 - 0.065 * j, f"{cap[k][i10]:.0%}  {k}", fontsize=9, color=col, va="center")
    ax.plot([0, 1], [0, 1], color=ss.DARK, lw=1, ls="--", label="무작위로 볼 때")
    ax.axvline(0.1, color=ss.GRAY, lw=0.8, ls=":")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("점수 순으로 위에서부터 본 기기 (등급 대상 중)")
    ax.set_ylabel("7, 8월 사건 중 잡힌 몫")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("위에서부터 볼 때 사건을 얼마나 잡나")

    order = ["상", "중", "하"]
    ax2.bar(range(3), lv.loc[order, "rate"], color=[LEVEL_COLOR[k] for k in order], width=0.55)
    for i, k in enumerate(order):
        r = lv.loc[k]
        ax2.text(i, max(r["rate"], 6.5) + 0.6, f"{r['x_mean']:.2f}배\n{int(r['devices'])}대", ha="center", fontsize=9)
    ax2.axhline(c["mean_rate"].iloc[0], color=ss.DARK, lw=1, ls="--")
    ax2.text(2.45, c["mean_rate"].iloc[0] + 0.4, "전체 평균", ha="right", fontsize=8.5, color=ss.DARK)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(["상 (과거 사고율 상위 10%)", "중 (그 밖 사건 있음)", "하 (사건 없음)"], fontsize=8.5)
    ax2.set_ylim(0, lv["rate"].max() * 1.3)
    ax2.set_ylabel("7, 8월 가동 1,000일당 사건")
    ax2.set_title("과거 사고율 등급")
    ss.save(fig, "fig3_grade")


def fig4():
    s = pd.read_csv(RES / "stability.csv")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(s))
    for k in ["상", "중", "하"]:
        ax.plot(x, s[k], marker="o", color=LEVEL_COLOR[k], lw=1.8, label=f"등급 {k}")
    ax.plot(x, s["전체"], color=ss.DARK, lw=1, ls="--", label="전체")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}~" for d in s["start"]])
    ax.set_ylabel("가동 1,000일당 사건 (로그 축)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_title(f"7, 8월을 7구간으로 나눠도 상 > 중 > 하 ({int(s['order_holds'].sum())}/{len(s)})")
    ss.save(fig, "fig4_stability")


def main():
    ss.setup()
    fig1()
    fig2()
    fig3()
    fig4()


if __name__ == "__main__":
    main()
