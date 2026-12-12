"""그림 6장. 값은 outputs/results 의 CSV에서 읽기만 함"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import CODE_NAME, MIN_RATIO, MIN_SUPPORT, RES
from matplotlib.ticker import NullFormatter

CAT_COLOR = {
    "주행": ss.GRAY,
    "유저 조작": ss.BLUE,
    "배터리": ss.MUTED,
    "기능 정지": ss.ORANGE,
    "통신, SW": ss.LIGHT_BLUE,
    "부품 고장": ss.LIGHT_ORANGE,
    "사고": ss.DARK,
}


def label(code):
    return f"{CODE_NAME[code]} ({code})"


def fig1():
    cat = pd.read_csv(RES / "log_by_category.csv")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    y = np.arange(len(cat))
    ax.barh(y, cat["share"], color=[CAT_COLOR[c] for c in cat["category"]], height=0.6)
    for i, r in cat.iterrows():
        ax.text(r["share"] * 1.15, i, f"{r['share']:.2%}  ({r['codes']}종)", va="center", fontsize=9, color=ss.DARK)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c} ({s})" for c, s in zip(cat["category"], cat["stage"])])
    ax.invert_yaxis()
    ax.set_xlabel("전체 로그 중 비중 (로그 축)")
    ax.set_title("에러 로그의 범주별 구성")
    ss.save(fig, "fig1_log_mix")


def fig2():
    t = pd.read_csv(RES / "lift.csv")
    t = t[t["window"] == 7]
    cal = t[t["denom"] == "달력일"].set_index("code")
    op = t[t["denom"] == "가동일"].set_index("code")
    order = op.sort_values("ratio").index
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(order))
    ax.scatter(cal.loc[order, "lift"], y, color=ss.GRAY, s=28, label="달력일 분모 배수", zorder=3)
    ax.scatter(op.loc[order, "lift"], y, color=ss.BLUE, s=28, label="가동일 분모 배수", zorder=3)
    ax.scatter(op.loc[order, "ratio"], y, color=ss.ORANGE, s=34, label="활동량 baseline 대비", zorder=4)
    ax.axvline(MIN_RATIO, color=ss.DARK, lw=1, ls="--")
    ax.axvline(1, color=ss.LIGHT, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([label(c) for c in order])
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x")
    ax.set_xlabel("기준 시점 직전 7일, 평소 대비 배수 (로그 축)")
    ax.set_title("직전 7일 배수: 활동량 baseline으로 나누면 모터 구속 말고는 1 근처로 모인다")
    ax.legend(loc="lower right")
    ss.save(fig, "fig2_lift")


def fig3():
    r = pd.read_csv(RES / "random_baseline.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (w, g) in zip(axes, r.groupby("window")):
        col = np.where(g["above_random"], ss.ORANGE, ss.GRAY)
        ax.scatter(g["support"], g["ratio"], c=col, s=30, zorder=3)
        ax.axhline(MIN_RATIO, color=ss.DARK, lw=1, ls="--")
        ax.axvline(MIN_SUPPORT, color=ss.DARK, lw=1, ls="--")
        ax.fill_between([MIN_SUPPORT, 3000], MIN_RATIO, 10, color=ss.LIGHT_ORANGE, alpha=0.35, lw=0)
        for _, x in g[g["ratio"] >= MIN_RATIO].iterrows():
            ax.annotate(
                CODE_NAME[x["code"]],
                (x["support"], x["ratio"]),
                xytext=(-6, 3),
                textcoords="offset points",
                ha="right",
                fontsize=8,
            )
        n1 = g[g["code"] == "N1"].iloc[0]
        ax.annotate(
            "주행 기록 4종", (n1["support"], n1["ratio"]), xytext=(-30, -16), textcoords="offset points", fontsize=8
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 3000)
        ax.set_ylim(0.2, 10)
        ax.set_yticks([0.25, 0.5, 1, 2, 4, 8])
        ax.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8"])
        ax.set_xlabel("support (창에 그 코드가 찍힌 기준 시점 수)")
        ax.set_title(f"직전 {w}일")
    axes[0].set_ylabel("활동량 baseline 대비 배수")
    axes[0].scatter([], [], c=ss.ORANGE, s=30, label="무작위 기준선 상위 5% 초과")
    axes[0].scatter([], [], c=ss.GRAY, s=30, label="기준선 안")
    fig.legend(loc="upper right", bbox_to_anchor=(axes[-1].get_position().x1, 1.05), ncol=2)
    fig.suptitle(
        "후보 영역 (support 30 이상, 배수 2 이상, 색칠한 칸) 은 세 창 모두 비어 있다",
        x=0.06,
        y=1.04,
        ha="left",
        fontsize=12,
    )
    ss.save(fig, "fig3_candidates")


def fig4():
    m = pd.read_csv(RES / "matching.csv")
    d = pd.read_csv(RES / "driving_anomaly.csv")
    designs = list(dict.fromkeys(m["design"]))
    short = ["없음", "월", "월 + 주행\n+ 설치 30일", "같은 매칭\n1:10"]
    codes = ["U1", "U2", "U3", "P1", "V1", "M2", "C2", "M1"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    x = np.arange(len(designs))
    for code in codes:
        v = m[m["code"] == code].set_index("design").loc[designs, "ratio"]
        color = ss.ORANGE if code == "M1" else ss.BLUE
        ax.plot(x, v, color=color, marker="o", lw=1.6 if code == "M1" else 1, alpha=1 if code == "M1" else 0.6)
        if code == "M1":
            ax.text(x[-1] + 0.12, v.iloc[-1], label(code), fontsize=8, va="center", color=color)
    ax.text(x[-1] + 0.12, 1.03, "유저 조작, 기능 정지,\n통신 7종", fontsize=8, va="bottom", color=ss.BLUE)
    ax.axhline(1, color=ss.LIGHT, lw=1)
    ax.axhline(MIN_RATIO, color=ss.DARK, lw=1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_xlim(-0.2, len(designs) + 0.6)
    ax.set_ylabel("사건 창 출현율 ÷ 대조 창 출현율")
    ax.set_title("매칭을 강하게 할수록 1로 내려온다 (모터 구속만 남음)")
    ax = axes[1]
    y = np.arange(len(d))
    ax.errorbar(
        d["ratio"], y, xerr=[d["ratio"] - d["ratio_lo"], d["ratio_hi"] - d["ratio"]], fmt="o", color=ss.BLUE, capsize=3
    )
    ax.axvline(1, color=ss.LIGHT, lw=1)
    ax.axvline(1.5, color=ss.DARK, lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            "주행 1회당 주행 기록\n(수준)",
            "주행 1회당 주행 기록\n(기기 자기 기준 변화)",
            "주행 횟수\n(기기 자기 기준 변화)",
        ]
    )
    ax.invert_yaxis()
    ax.set_xlim(0.6, 1.8)
    ax.set_xlabel("대조 상위 20% 구간에 드는 비율의 비 (95% 구간)")
    ax.set_title("주행 이상: 기준 1.5에 닿는 것이 없다")
    ss.save(fig, "fig4_matching")


def fig5():
    lt = pd.read_csv(RES / "alarm_lift.csv")
    bt = pd.read_csv(RES / "alarm_burden.csv")
    lt = lt[lt["support"] >= 10].sort_values("ratio")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    y = np.arange(len(lt))
    col = [ss.ORANGE if c else ss.BLUE for c in lt["candidate"]]
    ax.scatter(lt["ratio"], y, c=col, s=34, zorder=3)
    ax.axvline(MIN_RATIO, color=ss.DARK, lw=1, ls="--")
    ax.axvline(1, color=ss.LIGHT, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([label(c) for c in lt["code"]])
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4])
    ax.set_xticklabels(["0.5", "1", "2", "4"])
    ax.set_xlim(0.4, 6)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x")
    ax.set_xlabel("사건 직전 30분 출현 비율 ÷ 대조 분, 배터리 경고 대비")
    ax.set_title("사건 직전 30분에 몰리는 코드")
    ax = axes[1]
    bt = bt[bt["code"].isin(lt.loc[lt["candidate"], "code"])].reset_index(drop=True)
    y = np.arange(len(bt))
    h = 0.25
    ax.barh(y - h, bt["alarms_per_day"], height=h, color=ss.GRAY, label="하루 경보")
    ax.barh(y, bt["events_per_day"], height=h, color=ss.BLUE, label="하루 사건")
    ax.barh(y + h, bt["alarms_per_day"] * bt["precision"], height=h, color=ss.ORANGE, label="그중 맞은 경보")
    for i, r in bt.iterrows():
        ax.text(
            r["alarms_per_day"] * 1.15,
            i - h,
            f"{r['alarms_per_day']:.0f}건, 맞는 비율 {r['precision']:.2%}, 사건의 {r['recall']:.0%}에 앞섬",
            va="center",
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlim(0.5, 5000)
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["1", "10", "100", "1,000"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y)
    ax.set_yticklabels([label(c) for c in bt["code"]])
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_xlabel("평가 기간 fleet 하루 평균 (로그 축)")
    ax.set_title("경보로 울리면 맞는 것은 100번에 1번 아래")
    ss.save(fig, "fig5_alarm")


def fig6():
    r = pd.read_csv(RES / "model_preview.csv").set_index("model")
    data = pd.read_csv(RES / "model_data.csv")
    base = data.loc[data["split"] == "평가", "base_rate"].iloc[0]
    rule = [k for k in r.index if k.startswith("단일")][0]
    order = [
        rule,
        "이력만 (로지스틱 회귀)",
        "로지스틱 회귀 이력 뺀 모델",
        "로지스틱 회귀 에러 뺀 모델",
        "로지스틱 회귀 활동 뺀 모델",
        "로지스틱 회귀 전체",
    ]
    names = ["단일 코드 규칙", "이력만", "전체에서 이력 뺌", "전체에서 에러 뺌", "전체에서 활동 뺌", "전체 (42개)"]
    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(order))
    v = r.loc[order]
    col = [ss.ORANGE if n in ("전체에서 에러 뺌", "전체 (42개)") else ss.BLUE for n in names]
    ax.errorbar(
        v["pr_auc"],
        y,
        xerr=[v["pr_auc"] - v["pr_auc_lo"], v["pr_auc_hi"] - v["pr_auc"]],
        fmt="none",
        ecolor=ss.GRAY,
        capsize=3,
    )
    ax.scatter(v["pr_auc"], y, c=col, s=40, zorder=3)
    for i, (_, x) in enumerate(v.iterrows()):
        ax.text(x["pr_auc_hi"] + 0.001, i, f"{x['pr_auc']:.3f} (기저율의 {x['x_base']:.1f}배)", va="center", fontsize=8)
    ax.axvline(base, color=ss.DARK, lw=1, ls="--")
    ax.text(base, -0.75, f" 기저율 {base:.3f}", fontsize=8, color=ss.DARK)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 0.11)
    ax.set_ylim(-1, len(order) - 0.5)
    ax.set_xlabel("평가 기간 PR-AUC (기기 단위 부트스트랩 95% 구간), 로지스틱 회귀")
    ax.set_title("에러 feature를 빼도 그대로, 이력을 빼면 떨어진다")
    ss.save(fig, "fig6_model")


def main():
    ss.setup()
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()


if __name__ == "__main__":
    main()
