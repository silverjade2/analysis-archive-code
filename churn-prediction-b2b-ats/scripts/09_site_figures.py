"""사이트용 그림 11장. 값은 results/*.csv, fig5의 점만 data/에서 읽음

모델 그림의 색은 고정: RED 기준일 고정 안 함(v1), BLUE 기준일 고정 설계(v2), 검은 선 oracle
fig10은 08의 subset_auc.csv를 읽음
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import DATA, REF_DATE, RESULTS, rng
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from sitestyle import BLUE, DARK, GRAY, LIGHT, MUTED, RED, W, head, save, setup

setup()
PCT = PercentFormatter(1.0, decimals=0)


def R(f):
    return pd.read_csv(RESULTS / f)


def bare(ax, keep=("bottom",)):
    for side, sp in ax.spines.items():
        sp.set_visible(side in keep)
    ax.tick_params(length=0)


mc = R("model_compare.csv")
cls = mc[mc.task == "classification"]
V1, V1A, V1S, V2 = "v1 snapshot", "v1 minus future/cumulative", "v1 snapshot (688)", "v2 timecut (688)"
MODELS = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]
EXT_COLS = set(pd.read_csv(DATA / "external.csv", nrows=0).columns) - {"company_id"}

# fig1. 결합 탈락
bb = R("join_bias_by_size.csv")
s = R("join_bias_summary.csv").set_index("metric").value
bands = ["50명 미만", "50 ~ 99명", "100 ~ 299명", "300 ~ 999명", "1,000명 이상"]
fig = plt.figure(figsize=(W, 4.5))
gs = fig.add_gridspec(2, 2, height_ratios=[5, 3], hspace=0.08, wspace=0.06)
a0, a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
for a, col in [(a0, bb.kept_rate), (a1, bb.churn_all)]:
    a.barh(range(5), col, height=0.62, color=[RED] + [GRAY] * 4)
    for i, v in enumerate(col):
        a.text(v + 0.02, i, f"{v:.0%}", va="center", color=RED if i == 0 else DARK)
    a.set_xlim(0, 1.12)
    a.invert_yaxis()
    a.set_xticks([])
    bare(a, keep=("left",))
a0.set_yticks(range(5), [f"{b} ({n}사)" for b, n in zip(bands, bb.n)])
a1.set_yticks(range(5), [""] * 5)
head(a0, "외부데이터 결합 뒤 남은 비율")
head(a1, "결합 전 이탈률")
tot = [
    (f"결합 전 전체 {s.n_companies:,.0f}사", s.churn_rate_all, GRAY),
    (f"빠진 {s.n_companies - s.n_kept:,.0f}사", s.churn_rate_dropped, RED),
    (f"남은 {s.n_kept:,.0f}사", s.churn_rate_kept, BLUE),
]
for i, (_, v, c) in enumerate(tot):
    a2.barh(i, v, height=0.62, color=c)
    a2.text(v + 0.008, i, f"{v:.1%}", va="center", color=DARK if c == GRAY else c)
a2.set_yticks(range(3), [t[0] for t in tot])
a2.set_xlim(0, 0.6)
a2.set_xticks([])
a2.invert_yaxis()
bare(a2, keep=("left",))
head(a2, "이탈률: 빠진 회사와 남은 회사")
save(fig, "fig1_join_bias")

# fig2. 최초 계약 연도
by = R("churn_by_first_year.csv")
x = np.arange(len(by))
fig, (a0, a1) = plt.subplots(2, 1, figsize=(W, 4.3), sharex=True, gridspec_kw={"height_ratios": [1.7, 1]})
last = [RED if y == 2023 else DARK for y in by.first_year]
a0.bar(x, by.churn_rate, width=0.66, color=GRAY)
a1.bar(x, by.mean_renewal_opportunities, width=0.66, color=BLUE)
for i, r in by.iterrows():
    a0.text(i, r.churn_rate + 0.02, f"{r.churn_rate:.0%}", ha="center", color=last[i])
    k = r.mean_renewal_opportunities
    a1.text(i, k + 0.25, f"{k:.1f}번" if k else "0번", ha="center", color=last[i])
a0.set_ylim(0, 0.9)
a1.set_ylim(0, 9.6)
for a in (a0, a1):
    a.set_yticks([])
    bare(a)
a1.set_xticks(x, [f"{y}년\n{n}사" for y, n in zip(by.first_year, by.n)])
a1.set_xlabel("최초 계약 연도와 회사 수")
head(a0, "기준일(2024-02) 이탈률")
head(a1, "기준일까지 겪은 갱신 결정 횟수 (평균)")
save(fig, "fig2_churn_by_first_year")

# fig3. 계약 이력 열의 target rate
fl = R("future_revenue_leak.csv").set_index("feature")
n_all = int(s.n_kept)
rate_all = R("label_stats_v1.csv").set_index("metric").value.churn_rate
lab = {
    "rev_2024": "2024년 매출 > 0",
    "rev_2025": "2025년 매출 > 0",
    "rev_2015": "2015년 매출 > 0",
    "n_contracts": "총 계약 수 > 중앙값",
    "total_revenue": "총매출 > 중앙값",
    "gubun_신규": "구분 = 신규",
}
fig, ax = plt.subplots(figsize=(W, 3.9))
for i, f in enumerate(lab):
    r = fl.loc[f]
    yes, no, n = r.churn_rate_if_positive, r.churn_rate_if_zero, int(r.n_positive)
    ax.plot([yes, no], [i, i], color=LIGHT, lw=5, solid_capstyle="round", zorder=1)
    for v, other, m, c in [(yes, no, n, RED), (no, yes, n_all - n, MUTED)]:
        ax.scatter(v, i, s=75, color=c, zorder=3)
        left = v < other
        ax.text(
            v + (-0.022 if left else 0.022),
            i,
            f"{v:.0%} ({m:,}사)",
            ha="right" if left else "left",
            va="center",
            color=c,
        )
ax.plot([rate_all] * 2, [-0.35, 5.5], color="#a1a1aa", lw=1, ls=(0, (4, 3)), zorder=0)
ax.text(rate_all, 5.6, f"전체 {rate_all:.1%}", ha="center", va="top", color=MUTED)
ax.text(0, -0.42, "조건에 맞는 회사", ha="center", va="bottom", color=RED, weight="semibold")
ax.text(fl.churn_rate_if_zero["rev_2024"], -0.42, "맞지 않는 회사", ha="left", va="bottom", color=MUTED)
ax.set_yticks(range(len(lab)), lab.values())
ax.set_ylim(6.0, -0.9)
ax.set_xlim(-0.21, 1.02)
ax.set_xticks([])
ax.set_xlabel("이탈률 (괄호는 회사 수)")
bare(ax, keep=())
save(fig, "fig3_future_revenue_leak")

# fig4. AUC와 oracle
o688 = mc[mc.variant == "oracle (688)"].auc.iloc[0]
o1141 = mc[mc.model == "truth_churn_p (exposure-aware)"].auc.iloc[0]
reg = mc[mc.task == "regression"].auc.iloc[0]
rows = [
    (0, V1, "기준일 고정 안 함", RED, o1141),
    (1, V1A, "고정 안 함, future·\ncumulative 열은 뺌", RED, o1141),
    (2.9, V1S, "기준일 고정 안 함", RED, o688),
    (3.9, V2, "기준일 고정 설계", BLUE, o688),
]
XR = 1.0
fig, ax = plt.subplots(figsize=(W, 4.2))
for y, v, _, c, o in rows:
    d = cls[cls.variant == v].set_index("model").auc
    ax.plot([o, d["LightGBM"]], [y, y], color=c, lw=6, alpha=0.16, solid_capstyle="butt", zorder=1)
    ax.scatter(d.drop("LightGBM"), [y] * 3, s=52, facecolor="white", edgecolor=c, lw=1.6, zorder=3)
    ax.scatter(d["LightGBM"], y, s=62, color=c, zorder=4)
    ax.text(
        XR + 0.021, y, f"{d['LightGBM'] - o:+.3f}", ha="center", va="center", color=c, weight="semibold", fontsize=11.5
    )
ax.scatter(reg, 0, s=52, marker="D", facecolor="white", edgecolor=RED, lw=1.6, zorder=3)
ax.text(reg - 0.004, 0.2, f"회귀 {reg:.3f}", ha="right", va="top", color=RED)
rf = cls[(cls.variant == V1S) & (cls.model == "Random Forest")].auc.iloc[0]
ax.text(rf + 0.005, 3.1, f"Random Forest {rf:.3f}", ha="right", va="top", color=RED)
for o, y0, y1, name in [(o1141, -0.45, 1.45, "결합한 회사 1,141사"), (o688, 2.45, 4.35, "T 시점 고객 688사")]:
    ax.plot([o, o], [y0, y1], color=DARK, lw=1.8, zorder=2)
    ax.text(o, y0 - 0.08, f"oracle {o:.3f}", ha="center", va="bottom", color=DARK)
    ax.text(0.801, y0 - 0.08, name, ha="left", va="bottom", color=DARK, weight="semibold")
ax.text(XR + 0.021, -0.53, "LightGBM과\noracle의 차이", ha="center", va="bottom", color=MUTED)
ax.set_yticks([r[0] for r in rows], [r[2] for r in rows])
ax.set_ylim(4.55, -1.25)
ax.set_xlim(0.8, XR + 0.042)
ax.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
ax.xaxis.set_major_formatter("{x:.2f}")
ax.set_xlabel("AUC (10-fold CV). 채운 점 LightGBM, 빈 점은 나머지 모델", loc="left")
bare(ax)
ax.spines["bottom"].set_bounds(0.8, XR)
save(fig, "fig4_auc_compare")

# fig5. SHAP
FN = {
    "first_year": "최초 계약 연도",
    "first_month": "최초 계약 월",
    "total_revenue": "총매출",
    "n_contracts": "총 계약 수",
    "rev_2024": "2024년 매출",
    "gubun_신규": "구분 = 신규",
    "remaining_months_T": "잔여 계약 개월",
    "revenue_last12m_T": "직전 12개월 매출",
    "tenure_months_T": "재직 개월",
    "total_revenue_T": "T까지 총매출",
    "employees_ext": "재직 인원",
    "headcount_growth": "인원 성장률",
    "hiring_rate": "채용 비율",
    "attrition_growth": "퇴사 증가율",
}
TOP = 8
feat1 = pd.read_csv(DATA / "features_v1.csv").sample(frac=0.95, random_state=786).reset_index(drop=True)  # 05와 같은 행
feat2 = pd.read_csv(DATA / "features_v2.csv")
fig, axes = plt.subplots(2, 1, figsize=(W, 5.9), sharex=True)
panels = [
    (axes[0], "v1", feat1, "기준일 고정 안 함 (1,141사)", ["#ead9d3", RED, "#4a1a0c"], {0, 1, 2, 3}, RED),
    (axes[1], "v2", feat2, "기준일 고정 설계 (688사)", ["#d8dce1", BLUE, "#1f2830"], {2, 3}, DARK),
]
for ax, tag, X, name, ramp, strong, accent in panels:
    sv = pd.read_csv(DATA / f"shap_values_{tag}.csv")
    imp = R(f"shap_importance_{tag}.csv").head(TOP)
    r = rng(99)
    cmap = LinearSegmentedColormap.from_list(tag, ramp)
    ax.axvline(0, color="#a1a1aa", lw=0.9, zorder=0)
    for i, (f, share) in enumerate(zip(imp.feature, imp.share)):
        rk = X[f].rank(pct=True)
        ax.scatter(sv[f], i + r.normal(0, 0.1, len(sv)), c=rk, cmap=cmap, s=7, alpha=0.75, lw=0, vmin=0, vmax=1)
        ax.text(
            10.4,
            i,
            f"{share:.0%}",
            ha="right",
            va="center",
            color=accent if i in strong else MUTED,
            weight="semibold" if i in strong else "normal",
        )
    ax.set_yticks(range(TOP), [FN[f] + (" (외부)" if f in EXT_COLS else "") for f in imp.feature])
    ax.set_ylim(TOP - 0.45, -0.6)
    ax.set_xlim(-10.2, 10.5)
    ax.set_xticks([-10, -5, 0, 5])
    bare(ax)
    head(ax, name)
    ax.set_title("SHAP 비중", loc="right", pad=8, fontsize=10.5, color=MUTED, weight="normal")
axes[1].set_xlabel("SHAP value (오른쪽일수록 이탈로 예측). 점이 진할수록 그 열의 값이 큼")
save(fig, "fig5_shap_v1_vs_v2")

# fig6. 기준일 sweep. 바뀐 라벨이 한 방향뿐이라 flip_rate는 39.2%에서 벌어진 폭과 같음. 패널 하나로
sw = R("reference_date_sweep.csv")
sw["ref_date"] = pd.to_datetime(sw.ref_date)
live = sw[sw["mode"] == "live"].set_index("ref_date")
frz = sw[sw["mode"] == "frozen"].set_index("ref_date")
base = live.churn_rate[REF_DATE]
post = live.index >= REF_DATE
fig, ax = plt.subplots(figsize=(W, 4.0))
ax.fill_between(live.index[post], live.churn_rate[post], frz.churn_rate[post], color=RED, alpha=0.07, lw=0)
ax.plot([REF_DATE, live.index.max()], [base, base], color="#a1a1aa", lw=1, ls=(0, (4, 3)))
ax.plot(frz.index[post], frz.churn_rate[post], color=RED, lw=2.4)
ax.plot(live.index, live.churn_rate, color=BLUE, lw=2.4)
ax.axvline(REF_DATE, ymax=0.62, color="#a1a1aa", lw=1)
ax.scatter([REF_DATE], [base], color=DARK, s=44, zorder=5)
ax.annotate(
    f"고정 기준일 2024-02\n이탈률 {base:.1%}",
    (REF_DATE, base),
    xytext=(-8, 14),
    textcoords="offset points",
    ha="right",
    va="bottom",
    color=DARK,
)
for months in (6, 12, 24):
    d = REF_DATE + pd.DateOffset(months=months)
    for ser, c, up in [(frz, RED, True), (live, BLUE, False)]:
        v = ser.churn_rate[d]
        ax.scatter([d], [v], color=c, s=34, zorder=5)
        ax.annotate(
            f"{v:.0%}",
            (d, v),
            xytext=(-5 if up else 5, 3 if up else -5),
            textcoords="offset points",
            ha="right" if up else "left",
            va="bottom" if up else "top",
            color=c,
            weight="semibold",
        )
ax.text(pd.Timestamp("2025-05-20"), 0.76, "데이터 갱신 없이\n날짜만 지난 경우", color=RED, va="center")
ax.text(pd.Timestamp("2026-06-15"), 0.505, "새 계약을 반영한 경우", color=BLUE, ha="right", va="center")
ax.text(
    pd.Timestamp("2026-06-15"), base - 0.02, "39.2%에서 벌어진 만큼 라벨이 바뀐다", color=MUTED, ha="right", va="top"
)
ax.set_ylim(0.2, 1.02)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.yaxis.set_major_formatter(PCT)
ax.grid(axis="y")
ticks = [REF_DATE + pd.DateOffset(months=m) for m in (-6, 0, 6, 12, 18, 24)]
ax.set_xticks(ticks, ["6개월 전", "2024-02", "6개월 뒤", "1년 뒤", "1년 6개월 뒤", "2년 뒤"])
ax.set_xlabel("기준일 (as-of date)")
bare(ax)
head(ax, unit="이탈률 (같은 1,201사)")
save(fig, "fig6_reference_date_sweep")

# fig7. KM
km = R("km_by_product.csv")
XMAX = 60
series = [("both", BLUE, "-", "A+B"), ("posting", "#a1a1aa", (0, (4, 1.5)), "B만"), ("diag", MUTED, "-", "A만")]
fig, (a0, at) = plt.subplots(2, 1, figsize=(W, 4.6), sharex=True, gridspec_kw={"height_ratios": [4.2, 1]})
ends = {"both": 0, "posting": 0.012, "diag": -0.012}
for j, (prod, c, ls, name) in enumerate(series):
    d = km[(km["product"] == prod) & (km.month <= XMAX)].set_index("month")
    a0.fill_between(d.index, d.ci_lower, d.ci_upper, step="post", color=c, alpha=0.13, lw=0)
    a0.step(d.index, d.survival, where="post", color=c, lw=2.6 if prod == "both" else 2, ls=ls)
    tc = BLUE if prod == "both" else "#52525b"
    a0.text(61, d.survival[60] + ends[prod], f"{name} {d.survival[60]:.0%}", va="center", color=tc, weight="semibold")
    at.text(-2, j, name, ha="right", va="center", color=tc)
    for t in (0, 12, 24, 36, 48, 60):
        at.text(t, j, f"{d.at_risk[t]}", ha="center", va="center", color=tc)
k24 = km[km.month == 24].set_index("product").survival
a0.scatter([24] * 3, k24[["both", "posting", "diag"]], s=30, color=[BLUE, "#a1a1aa", MUTED], zorder=5)
a0.annotate(
    f"24개월 {k24['both']:.0%}", (24, k24["both"]), xytext=(4, 5), textcoords="offset points", color=BLUE, va="bottom"
)
a0.annotate(
    f"24개월 A만 {k24['diag']:.0%}, B만 {k24['posting']:.0%}",
    (23.6, k24["diag"]),
    xytext=(0, -20),
    textcoords="offset points",
    color="#52525b",
    ha="right",
    va="top",
)
a0.set_ylim(0, 1.03)
a0.yaxis.set_major_formatter(PCT)
a0.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
a0.grid(axis="y")
a0.set_xlim(-0.5, 68)
a0.set_xticks([0, 12, 24, 36, 48, 60])
a0.tick_params(labelbottom=False)
bare(a0)
head(a0, unit="계약 유지 확률 (Kaplan-Meier, 음영은 95% 신뢰구간)")
at.set_ylim(2.6, -0.6)
at.set_yticks([])
bare(at, keep=())
at.set_xlabel("최초 계약 후 개월")
head(at, unit="그 시점에 관측 중인 회사 수")
save(fig, "fig7_survival")

# fig8. calibration
cal = R("calibration.csv")
fig, ax = plt.subplots(figsize=(W, 4.4))
ax.plot([0, 1], [0, 1], color="#a1a1aa", ls=(0, (4, 3)), lw=1.2)
ax.text(0.27, 0.235, "예측 = 실제", color=MUTED, ha="left", va="top")
for tag, c in [("v1", RED), ("v2", BLUE)]:
    d = cal[(cal.variant == tag) & cal.mean_pred.notna()]
    ax.plot(d.mean_pred, d.frac_pos, marker="o", ms=7, mec="white", mew=1, color=c, lw=2.2, clip_on=False, zorder=3)
b = cal[cal.brier.notna()].set_index("variant").brier
top = cal[(cal.variant == "v2") & cal.mean_pred.notna()].iloc[-1]
ax.text(0.8, 0.87, f"기준일 고정 안 함\nBrier {b['v1']:.3f}", color=RED, ha="right", va="center", weight="semibold")
ax.text(
    1.06,
    0.555,
    f"기준일 고정 설계, Brier {b['v2']:.3f}\n예측 {top.mean_pred:.0%}, 실제 {top.frac_pos:.0%}",
    color=BLUE,
    ha="right",
    va="top",
    weight="semibold",
)
ax.vlines(top.mean_pred, top.frac_pos + 0.02, top.mean_pred, color=BLUE, lw=1.2, ls=(0, (2, 2)))
ax.set_xlim(-0.02, 1.06)
ax.set_ylim(-0.02, 1.03)
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(PCT)
    axis.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
ax.grid()
ax.set_xlabel("예측 이탈 확률 (LightGBM OOF, 8분위 평균)")
bare(ax)
head(ax, unit="실제 이탈률")
save(fig, "fig8_calibration")

# fig9. 외부데이터 포함/제외
ab = R("external_ablation.csv").set_index("model").auc
inc = cls[cls.variant == V2].set_index("model").auc
grp = R("shap_group_v2.csv").set_index("source")
fig, (a0, a1) = plt.subplots(2, 1, figsize=(W, 4.6), gridspec_kw={"height_ratios": [4.6, 3]})
for i, m in enumerate(MODELS):
    a0.plot([ab[m], inc[m]], [i, i], color=LIGHT, lw=5, zorder=1, solid_capstyle="round")
    a0.scatter(ab[m], i, s=70, facecolor="white", edgecolor=MUTED, lw=1.6, zorder=3)
    a0.scatter(inc[m], i, s=75, color=BLUE, zorder=3)
    a0.text(ab[m] - 0.003, i, f"{ab[m]:.3f}", ha="right", va="center", color=MUTED)
    a0.text(inc[m] + 0.003, i, f"{inc[m]:.3f}", ha="left", va="center", color=BLUE, weight="semibold")
    a0.text(0.888, i, f"+{inc[m] - ab[m]:.3f}", ha="right", va="center", color=DARK)
a0.text(ab[MODELS[0]], -0.42, "외부데이터 제외 (16열)", ha="center", va="bottom", color=MUTED)
a0.text(inc[MODELS[0]], -0.42, "포함 (29열)", ha="center", va="bottom", color=BLUE, weight="semibold")
a0.text(0.888, -0.42, "차이", ha="right", va="bottom", color=DARK)
a0.set_yticks(range(4), MODELS)
a0.set_ylim(3.45, -0.8)
a0.set_xlim(0.775, 0.889)
a0.set_xticks([])
bare(a0, keep=())
head(a0, "AUC (10-fold CV, 688사)")
src = {"contract": "내부 계약", "external": "외부데이터", "company": "기업 속성"}
for j, k in enumerate(src):
    c = BLUE if k == "external" else GRAY
    a1.barh(j, grp.share[k], color=c, height=0.6)
    a1.text(grp.share[k] + 0.008, j, f"{grp.share[k]:.1%}", va="center", color=DARK)
a1.set_yticks(range(3), [f"{name} ({grp.n[k]}열)" for k, name in src.items()])
a1.set_ylim(2.5, -0.5)
a1.set_xlim(0, 0.68)
a1.set_xticks([])
bare(a1, keep=("left",))
head(a1, "SHAP 비중 (LightGBM, 포함한 모델)")
save(fig, "fig9_external_ablation")

# fig10. 회사 범위를 좁혀 가며 본 AUC
sub = R("subset_auc.csv")
fig, ax = plt.subplots(figsize=(W, 3.5))
names = ["T 시점 고객 전체", "이탈로 잡힐 수 있는 회사\n(잔여 9개월 이하)", "그중 T에 계약이\n남은 회사"]
for i, r in sub.iterrows():
    ax.plot([r.auc_no_external, r.auc_all], [i, i], color=LIGHT, lw=5, zorder=1, solid_capstyle="round")
    ax.scatter(r.auc_no_external, i, s=70, facecolor="white", edgecolor=MUTED, lw=1.6, zorder=3)
    ax.scatter(r.auc_all, i, s=75, color=BLUE, zorder=3)
    ax.plot([r.auc_oracle] * 2, [i - 0.2, i + 0.2], color=DARK, lw=2.2, zorder=4)
    ax.text(max(r.auc_no_external, 0.523), i + 0.19, f"{r.auc_no_external:.3f}", ha="center", va="top", color=MUTED)
    ax.text(r.auc_all, i + 0.19, f"{r.auc_all:.3f}", ha="center", va="top", color=BLUE, weight="semibold")
    ax.text(r.auc_oracle + 0.007, i, f"{r.auc_oracle:.3f}", ha="left", va="center", color=DARK)
r = sub.iloc[0]
ax.text(r.auc_no_external + 0.01, -0.22, "외부데이터 제외", ha="right", va="bottom", color=MUTED)
ax.text(r.auc_all - 0.004, -0.22, "포함", ha="center", va="bottom", color=BLUE, weight="semibold")
ax.text(r.auc_oracle, -0.22, "oracle", ha="left", va="bottom", color=DARK)
ax.axvline(0.5, color="#a1a1aa", lw=1, ls=(0, (4, 3)), zorder=0)
ax.text(0.505, -0.22, "0.5 = 무작위", ha="left", va="bottom", color=MUTED)
ax.set_yticks(range(3), [f"{a}\n{n}사, 이탈 {c:.0%}" for a, n, c in zip(names, sub.n, sub.churn_rate)])
ax.set_ylim(2.55, -0.65)
ax.set_xlim(0.48, 0.92)
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax.set_xlabel("AUC (LightGBM, 같은 10-fold OOF 점수)")
bare(ax)
save(fig, "fig10_subset_auc")

# fig11. Cox 위험비와 01의 갱신 확률 식에 넣은 방향
cx = R("cox_summary.csv").set_index("feature")
cox = [
    ("product_both", "상품 A+B (A만 대비)", "낮춤"),
    ("headcount_growth", "인원 성장률", "낮춤"),
    ("log_hiring_rate", "채용 비율 (log)", "낮춤"),
    ("log_employees", "재직 인원 (log)", "낮춤"),
    ("firm_age", "업력", "높임"),
    ("log_attrition_rate", "퇴사 비율 (log)", "높임"),
    ("product_posting", "상품 B만 (A만 대비)", "넣지 않음"),
]
fig, ax = plt.subplots(figsize=(W, 3.9))
for i, (f, _, d) in enumerate(cox):
    r = cx.loc[f]
    lo, hi = r["exp(coef) lower 95%"], r["exp(coef) upper 95%"]
    c = BLUE if r.p < 0.05 else "#a1a1aa"
    tc = BLUE if r.p < 0.05 else MUTED
    ax.plot([lo, hi], [i, i], color=c, lw=2.4, solid_capstyle="round")
    ax.scatter(r["exp(coef)"], i, color=c, s=62, zorder=5, edgecolor="white", lw=1)
    ax.text(2.1, i, f"{r['exp(coef)']:.2f} ({lo:.2f} ~ {hi:.2f})", ha="center", va="center", color=tc)
    ax.text(3.05, i, d, ha="center", va="center", color=DARK if d != "넣지 않음" else MUTED)
ax.plot([1, 1], [-0.5, len(cox) - 0.4], color=DARK, lw=1)
ax.text(0.97, -0.62, "이탈 위험을 낮춤", ha="right", va="bottom", color=MUTED)
ax.text(1.03, -0.62, "높임", ha="left", va="bottom", color=MUTED)
ax.text(2.1, -0.62, "위험비 (95% CI)", ha="center", va="bottom", color=MUTED)
ax.text(3.05, -0.62, "생성기에\n넣은 방향", ha="center", va="bottom", color=MUTED)
ax.set_xscale("log")
ax.set_xlim(0.38, 3.55)
ax.set_xticks([0.5, 0.7, 1.0, 1.4], ["0.5", "0.7", "1.0", "1.4"])
ax.minorticks_off()
ax.set_yticks(range(len(cox)), [c[1] for c in cox])
ax.set_ylim(len(cox) - 0.4, -1.35)
ax.set_xlabel("이탈 위험비 (Cox PH, 로그 축). 연속 변수는 1 SD 증가당", loc="left")
bare(ax)
ax.spines["bottom"].set_bounds(0.38, 1.6)
save(fig, "fig11_cox_hazard")
