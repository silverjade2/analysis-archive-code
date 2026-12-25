"""사이트용 그림 7장 (outputs/figures/site)

outputs/results CSV를 읽어 그리기만 함. fig5, fig6의 feature 값과 기기군만 data/에서 붙임
색은 전부 같은 뜻. RED 심각 이벤트 기기와 그 신호, BLUE W7 상시 높음 군, GRAY 나머지
fig4, fig7만 RED가 글에서 짚는 값 (scale_pos_weight, 처음 표의 차이)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from matplotlib.colors import LinearSegmentedColormap

DATA = ss.OUT.parents[2] / "data"
RES = ss.OUT.parents[1] / "results"
PALE = "#d9d9de"


def metric(name):
    return pd.read_csv(RES / name).set_index("metric")["value"]


def event_axis(ax, start):
    """신호 구간 음영과 이벤트 당일 선"""
    ax.axvspan(start, 0, color="#f4f4f5", zorder=0)
    ax.axvline(0, color=ss.MUTED, lw=1, ls=(0, (2, 2)), zorder=1)


def fig1():
    d = pd.read_csv(RES / "event_aligned.csv").dropna(subset=["w3_severe"])
    v = metric("signal_validation.csv")
    fig, ax = plt.subplots(figsize=(ss.W, 3.3))
    event_axis(ax, -7)
    ax.plot(d["rel_day"], d["w3_control"], color=ss.GRAY, lw=2)
    ax.plot(d["rel_day"], d["w3_severe"], color=ss.RED, lw=2.2)
    peak = v["w3_daily_mean_event_day"]
    ax.plot([0], [peak], "o", color=ss.RED, ms=6)
    ax.text(0.5, peak, f"당일 {peak:.2f}건", color=ss.RED, weight="semibold", va="center")
    ax.text(-4, 2.5, "심각 이벤트 기기 40대", color=ss.RED, weight="semibold", ha="right", va="center")
    ax.text(-19, 0.62, f"8일 전까지 평균 {v['w3_daily_mean_before_ramp']:.2f}건", color=ss.RED, ha="center")
    ax.text(1.2, 1.5, "일반 기기 400대\n(가짜 이벤트일)", color=ss.MUTED, va="center")
    ax.text(-6.8, 4.62, "W3를 늘린 구간", color=ss.MUTED, va="center")
    ax.set_xlim(-30, 6.5)
    ax.set_ylim(0, 4.9)
    ax.set_xticks([-28, -21, -14, -7, 0], ["28일 전", "21일 전", "14일 전", "7일 전", "이벤트 당일"])
    ax.set_yticks(range(5))
    ax.grid(axis="y")
    ss.head(ax, unit="W3 경고, 기기당 하루 평균 건수")
    ss.save(fig, "fig1_w3_ramp")


def fig2():
    d = pd.read_csv(RES / "event_aligned.csv")
    v = metric("signal_validation.csv")
    fig, axes = plt.subplots(2, 1, figsize=(ss.W, 4.9), sharex=True, height_ratios=[1.25, 1])
    for ax, col in zip(axes, ("std", "mean")):
        event_axis(ax, -14)
        ax.plot(d["rel_day"], d[f"usage_{col}_control"], color=ss.GRAY, lw=2)
        ax.plot(d["rel_day"], d[f"usage_{col}_severe"], color=ss.RED, lw=2)
        ax.grid(axis="y")
    top, bottom = axes
    before, inside = v["usage_norm_std_before_window"], v["usage_norm_std_signal_window"]
    top.text(-37, 0.29, f"15일 전까지 평균 {before:.2f}", color=ss.RED, ha="center")
    top.text(-15, 0.5, f"14일 전부터 평균 {inside:.2f}", color=ss.RED, weight="semibold", ha="right", va="center")
    top.text(-59, 0.545, "심각 이벤트 기기 40대", color=ss.RED, weight="semibold", va="center")
    top.text(-59, 0.455, "일반 기기 400대 (가짜 이벤트일)", color=ss.MUTED, va="center")
    top.set_ylim(0, 0.78)
    top.set_yticks([0, 0.2, 0.4, 0.6])
    bottom.set_ylim(0.6, 1.4)
    bottom.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    kept = d.loc[d["rel_day"].between(-14, 0), "usage_mean_severe"].mean()
    bottom.text(-15, 1.3, f"14일 전부터 평균 {kept:.2f}", color=ss.RED, weight="semibold", ha="right", va="center")
    bottom.set_xlim(-60, 6)
    bottom.set_xticks([-56, -42, -28, -14, 0], ["56일 전", "42일 전", "28일 전", "14일 전", "이벤트 당일"])
    ss.head(top, "사용량의 기기 간 표준편차", "기기마다 평소 사용량을 1로 맞춘 값")
    ss.head(bottom, "사용량의 평균", "같은 값의 기기 평균")
    ss.save(fig, "fig2_usage_variance")


def fig3():
    v = metric("signal_validation.csv")
    n = pd.read_csv(DATA / "ground_truth.csv")["group"].value_counts()
    rows = [
        ("confounder", "W7 상시 높음 군", ss.BLUE),
        ("severe", "심각 이벤트 기기", ss.RED),
        ("normal", "일반 기기", ss.GRAY),
    ]
    fig, ax = plt.subplots(figsize=(ss.W, 2.5))
    for y, (key, _, color) in enumerate(rows):
        w7 = v[f"w7_daily_mean_{key}"]
        hit = round(v[f"severe_rate_{key}"] * n[key])
        ax.barh(y, w7, color=color, height=0.56)
        ax.text(w7 + 0.06, y, f"{w7:.2f}건", va="center", weight="semibold", color=ss.DARK)
        ax.text(5.35, y, f"{n[key]}대 중 {hit}대", va="center", ha="right", weight="semibold", color=ss.DARK)
    ax.set_yticks(range(3), [label for _, label, _ in rows], fontsize=11)
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(0, 5.4)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ss.head(ax, unit="W7 경고, 기기당 하루 평균 건수")
    ax.annotate(
        "심각 이벤트를 겪은 기기",
        (5.35, 1),
        xytext=(0, 6),
        xycoords=("data", "axes fraction"),
        textcoords="offset points",
        ha="right",
        color=ss.MUTED,
        fontsize=10,
    )
    ss.save(fig, "fig3_w7_confounder")


def fig4():
    # recall 0은 sklearn이 붙인 끝점 (precision 1)이라 뺌
    curves = pd.read_csv(RES / "pr_curves.csv").query("recall > 0")
    auc = pd.read_csv(RES / "model_compare.csv").set_index("variant")["pr_auc"]
    base = metric("split_stats.csv")
    rate = base["test_positive"] / base["test_rows"]
    fig, ax = plt.subplots(figsize=(ss.W, 4.1))
    for key, color, lw, ls in (
        ("class_weight", ss.GRAY, 2, "-"),
        ("no_handling", ss.BLUE, 2, "-"),
        ("scale_pos_weight", ss.RED, 2.2, "-"),
    ):
        c = curves[curves["variant"] == key]
        ax.plot(c["recall"], c["precision"], color=color, lw=lw, ls=ls)
    ax.axhline(rate, color=ss.DARK, lw=1.2, ls=(0, (2, 2)))
    ax.text(0.6, 0.83, f"처리 없음  {auc['no_handling']:.3f}", color=ss.BLUE, weight="semibold")
    ax.text(0.04, 0.70, f"class_weight  {auc['class_weight']:.3f}", color=ss.MUTED, weight="semibold")
    ax.annotate("", (0.365, 0.735), xytext=(0.29, 0.72), arrowprops={"arrowstyle": "-", "color": ss.MUTED, "lw": 0.9})
    ax.text(0.2, 0.3, f"scale_pos_weight  {auc['scale_pos_weight']:.3f}", color=ss.RED, weight="semibold")
    ax.text(0.2, 0.035, f"무작위로 부르면 precision {rate:.3f} (양성 비율)", color=ss.DARK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlabel("recall (양성 42행 가운데 잡은 비율)")
    ax.grid(axis="y")
    ss.head(ax, unit="precision (경보 가운데 진짜 비율). 이름 옆 숫자는 PR-AUC")
    ss.save(fig, "fig4_pr_curves")


def test_rows():
    shap = pd.read_csv(RES / "shap_test_rows.csv")
    feats = pd.read_csv(DATA / "features.csv", usecols=["device_id", "day", "target", *shap.columns[2:]])
    return shap.merge(feats, on=["device_id", "day"], suffixes=("_shap", ""), validate="1:1")


def swarm(x, bins, max_half):
    """bin마다 위아래로 쌓은 y 자리. 가장 빽빽한 bin이 max_half"""
    b = np.digitize(x, bins)
    y = np.zeros(len(x))
    top = np.bincount(b).max()
    for k in np.unique(b):
        idx = np.flatnonzero(b == k)
        y[idx] = np.linspace(-1, 1, len(idx) + 2)[1:-1] * max_half * np.sqrt(len(idx) / top)
    return y


def fig5():
    m = test_rows()
    rank = pd.read_csv(RES / "shap_ranking.csv").set_index("feature")["rank"]
    rows = [
        ("u1_std_7d", "넣은 신호: 사용량 분산", ss.RED),
        ("u1_mean_7d", "사용량 평균", ss.MUTED),
        ("u1_mean_14d", "사용량 평균", ss.MUTED),
        ("u1_std_14d", "넣은 신호: 사용량 분산", ss.RED),
        ("w7_cnt_7d", "넣은 spurious feature", ss.BLUE),
        ("w2_cnt_14d", "W2 건수", ss.MUTED),
        ("w3_slope_7d", "넣은 신호: W3 기울기", ss.RED),
        ("w3_cnt_7d", "넣은 신호: W3 건수", ss.RED),
    ]
    pos = [0, 1, 2, 3, 4, 5, 6, 7.35]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(ss.W, 5.4))
    ax.axvline(0, color=ss.MUTED, lw=1, zorder=1)
    for y, (name, _, color) in zip(pos, rows):
        d = m.iloc[rng.permutation(len(m))]
        x, val = d[f"{name}_shap"].to_numpy(), d[name]
        lo, hi = val.quantile([0.05, 0.95])
        shade = ((val - lo) / (hi - lo)).clip(0, 1)
        cmap = LinearSegmentedColormap.from_list("row", [PALE, color])
        ax.scatter(x, y + swarm(x, np.linspace(-7, 19, 261), 0.36), c=cmap(shade), s=7, lw=0, zorder=2)
    ax.axhline(6.68, color=ss.LIGHT, lw=1)
    ax.set_yticks(pos, [f"{rank[n]}위 {n}\n{desc}" for n, desc, _ in rows], linespacing=1.35)
    for label, (_, _, color) in zip(ax.get_yticklabels(), rows):
        label.set_color(color)
        label.set_fontweight("semibold" if color != ss.MUTED else "normal")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(7.85, -0.5)
    ax.set_xlim(-7, 19)
    ax.set_xticks([-5, 0, 5, 10, 15])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("SHAP 값 (0보다 크면 위험 점수를 올림)")
    ax.text(18.8, 2.0, "점 하나가 기기의 하루\n진한 점은 feature 값이 높은 행", color=ss.MUTED, ha="right", va="center")
    ax.text(11.2, 0, "흔들림이 크면 점수를 올림", color=ss.RED, weight="semibold", va="center")
    ax.text(-2.8, 4.0, "W7이 많으면\n점수를 내림", color=ss.BLUE, weight="semibold", ha="right", va="center")
    ss.save(fig, "fig5_shap_summary")


def fig6():
    m = test_rows().merge(pd.read_csv(DATA / "ground_truth.csv")[["device_id", "group"]], on="device_id")
    x = m["w7_cnt_7d"] + np.random.default_rng(0).uniform(-0.3, 0.3, len(m))
    y = m["w7_cnt_7d_shap"]
    high, pos = m["group"] == "confounder", m["target"] == 1
    fig, ax = plt.subplots(figsize=(ss.W, 3.9))
    ax.axhline(0, color=ss.MUTED, lw=1)
    ax.scatter(x[~high & ~pos], y[~high & ~pos], s=6, lw=0, color=ss.GRAY, alpha=0.5)
    ax.scatter(x[high], y[high], s=6, lw=0, color=ss.BLUE, alpha=0.5)
    ax.scatter(x[pos], y[pos], s=22, color=ss.RED, edgecolor="white", lw=0.5, zorder=3)
    cut = int((pos & (m["w7_cnt_7d"] >= 5)).sum())
    ax.text(6.2, 0.42, f"양성 {pos.sum()}행 (심각 이벤트 1~7일 전)", color=ss.RED, weight="semibold", va="center")
    ax.text(6.2, 0.17, f"이 중 {cut}행은 W7이 5건 이상", color=ss.RED, va="center")
    ax.text(41.5, -0.32, "W7 상시 높음 군", color=ss.BLUE, weight="semibold", ha="right", va="center")
    ax.text(0, -1.5, "나머지 기기", color=ss.MUTED, weight="semibold", va="center")
    ax.set_xlim(-1, 42)
    ax.set_ylim(-2.55, 0.8)
    ax.set_xticks([0, 5, 10, 20, 30, 40])
    ax.set_yticks([-2, -1, 0])
    ax.set_xlabel("최근 7일 W7 건수 (w7_cnt_7d)")
    ss.head(ax, unit="SHAP 값 (0보다 작으면 위험 점수를 내림)")
    ss.save(fig, "fig6_shap_w7")


def fig7():
    r = pd.read_csv(RES / "model_compare_repeat.csv").pivot(
        index=["seed", "test_start_day"], columns="variant", values="pr_auc"
    )
    diff = (r["no_handling"] - r["class_weight"]).rename("diff").reset_index()
    boot = pd.read_csv(RES / "device_bootstrap.csv").set_index("stat").loc["diff_no_handling_minus_class_weight"]
    first = (diff["seed"] == 42) & (diff["test_start_day"] == 150)
    seeds = sorted(diff["seed"].unique())
    y = diff["seed"].map({s: i + 1.5 for i, s in enumerate(seeds)})
    fig, ax = plt.subplots(figsize=(ss.W, 4.4))
    ax.axvline(0, color=ss.DARK, lw=1.1, zorder=1)
    mean = diff["diff"].mean()
    ax.plot([mean, mean], [0.5, len(seeds) + 1], color=ss.BLUE, lw=1.4, ls=(0, (3, 2)), zorder=1)
    ax.hlines(np.arange(len(seeds)) + 1.5, -0.085, 0.085, color=ss.LIGHT, lw=0.8, zorder=0)
    ax.scatter(diff["diff"][~first], y[~first], s=38, color=ss.BLUE, alpha=0.75, lw=0, zorder=3)
    ax.plot([boot["ci_lo"], boot["ci_hi"]], [0, 0], color=ss.RED, lw=3, alpha=0.35, solid_capstyle="round")
    ax.scatter([boot["point"], diff["diff"][first].iloc[0]], [0, 1.5], s=55, color=ss.RED, zorder=4)
    ax.text(boot["point"], -0.55, f"+{boot['point']:.3f}", color=ss.RED, weight="semibold", ha="center", va="center")
    ax.text(mean - 0.0015, 0.8, f"40회 평균 {mean:.3f}", color=ss.BLUE, weight="semibold", ha="right", va="center")
    ahead = int((diff["diff"] > 0).sum())
    ax.text(0.083, 11.35, f"처리 없음이 높음 {ahead}회", color=ss.DARK, ha="right")
    ax.text(-0.083, 11.35, f"class_weight가 높음 {len(diff) - ahead}회", color=ss.DARK, ha="left")
    ax.set_yticks(
        [0, *(np.arange(len(seeds)) + 1.5)], ["처음 표의 차이,\nbootstrap 95%", *[f"seed {s}" for s in seeds]]
    )
    ax.get_yticklabels()[0].set_color(ss.RED)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(11.8, -0.9)
    ax.set_xlim(-0.085, 0.085)
    ax.set_xticks([-0.08, -0.04, 0, 0.04, 0.08], ["-0.08", "-0.04", "0", "+0.04", "+0.08"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("PR-AUC 차이 (처리 없음 - class_weight)")
    ss.save(fig, "fig7_repeat_diff")


if __name__ == "__main__":
    ss.setup()
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        f()
