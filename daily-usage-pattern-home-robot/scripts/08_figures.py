"""그림 12장. 값은 outputs/results 의 CSV 에서 읽음. truth_* 열은 읽지 않음

CSV 에 없어 여기서 집계하는 것
- fig2 순간 기능의 쓴 날 평균 횟수 (feature_scale.csv 의 starts / device_days)
- fig10 기기의 날마다 주 패턴인지와 기기당 대상 날 수 (pattern_by_day.csv), 기기 25대씩 뽑아 그림
- fig13 기기의 날마다 첫 사용 시각 (events.csv.gz, 05 의 personal_hours 와 같은 조건), 기기 60대씩 뽑아 그림
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sitestyle as ss
from common import DATA, DAYS, FEAT, NAME, OCC, RES, SEED, relabel_schedule
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#8a9aa9", "#2f3e4c"])
SHORT = {"제자리 모드": "제자리", "이동 모드": "이동", "기본 스케줄": "스케줄", "음성 대화": "음성"}
MIN_DAYS = 5  # 05 와 같음


def pat_name():
    """패턴 번호에 글에서 부르는 이름 붙이기 (사용률 표 기준)"""
    r = pd.read_csv(RES / "pattern_feature_use.csv", index_col=0).drop(index="전체")
    out = {}
    for p, row in r.iterrows():
        if row["voice"] > 0.9 and row["schedule"] < 0.5:
            out[int(p)] = "음성 중심 패턴"
        elif row["schedule"] > 0.9:
            out[int(p)] = "종일 패턴"
        else:
            out[int(p)] = "저녁 패턴"
    return out


def heat(ax, m, vmax, labels, hours=True):
    """기능 x 시각. 기능마다 vmax 로 나눠 칠함. 최대 1% 미만 기능은 표본이 작아 흐리게"""
    norm = np.divide(m, vmax[:, None], out=np.zeros_like(m), where=vmax[:, None] > 0)
    norm = norm * np.where(vmax < 0.01, 0.3, 1.0)[:, None]
    ax.imshow(norm, aspect="auto", cmap=SEQ, vmin=0, vmax=1, extent=(0, 24, len(m), 0))
    ax.hlines(range(1, len(m)), 0, 24, color="white", lw=2)
    ax.set_yticks(np.arange(len(m)) + 0.5, labels)
    ax.set_xticks(range(0, 25, 3), [f"{h}시" for h in range(0, 25, 3)] if hours else [""] * 9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color("#d4d4d8")
        s.set_visible(True)


def col_head(ax, x, text):
    """heatmap 오른쪽 숫자 열의 이름. y축 뜻 (ss.head) 과 같은 높이"""
    ax.annotate(
        text,
        (x, 1),
        xytext=(0, 6),
        textcoords="offset points",
        xycoords=("data", "axes fraction"),
        ha="right",
        color=ss.MUTED,
        fontsize=10,
    )


def fig2():
    m = pd.read_csv(RES / "overall_hour_share.csv", index_col=0).reindex(FEAT).to_numpy()
    use = pd.read_csv(RES / "overall_use_rate.csv", index_col=0)["use_rate"]
    sc = pd.read_csv(RES / "feature_scale.csv").set_index("feature")
    fig, ax = plt.subplots(figsize=(ss.W, 3.9))
    heat(ax, m, m.max(1), [NAME[f] for f in FEAT])
    ss.head(ax, unit="시각별로 쓴 날의 비율 (기능마다 따로 칠함)")
    col_head(ax, 27.4, "쓴 날 비율")
    col_head(ax, 30.9, "쓴 날 평균")
    for i, f in enumerate(FEAT):
        r = sc.loc[f]
        amount = f"{r['occ_hours_per_used_day']:.1f}시간" if f in OCC else f"{r['starts'] / r['device_days']:.1f}회"
        ax.text(27.4, i + 0.5, "1% 미만" if use[f] < 0.01 else f"{use[f]:.0%}", ha="right", va="center")
        hot = f == "fixed"
        ax.text(
            30.9,
            i + 0.5,
            amount,
            ha="right",
            va="center",
            color=ss.RED if hot else ss.DARK,
            weight="bold" if hot else "normal",
        )
    fig.draw_without_rendering()  # 축 밖 숫자 열이 넓어 배치를 한 번 더 맞춤
    ss.save(fig, "fig2_overall_hour")


def fig3():
    v = pd.read_csv(RES / "feature_variance_share.csv").set_index("feature")
    top, mid = ["fixed", "voice"], ["patrol", "schedule", "autocall"]
    fig, ax = plt.subplots(figsize=(ss.W, 2.9))
    for y, col in [(1, "raw_share"), (0, "norm_share")]:
        left = 0.0
        parts = [(NAME[f], v.loc[f, col], ss.RED, "white") for f in top]
        parts += [(NAME[f].replace(" 모드", ""), v.loc[f, col], "#d4d4d8", ss.DARK) for f in mid]
        parts += [("", v[col].sum() - v.loc[top + mid, col].sum(), "#d4d4d8", ss.DARK)]
        for name, w, c, tc in parts:
            ax.barh(y, w, left=left, color=c, edgecolor="white", lw=1.5, height=0.5)
            if w >= 0.1:
                ax.text(left + w / 2, y, f"{name}\n{w:.0%}", ha="center", va="center", color=tc)
            left += w
        two = v.loc[top, col].sum()
        ax.plot([0.002, 0.002, two - 0.002, two - 0.002], [y + 0.29, y + 0.33, y + 0.33, y + 0.29], color=ss.RED, lw=1)
        ax.text(two / 2, y + 0.36, f"두 기능 {two:.0%}", ha="center", va="bottom", color=ss.RED, weight="bold")
        ax.text(1, y + 0.36, f"나머지 일곱 기능 {1 - two:.0%}", ha="right", va="bottom", color=ss.MUTED)
    ax.set_yticks([0, 1], ["정규화 뒤", "정규화 전"])
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.27, 1.52)
    ax.tick_params(length=0)
    ax.spines[["bottom", "left"]].set_visible(False)
    ss.save(fig, "fig3_variance_share")


def fig4():
    sw = pd.read_csv(RES / "k_sweep.csv").set_index("k")
    raw = pd.read_csv(RES / "k_sweep_raw.csv").set_index("k")
    k = int(pd.read_csv(RES / "k_choice.csv")["k"].iloc[0])
    fig, (a, b) = plt.subplots(1, 2, figsize=(ss.W, 3.1))
    top = sw["silhouette"].max()
    a.axhspan(top - 0.03, top, color=ss.LIGHT, lw=0)
    a.plot(raw.index, raw["silhouette"], color=ss.GRAY, marker="o", ms=4, lw=1.5, ls="--")
    a.plot(sw.index, sw["silhouette"], color=ss.BLUE, marker="o", ms=5, lw=2)
    a.plot([k], [sw.loc[k, "silhouette"]], color=ss.RED, marker="o", ms=9, zorder=5)
    a.text(k, 0.13, f"k={k} 선택\n{sw.loc[k, 'silhouette']:.3f}", color=ss.RED, weight="bold", ha="left", va="center")
    a.text(8, 0.375, "정규화 전", color=ss.MUTED, ha="right")
    a.text(8, 0.13, "정규화 뒤", color=ss.BLUE, weight="bold", ha="right", va="center")
    a.set_ylim(0, 0.42)
    ss.head(a, "silhouette", "회색 띠는 최대값에서 0.03 안")
    b.plot(sw.index, sw["inertia"] / 1000, color=ss.BLUE, marker="o", ms=5, lw=2)
    b.set_ylim(0, 26)
    for x, ha in [(sw.index[0], "left"), (sw.index[-1], "right")]:
        b.text(x, sw.loc[x, "inertia"] / 1000 - 1.4, f"{sw.loc[x, 'inertia'] / 1000:.1f}", ha=ha, va="top")
    ss.head(b, "inertia", "천 단위, 정규화 뒤")
    for ax in (a, b):
        ax.set_xticks(sw.index)
        ax.set_xlim(2.7, 8.4)
        ax.set_xlabel("k")
    ss.save(fig, "fig4_k_sweep")


def fig5():
    hs = pd.read_csv(RES / "pattern_hour_share.csv")
    use = pd.read_csv(RES / "pattern_feature_use.csv", index_col=0).drop(index="전체")
    use.index = use.index.astype(int)
    share = pd.read_csv(RES / "pattern_share.csv").set_index("pattern")
    names = pat_name()
    feats = [f for f in FEAT if use[f].max() >= 0.1]
    grids = {
        p: hs[hs["pattern"] == p]
        .pivot(index="feature", columns="hr", values="share")
        .reindex(index=feats, columns=range(24))
        .fillna(0)
        .to_numpy()
        for p in names
    }
    vmax = np.max(np.stack(list(grids.values())), axis=0).max(1)
    fig, axes = plt.subplots(len(names), 1, figsize=(ss.W, 5.6))
    for ax, p in zip(axes, names):
        heat(ax, grids[p], vmax, [NAME[f] for f in feats], hours=ax is axes[-1])
        ax.set_title(f"{names[p]}  (기기-일의 {share.loc[p, 'day_share']:.0%})")
        col_head(ax, 27.4, "쓴 날 비율")
        for i, f in enumerate(feats):
            # 다른 두 패턴보다 15%p 넘게 많이 쓴 기능만 강조
            hot = use.loc[p, f] - use[f].drop(p).max() > 0.15
            ax.text(
                27.4,
                i + 0.5,
                f"{use.loc[p, f]:.0%}",
                ha="right",
                va="center",
                color=ss.RED if hot else ss.DARK,
                weight="bold" if hot else "normal",
            )
    ss.save(fig, "fig5_pattern_heatmaps")


def fig7():
    st = pd.read_csv(RES / "seq_steps.csv", index_col=0)
    pr = pd.read_csv(RES / "seq_profile.csv", index_col=0)
    names = {"전체": "전체"} | {str(p): n for p, n in pat_name().items()}
    fig, axes = plt.subplots(len(names), 1, figsize=(ss.W, 4.8), sharex=True, sharey=True)
    x = st.index.to_numpy()
    for ax, (c, name) in zip(axes, names.items()):
        ax.bar(x, st[c], color=[ss.GRAY if v <= 4 else ss.BLUE for v in x], width=0.8)
        ax.axvline(4.5, color=ss.RED, lw=1.2, ls=(0, (4, 3)))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.text(-0.1, 0.17, name, ha="right", va="bottom", weight="semibold", color=ss.DARK, fontsize=11)
        ax.text(-0.1, 0.13, f"중앙값 {pr.loc[c, 'uses_median']:.0f}회", ha="right", va="top", color=ss.MUTED)
        ax.text(10.8, 0.17, f"{pr.loc[c, 'cut_by_trunc_share']:.1%}", va="bottom", color=ss.RED, weight="bold")
        ax.text(10.8, 0.13, "잘리는 날", va="top", color=ss.MUTED)
        ax.text(10, st.loc[10, c] + 0.015, f"{st.loc[10, c]:.0%}", ha="center", va="bottom", color=ss.MUTED)
    axes[0].text(4.7, 0.5, "앞 4개로 자르면 여기부터 잘림", color=ss.RED, va="center")
    axes[0].set_ylim(0, 0.58)
    axes[-1].set_xticks(x, [f"{v}회" if v < 10 else "10회 이상" for v in x])
    axes[-1].set_xlim(-1.9, 12)
    ss.save(fig, "fig7_daily_uses")


def fig8():
    q = pd.read_csv(RES / "seq_top.csv")
    names = pat_name()
    fill = {"스케줄": (ss.RED, "white"), "이동": (ss.BLUE, "white"), "음성": (ss.GRAY, ss.DARK)}
    n = 3  # 4, 5위는 1~6% 로 3위와 비슷한 모양이라 뺌
    fig, ax = plt.subplots(figsize=(ss.W, 4.3))
    y = 0.0
    for p in names:
        ax.text(0, y, names[p], weight="semibold", color=ss.DARK, fontsize=11.5, va="center")
        for r in q[q["pattern"] == p].head(n).itertuples():
            y += 1
            ax.text(0.95, y, f"{r.share:.1%}", ha="right", va="center", weight="bold" if r.share > 0.2 else "normal")
            x = 1.15
            steps = r.seq_text.split(" -> ")
            for i, s in enumerate(steps):
                name, _, times = s.partition(" ×")
                w = 1.45 if times else 1.0
                bg, fg = fill.get(SHORT[name], ("#e4e4e7", ss.DARK))
                ax.barh(y, w - 0.08, left=x, color=bg, height=0.74)
                ax.text(
                    x + w / 2 - 0.04,
                    y,
                    SHORT[name] + (f" ×{times}" if times else ""),
                    ha="center",
                    va="center",
                    color=fg,
                    fontsize=10,
                )
                x += w
        y += 1.35
    ax.set_xlim(0, 10.2)
    ax.set_ylim(y - 0.8, -0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ss.save(fig, "fig8_day_sequences")


def fig9():
    names = pat_name()
    p = next(k for k, v in names.items() if v == "저녁 패턴")
    t = pd.read_csv(RES / "seq_transitions.csv")
    t = t[t["pattern"] == p].iloc[::-1]
    fig, ax = plt.subplots(figsize=(ss.W, 2.8))
    back = t["to"] == NAME["fixed"]
    ax.barh(range(len(t)), t["share"], color=np.where(back, ss.RED, ss.GRAY), height=0.62)
    for y, v in enumerate(t["share"]):
        ax.text(v + 0.003, y, f"{v:.1%}", va="center")
    ax.set_yticks(range(len(t)), [f"{a} → {b}" for a, b in zip(t["from"], t["to"])])
    ax.text(
        t["share"].max(),
        1.5,
        f"제자리 모드로 돌아오는 세 경우\n합해서 {t.loc[back, 'share'].sum():.0%}",
        color=ss.RED,
        weight="bold",
        ha="right",
        va="center",
        linespacing=1.4,
    )
    ax.set_xlim(0, t["share"].max() * 1.12)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ss.save(fig, "fig9_transitions")


def main_pattern(k):
    """기기마다 가장 자주 속한 패턴 (04 와 같음)"""
    return k.groupby("serial")["pattern"].agg(lambda s: s.value_counts().sort_index().idxmax())


def fig10():
    k = pd.read_csv(RES / "pattern_by_day.csv", parse_dates=["dt"])
    s = pd.read_csv(RES / "pattern_share.csv").set_index("pattern")
    names, mp = pat_name(), main_pattern(k)
    days = k.groupby("serial").size().groupby(mp).mean()
    rng = np.random.default_rng(SEED)
    n = 25
    fig, axes = plt.subplots(1, len(names), figsize=(ss.W, 4.4))
    cmap = ListedColormap(["#f4f4f5", ss.BLUE, ss.RED])
    for ax, p in zip(axes, names):
        pick = rng.choice(mp.index[mp == p], n, replace=False)
        g = k[k["serial"].isin(pick)].assign(v=lambda d: np.where(d["pattern"] == p, 1, 2))
        g = g.pivot(index="serial", columns="dt", values="v").reindex(columns=DAYS).fillna(0)
        g = g.loc[(g == 1).sum(axis=1).sort_values(ascending=False, kind="stable").index]
        ax.pcolormesh(g.to_numpy(), cmap=cmap, vmin=0, vmax=2, edgecolor="white", lw=1.2)
        ax.invert_yaxis()
        ax.set_yticks([])
        ax.set_xticks([0.5, 9.5, 19.5], ["1일째", "10", "20"])
        ax.tick_params(length=0)
        ax.spines[["left", "bottom"]].set_visible(False)
        ss.head(
            ax,
            names[p] + " 기기",
            f"기기의 {s.loc[p, 'device_share']:.0%}, 기기당 {days[p]:.1f}일",
        )
        ax.set_xlabel(f"일관성 {s.loc[p, 'consistency']:.3f}", color=ss.DARK, weight="semibold")
    marks = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in (1, 2, 0)]
    fig.legend(marks, ["주 패턴인 날", "다른 패턴인 날", "기록이 1건 이하인 날"], loc="outside lower center", ncol=3)
    ss.save(fig, "fig10_device_days")


def fig11():
    sm = pd.read_csv(RES / "seq_similarity.csv").set_index("pattern")
    names = pat_name()
    fig, ax = plt.subplots(figsize=(ss.W, 2.6))
    y = np.arange(len(sm))[::-1]
    for yi, (p, r) in zip(y, sm.iterrows()):
        a, b = r["between_device"], r["within_device"]
        c = ss.RED if names[p] == "저녁 패턴" else ss.BLUE
        ax.plot([a, b], [yi, yi], color=c, lw=2.5, alpha=0.5, solid_capstyle="butt")
        ax.plot([a], [yi], "o", color="white", mec=c, mew=1.8, ms=9)
        ax.plot([b], [yi], "o", color=c, ms=10)
        ax.text(a - 0.02, yi, f"{a:.2f}", ha="right", va="center", color=ss.MUTED)
        ax.text(b + 0.02, yi, f"{b:.2f}", va="center", color=c, weight="bold")
    p0 = sm.iloc[0]
    ax.text(p0["between_device"], y[0] + 0.32, "다른 기기의 날과", ha="right", va="bottom", color=ss.MUTED)
    ax.text(p0["within_device"], y[0] + 0.32, "같은 기기의 날끼리", va="bottom", color=ss.RED, weight="bold")
    ax.set_yticks(y, [names[p] for p in sm.index])
    ax.set_ylim(-0.5, 2.8)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0\n겹침 없음", "0.5", "1\n전이가 모두 같음"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ss.save(fig, "fig11_sequence_similarity")


def fig13():
    ph = pd.read_csv(RES / "personal_hours.csv").set_index("feature")
    k = pd.read_csv(RES / "pattern_by_day.csv", parse_dates=["dt"])
    mp = main_pattern(k)
    e = pd.read_csv(DATA / "events.csv.gz", parse_dates=["dt", "start_ts"], usecols=lambda c: "truth" not in c)
    e = relabel_schedule(e).merge(k[k["pattern"] == k["serial"].map(mp)], on=["serial", "dt"])
    rng = np.random.default_rng(SEED)
    n = 60
    fig, axes = plt.subplots(1, 2, figsize=(ss.W, 4.0))
    for ax, f, c in [(axes[0], "voice", ss.RED), (axes[1], "patrol", ss.BLUE)]:
        t = e[e["feature"] == f].groupby(["serial", "dt"])["start_ts"].min()
        t = (t.dt.hour + t.dt.minute / 60).rename("h").reset_index()
        t = t[t.groupby("serial")["h"].transform("size") >= MIN_DAYS]
        assert t["serial"].nunique() == ph.loc[f, "devices"]  # 05 와 같은 기기인지
        med = t.groupby("serial")["h"].median()
        order = med.loc[rng.choice(med.index, n, replace=False)].sort_values().index
        t = t[t["serial"].isin(order)]
        y = t["serial"].map({s: i for i, s in enumerate(order)})
        ax.hlines(range(n), 0, 24, color="#f4f4f5", lw=1, zorder=0)
        ax.scatter(t["h"], y, s=9, color=c, alpha=0.55, lw=0, zorder=2)
        ax.set_ylim(n, -1)
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18], ["0시", "6시", "12시", "18시"])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        r = ph.loc[f]
        ss.head(ax, NAME[f], f"기기 안 {r['within_sd_h']:.1f}시간, 기기 사이 {r['between_sd_h']:.1f}시간")
    ss.save(fig, "fig13_personal_hours")


def fig14():
    s = pd.read_csv(RES / "eval_schedule_heuristic.csv").iloc[0]
    rows = [
        ("실제로 스케줄을 켠 기기", s["devices_truth_on"], ss.BLUE),
        ("한 번이라도 잡힌 기기", s["devices_any_schedule"], ss.RED),
        ("10일 이상 잡힌 기기", s["devices_schedule_half_days"], ss.GRAY),
    ]
    fig, ax = plt.subplots(figsize=(ss.W, 2.0))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    ax.plot([rows[0][1]] * 2, [-0.5, y[0] - 0.3], color=ss.DARK, lw=1.2, ls=(0, (4, 3)))
    for yi, (_, v, c) in zip(y, rows):
        tc = ss.DARK if c == ss.GRAY else "white"
        ax.text(v - 0.006, yi, f"{v:.1%}", ha="right", va="center", color=tc, weight="bold", fontsize=11)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 0.43)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ss.save(fig, "fig14_schedule_heuristic")


def fig15():
    ev = pd.read_csv(RES / "eval_summary.csv").set_index("what")["ari"]
    st = {"S2": "저녁", "S1": "종일", "S3": "음성 중심"}
    fig, axes = plt.subplots(1, 2, figsize=(ss.W, 2.9))
    for ax, f, name in [
        (axes[0], "eval_pattern_x_state", "정규화"),
        (axes[1], "eval_raw_pattern_x_state", "정규화 전"),
    ]:
        t = pd.read_csv(RES / f"{f}.csv", index_col=0)
        t.index = t.idxmax(axis=1)  # 패턴마다 가장 많은 상태로 이름 붙임
        m = t.loc[list(st), list(st)].to_numpy()
        ax.imshow(m, aspect="auto", cmap=SEQ, vmin=0, vmax=1.15)
        for (i, j), v in np.ndenumerate(m):
            txt = f"{v:.0%}" if v in (0, 1) else f"{v:.1%}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if v > 0.5 else ss.DARK, fontsize=11)
        ax.set_yticks(range(3), [f"{s} 패턴" for s in st.values()] if ax is axes[0] else [""] * 3)
        ax.set_xticks(range(3), list(st.values()))
        ax.set_xlabel("가상데이터에 넣은 하루 상태")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ss.head(ax, "정규화 뒤" if name == "정규화" else name, f"ARI {float(ev[f'기기-일 패턴 ({name})']):.3f}")
    ss.save(fig, "fig15_eval")


if __name__ == "__main__":
    ss.setup()
    plt.rcParams["text.color"] = ss.DARK
    for f in [fig2, fig3, fig4, fig5, fig7, fig8, fig9, fig10, fig11, fig13, fig14, fig15]:
        f()
