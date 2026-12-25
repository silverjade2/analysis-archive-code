"""위험 등급: 6월까지의 이력으로 7, 8월에 더 자주 넘어질 기기를 고른다

- 결과 전 확인: 등급 대상 규모, 이력 유무만으로 생기는 차이 (기준선의 높이)
- 단순 규칙 = 과거 사고율 (가동 1,000일당 사건). 모델 = 과거 사고율 + 설치 환경 정보의 Poisson GLM.
  등급은 6월 말에 만들어 7, 8월에 쓰므로, 모델은 두 달 앞 (4월까지 이력, 5, 6월 사고율) 으로 학습해 6월 말 기기에 적용.
  상위 10% 기기의 7, 8월 사고율로 비교
- 사후 확인: 7, 8월 사건이 가장 많은 한 대를 빼고 다시 비교
"""

import numpy as np
import pandas as pd
from common import (
    CUT,
    ENV,
    ENV_NAME,
    EVAL_END,
    MIN_HIST_DAYS,
    N_BOOT,
    RES,
    SEED,
    TOP,
    TRAIN_CUT,
    load_days,
    load_devices,
    per_1000,
    top_rate,
)
from sklearn.linear_model import PoissonRegressor


def build(dev, days, cut, end):
    hist = days[days["date"] < cut].groupby("serial")
    ev_win = days[(days["date"] >= cut) & (days["date"] < end)].groupby("serial")
    d = dev.set_index("serial").join(
        pd.DataFrame(
            {
                "h_days": hist.size(),
                "h_runs": hist["runs"].sum(),
                "h_ev": hist["event"].sum(),
                "h_drive": hist["drive_logs"].sum(),
                "e_days": ev_win.size(),
                "e_ev": ev_win["event"].sum(),
            }
        )
    )
    d[["h_days", "e_days"]] = d[["h_days", "e_days"]].fillna(0)
    steps = [
        (f"{cut.month}월 {cut.day}일 뒤 설치", d["install_date"] >= cut),
        (f"{(cut - pd.Timedelta(days=1)).month}월까지 가동 {MIN_HIST_DAYS}일 미만", d["h_days"] < MIN_HIST_DAYS),
        (f"{cut.month}, {cut.month + 1}월 가동 없음", d["e_days"] == 0),
    ]
    keep = pd.Series(True, index=d.index)
    rows = [{"step": "전체 기기", "devices": len(d)}]
    for name, drop in steps:
        rows.append({"step": name, "devices": -int((keep & drop).sum())})
        keep &= ~drop
    g = d[keep].copy()
    rows.append({"step": "등급 대상", "devices": len(g)})
    g["past_rate"] = per_1000(g["h_ev"], g["h_days"])
    g["drive_per_run"] = g["h_drive"] / g["h_runs"]
    return g, pd.DataFrame(rows)


def design(g, cols):
    x = g[cols].astype(float).copy()
    if "past_rate" in cols:
        x["past_rate"] = np.log1p(x["past_rate"])
    for c in ("area", "drive_per_run"):
        if c in cols:
            x[c] = np.log(x[c])
    return x


def fit(g, x):
    return PoissonRegressor(alpha=1e-4, max_iter=1000).fit(x, g["e_ev"] / g["e_days"], sample_weight=g["e_days"])


def without_top_device(g, rule, model, names, only_rule, only_model):
    """7, 8월 사건이 가장 많은 한 대를 뺀 비교

    상위 10%는 다음 순위로 다시 채움. only_* 는 한쪽에만 든 명단에서 그 기기만 빼고 채우지 않음
    """
    ev, dd = g["e_ev"].to_numpy(), g["e_days"].to_numpy()
    w = int(ev.argmax())
    keep = np.arange(len(g)) != w
    e, d, s = ev[keep], dd[keep], [rule[keep], model[keep]]
    n = len(e)
    mean = per_1000(e.sum(), d.sum())
    rng = np.random.default_rng(SEED)
    boot = np.zeros((N_BOOT, 2))
    for b in range(N_BOOT):
        i = rng.integers(0, n, n)
        boot[b] = [top_rate(x[i], e[i], d[i]) for x in s]
    rows = []
    for j, only in enumerate([only_rule, only_model]):
        only = only[only != w]
        rate = top_rate(s[j], e, d)
        diff = boot[:, j] - boot[:, 0]
        rows.append(
            {
                "score": names[j],
                "top_n": int(round(n * TOP)),
                "top_rate": rate,
                "x_mean": rate / mean,
                "diff_lo": np.quantile(diff, 0.025),
                "diff_hi": np.quantile(diff, 0.975),
                "only_devices": len(only),
                "only_events": int(ev[only].sum()),
                "only_rate": per_1000(ev[only].sum(), dd[only].sum()),
                "removed": g.index[w],
                "removed_events": int(ev[w]),
            }
        )
    return pd.DataFrame(rows).round(3)


def main():
    dev, days = load_devices(), load_days()
    g, steps = build(dev, days, CUT, EVAL_END)
    tr, _ = build(dev, days, TRAIN_CUT, CUT)
    train_row = {"step": "모델 학습 기기 (4월까지 이력, 5, 6월 사고율)", "devices": len(tr)}
    pd.concat([steps, pd.DataFrame([train_row])]).to_csv(RES / "grade_data.csv", index=False)
    ev, dd = g["e_ev"].to_numpy(), g["e_days"].to_numpy()
    mean = per_1000(ev.sum(), dd.sum())

    # 결과 전 확인: 이력 유무만으로도 차이가 크면 넘어야 할 기준선이 높다
    has = (g["h_ev"] > 0).to_numpy()
    pre = pd.DataFrame(
        {
            "group": ["6월까지 사건 있음", "6월까지 사건 없음", "전체"],
            "devices": [int(has.sum()), int((~has).sum()), len(g)],
            "eval_events": [int(ev[has].sum()), int(ev[~has].sum()), int(ev.sum())],
            "rate": [per_1000(ev[has].sum(), dd[has].sum()), per_1000(ev[~has].sum(), dd[~has].sum()), mean],
        }
    )
    pre["x_mean"] = pre["rate"] / mean
    pre.round(3).to_csv(RES / "grade_precheck.csv", index=False)

    # 모델: 학습 기간 값으로 표준화하고 학습, 같은 변환으로 6월 말 기기에 점수
    models = {}
    scores = {"과거 사고율 (단순 규칙)": g["past_rate"].to_numpy()}
    for name, cols in [("과거 사고율 + 설치 환경 모델", ["past_rate"] + ENV), ("설치 환경 정보만 모델", ENV)]:
        xt, xa = design(tr, cols), design(g, cols)
        mu, sd = xt.mean(), xt.std()
        models[name] = (fit(tr, ((xt - mu) / sd).to_numpy()), cols)
        scores[name] = models[name][0].predict(((xa - mu) / sd).to_numpy())
    names = list(scores)
    n = len(g)

    # 사건 포착 곡선: 점수 순으로 위에서부터 기기를 볼 때, 7, 8월 사건 중 그 기기들이 낸 몫
    cap = {"device_share": np.arange(1, n + 1) / n}
    for k in names:
        order = np.argsort(-scores[k], kind="stable")
        cap[k] = np.cumsum(ev[order]) / ev.sum()
    pd.DataFrame(cap).round(4).to_csv(RES / "grade_capture.csv", index=False)

    rng = np.random.default_rng(SEED)
    boot = np.zeros((N_BOOT, len(names)))
    for b in range(N_BOOT):
        i = rng.integers(0, n, n)
        boot[b] = [top_rate(scores[k][i], ev[i], dd[i]) for k in names]
    rows = []
    for j, k in enumerate(names):
        d = boot[:, j] - boot[:, 0]
        rows.append(
            {
                "score": k,
                "top_rate": round(top_rate(scores[k], ev, dd), 3),
                "x_mean": round(top_rate(scores[k], ev, dd) / mean, 3),
                "diff_lo": round(np.quantile(d, 0.025), 3),
                "diff_hi": round(np.quantile(d, 0.975), 3),
            }
        )
    comp = pd.DataFrame(rows)
    comp["mean_rate"] = round(mean, 3)
    comp.to_csv(RES / "grade_compare.csv", index=False)

    # 모델 상위 10% 로 바뀌어 들어온 기기와 빠진 기기
    k = int(round(n * TOP))
    top_rule = np.argsort(-scores[names[0]], kind="stable")[:k]
    top_model = np.argsort(-scores[names[1]], kind="stable")[:k]
    new = np.setdiff1d(top_model, top_rule)
    out = np.setdiff1d(top_rule, top_model)

    def side(i):
        return {
            "devices": len(i),
            "past_rate": round(per_1000(g["h_ev"].iloc[i].sum(), g["h_days"].iloc[i].sum()), 3),
            "thresholds": round(g["thresholds"].iloc[i].mean(), 2),
            "carpet": round(g["carpet"].iloc[i].mean(), 3),
            "eval_rate": round(per_1000(ev[i].sum(), dd[i].sum()), 3),
        }

    mix = pd.DataFrame([{"group": "모델에만 든 기기", **side(new)}, {"group": "규칙에만 든 기기", **side(out)}])
    mix["top_n"] = k
    mix["no_history_in_model_top"] = int((~has[top_model]).sum())
    mix.to_csv(RES / "grade_mix.csv", index=False)

    without = without_top_device(g, scores[names[0]], scores[names[1]], names[:2], out, new)
    without.to_csv(RES / "grade_without_top_device.csv", index=False)

    # 설치 환경의 몫: 학습한 모델 (5, 6월) 과, 7, 8월 결과로 다시 맞춘 모델 (사후 확인) 의 표준편차 1 당 배수
    m_tr, cols = models[names[1]]
    xa = design(g, cols)
    m_after = fit(g, ((xa - xa.mean()) / xa.std()).to_numpy())
    coef = pd.DataFrame(
        {
            "feature": ["과거 사고율"] + [ENV_NAME[c] for c in ENV],
            "per_sd_train": np.exp(m_tr.coef_).round(3),
            "per_sd_after": np.exp(m_after.coef_).round(3),
        }
    )
    coef.to_csv(RES / "grade_coef.csv", index=False)

    # 등급: 상 = 과거 사고율 상위 10%, 중 = 그 밖에 사건 있음, 하 = 사건 없음
    level = np.where(has, "중", "하").astype(object)
    level[top_rule] = "상"
    g["level"] = level
    g[["level"]].to_csv(RES / "grade_levels_by_device.csv")
    lv = g.groupby("level").agg(devices=("e_ev", "size"), eval_events=("e_ev", "sum"), eval_days=("e_days", "sum"))
    lv["rate"] = per_1000(lv["eval_events"], lv["eval_days"])
    lv["x_mean"] = lv["rate"] / mean
    lv["event_share"] = lv["eval_events"] / lv["eval_events"].sum()
    lv = lv.loc[["상", "중", "하"]].round(3)
    lv.to_csv(RES / "grade_levels.csv")
    print(steps.to_string(index=False))
    print(f"모델 학습 기기 {len(tr):,}대 ({TRAIN_CUT:%m-%d} 전 이력, 그 뒤 두 달 사고율)")
    print(pre.round(3).to_string(index=False))
    print(comp.to_string(index=False))
    print(mix.to_string(index=False))
    print(without.to_string(index=False))
    print(coef.to_string(index=False))
    print(lv.to_string())


if __name__ == "__main__":
    main()
