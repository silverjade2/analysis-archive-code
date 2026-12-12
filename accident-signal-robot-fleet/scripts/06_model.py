"""모델 feasibility 점검: 기기-일마다 다음 7일 안 A, B 사건이 시작되는가

- 그날까지 정보만 씀. 사건 당일과 사건 뒤 K 구간은 학습, 평가에서 뺌 (기저 가동일과 같음)
- 시간 기준 분할. 비교 기준은 단일 코드 규칙, 이력만 쓴 모델, 에러 feature 를 뺀 모델
- 구간은 기기 단위 부트스트랩
"""

import numpy as np
import pandas as pd
from common import BASELINE, CODE_NAME, DAYS, DRIVE_CODES, END, RES, SCAN, SEED, Panel
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

HORIZON = 7
TEST_START = pd.Timestamp("2025-09-01")
VALID_START = pd.Timestamp("2025-07-01")  # HistGradientBoosting 설정은 학습 기간 안 마지막 두 달로 고름
HGB_GRID = {
    "잎 15개, 잎 최소 200": dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200),
    "깊이 3, 잎 최소 500": dict(max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=500),
}
N_CAND = 10
N_BOOT = 200


def trailing(a, n):
    """t 를 포함한 직전 n일 합"""
    c = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1)
    t = np.arange(a.shape[1])
    return c[:, t + 1] - c[:, np.clip(t + 1 - n, 0, None)]


def history(p):
    n, t = p.event.shape
    last = np.full(n, -10_000)
    since = np.zeros((n, t))
    cum = np.cumsum(p.event, axis=1) - p.event
    for d in range(t):
        since[:, d] = np.minimum(d - last, 400)
        last = np.where(p.event[:, d], d, last)
    ev = p.event.astype(int)
    prev90 = trailing(ev, 91) - ev
    return {"hist_events_90d": prev90, "hist_events_cum": cum, "hist_days_since": since, "hist_install_age": p.age}


def next_event(p):
    n, t = p.event.shape
    nxt = np.full((n, t), 10_000)
    cur = np.full(n, 10_000)
    for d in range(t - 1, -1, -1):
        nxt[:, d] = cur
        cur = np.where(p.event[:, d], d, cur)
    return nxt


def build(p, cand):
    feats, group = {}, {}
    for code in cand:
        x = (p.cnt[code]).astype(int)
        for n in (1, 3, 7):
            feats[f"err_{code}_{n}d"] = trailing(x, n)
            group[f"err_{code}_{n}d"] = "에러"
    other = [c for c in SCAN if c not in cand and c not in DRIVE_CODES]
    feats["err_other_7d"] = trailing(sum(p.cnt[c] for c in other), 7)
    group["err_other_7d"] = "에러"
    drive = sum(p.cnt[c] for c in DRIVE_CODES)
    act = {
        "act_drive_1d": drive,
        "act_drive_3d": trailing(drive, 3),
        "act_drive_7d": trailing(drive, 7),
        "act_on_7d": trailing(p.on.astype(int), 7),
        "act_runs_1d": p.runs,
        "act_runs_3d": trailing(p.runs, 3),
        "act_runs_7d": trailing(p.runs, 7),
    }
    for k, v in act.items():
        feats[k], group[k] = v, "활동"
    for k, v in history(p).items():
        feats[k], group[k] = v, "이력"
    return feats, group


def scores_at(y, s, frac):
    k = max(1, int(round(len(s) * frac)))
    top = np.argsort(-s, kind="stable")[:k]
    return y[top].mean(), top


def logit():
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(max_iter=3000))


def hgb(cfg):
    return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **HGB_GRID[cfg])


def main():
    p = Panel()
    lift = pd.read_csv(RES / "lift.csv")
    s7 = lift[(lift["denom"] == "달력일") & (lift["window"] == 7) & ~lift["code"].isin(DRIVE_CODES)]
    cand = s7.sort_values("support", ascending=False)["code"].head(N_CAND).tolist()
    # 단일 코드 규칙: 후보가 없어 support 30 이상 중 달력일 배수 1위 코드의 7일 건수를 점수로 (활동량 baseline 은 뺌)
    pool = s7[(s7["support"] >= 30) & ~s7["code"].isin(BASELINE)]
    rule_code = pool.sort_values("lift", ascending=False)["code"].iloc[0]

    feats, group = build(p, cand)
    names = list(feats)
    nxt = next_event(p)
    t_idx = np.arange(len(DAYS))[None, :]
    last_ok = (END - pd.Timedelta(days=HORIZON + 1) - DAYS[0]).days
    keep = p.base() & (t_idx <= last_ok)
    r, c = np.nonzero(keep)
    X = np.column_stack([feats[k][r, c] for k in names]).astype(float)
    gap = nxt[r, c] - c
    y = ((gap >= 1) & (gap <= HORIZON)).astype(int)
    ev_id = np.where(y == 1, r * 10_000 + nxt[r, c], -1)
    test = DAYS[c] >= TEST_START
    tr, te = ~test, test
    print(f"학습 {tr.sum():,} (양성 {y[tr].sum():,}), 평가 {te.sum():,} (양성 {y[te].sum():,}), feature {len(names)}")

    col = {k: i for i, k in enumerate(names)}
    fit_, val_ = tr & (DAYS[c] < VALID_START), tr & (DAYS[c] >= VALID_START)
    val = {
        g: average_precision_score(y[val_], hgb(g).fit(X[fit_], y[fit_]).predict_proba(X[val_])[:, 1]) for g in HGB_GRID
    }
    cfg = max(val, key=val.get)
    print(f"HistGradientBoosting 설정: {cfg} (검증 PR-AUC {val})")
    sets = {
        "전체": names,
        "에러 뺀 모델": [k for k in names if group[k] != "에러"],
        "활동 뺀 모델": [k for k in names if group[k] != "활동"],
        "이력 뺀 모델": [k for k in names if group[k] != "이력"],
    }
    score = {}
    for label, cols in sets.items():
        idx = [col[k] for k in cols]
        score[f"로지스틱 회귀 {label}"] = logit().fit(X[tr][:, idx], y[tr]).predict_proba(X[te][:, idx])[:, 1]
    for label, cols in sets.items():
        idx = [col[k] for k in cols]
        score[f"HistGradientBoosting {label}"] = hgb(cfg).fit(X[tr][:, idx], y[tr]).predict_proba(X[te][:, idx])[:, 1]
    hist_idx = [col[k] for k in names if group[k] == "이력"]
    m = logit().fit(X[tr][:, hist_idx], y[tr])
    score["이력만 (로지스틱 회귀)"] = m.predict_proba(X[te][:, hist_idx])[:, 1]
    rule = X[te][:, col[f"err_{rule_code}_7d"]]
    score[f"단일 코드 규칙 ({CODE_NAME[rule_code]})"] = rule + 1e-6 * X[te][:, col["act_runs_7d"]]
    # 고르지 않은 설정도 에러 뺀 비교를 남김 (설정 선택이 결론을 바꾸는지 보려고)
    by_cfg = {}
    for g in HGB_GRID:
        for label in ["전체", "에러 뺀 모델"]:
            idx = [col[k] for k in sets[label]]
            by_cfg[g, label] = hgb(g).fit(X[tr][:, idx], y[tr]).predict_proba(X[te][:, idx])[:, 1]

    yt, dev, evt = y[te], r[te], ev_id[te]
    base = yt.mean()
    n_ev = len(np.unique(evt[evt >= 0]))
    rng = np.random.default_rng(SEED + 6)
    devs = np.unique(dev)
    pos_of = {d: np.flatnonzero(dev == d) for d in devs}
    boots, cfg_boots = [], []
    for _ in range(N_BOOT):
        pick = np.concatenate([pos_of[d] for d in rng.choice(devs, len(devs), replace=True)])
        boots.append({k: average_precision_score(yt[pick], s[pick]) for k, s in score.items()})
        cfg_boots.append({k: average_precision_score(yt[pick], s[pick]) for k, s in by_cfg.items()})
    b = pd.DataFrame(boots)
    cb = pd.DataFrame(cfg_boots)
    err = {g: cb[(g, "전체")] - cb[(g, "에러 뺀 모델")] for g in HGB_GRID}
    pd.DataFrame(
        {
            "config": list(val),
            "valid_pr_auc": list(val.values()),
            "chosen": [g == cfg for g in val],
            "err_diff_lo": [err[g].quantile(0.025) for g in val],
            "err_diff_hi": [err[g].quantile(0.975) for g in val],
        }
    ).round(4).to_csv(RES / "model_hgb_config.csv", index=False)

    rows = []
    for k, s in score.items():
        ap = average_precision_score(yt, s)
        p1, _ = scores_at(yt, s, 0.01)
        p5, top5 = scores_at(yt, s, 0.05)
        cap = len(np.unique(evt[top5][evt[top5] >= 0])) / n_ev
        rows.append((k, ap, b[k].quantile(0.025), b[k].quantile(0.975), ap / base, p1, p5, cap))
    res = pd.DataFrame(
        rows, columns=["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "x_base", "p_at_1", "p_at_5", "event_capture_5"]
    )
    res.round(4).to_csv(RES / "model_preview.csv", index=False)
    _, top5 = scores_at(yt, score["로지스틱 회귀 전체"], 0.05)
    pd.DataFrame(
        {"serial": p.serials[dev[top5]], "date": DAYS[c[te][top5]].strftime("%Y-%m-%d"), "label": yt[top5]}
    ).to_csv(RES / "model_top5.csv", index=False)

    rule_name = f"단일 코드 규칙 ({CODE_NAME[rule_code]})"
    pairs = []
    for fam in ["로지스틱 회귀", "HistGradientBoosting"]:
        full = f"{fam} 전체"
        for other in [
            rule_name,
            "이력만 (로지스틱 회귀)",
            f"{fam} 에러 뺀 모델",
            f"{fam} 활동 뺀 모델",
            f"{fam} 이력 뺀 모델",
        ]:
            d = b[full] - b[other]
            pairs.append((full, other, d.mean(), d.quantile(0.025), d.quantile(0.975)))
    diff = pd.DataFrame(pairs, columns=["model", "compared_to", "diff_mean", "diff_lo", "diff_hi"])
    diff["lo_above_0"] = diff["diff_lo"] > 0
    diff.round(4).to_csv(RES / "model_diff.csv", index=False)
    pd.DataFrame(
        {
            "split": ["학습", "평가"],
            "rows": [int(tr.sum()), int(te.sum())],
            "positives": [int(y[tr].sum()), int(y[te].sum())],
            "base_rate": [round(y[tr].mean(), 4), round(base, 4)],
            "events": [None, n_ev],
            "features": [len(names), len(names)],
            "rule_code": [rule_code, rule_code],
        }
    ).to_csv(RES / "model_data.csv", index=False)
    print(res.round(4).to_string(index=False))
    print(diff.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
