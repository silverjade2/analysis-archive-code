"""분 단위 경보: 로그가 찍힌 뒤 30분 안에 사건이 시작되는가

- 로그 하나가 경보 한 번. 주행 기록과 사고 코드는 분 단위 로그에 없음
- 사건 직전 30분에 코드가 있었던 비율 / 대조 분 직전 30분의 비율.
  대조는 같은 달 사건 없는 가동일의 켜진 시간대 안 무작위 분
- 단순 규칙 = 학습 기간에 그 코드 뒤 30분 안에 사건이 시작된 비율. 모델 = 코드 + 직전 30분 코드별 건수 + 시각
- 결과 전 기준: 모델과 단순 규칙의 차이 95% 구간 (기기 단위 부트스트랩) 하한이 PR-AUC, 상위 10% 정밀도 둘 다 0 초과
"""

import numpy as np
import pandas as pd
from common import (
    ALARM_MIN,
    BASELINE,
    CODE_NAME,
    KEY,
    MIN_RATIO,
    MIN_SUPPORT,
    MINUTE_CODES,
    RES,
    SEED,
    START,
    load_devices,
    load_minutes,
)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

TEST_START = pd.Timestamp("2025-09-01")
N_CTRL = 10  # 사건 하나당 대조 분
N_BOOT = 200


def count_before(keys, at, width):
    """정렬된 keys 중 [at - width, at) 에 드는 개수"""
    return np.searchsorted(keys, at, side="left") - np.searchsorted(keys, at - width, side="left")


def control_minutes(days, ev, rng):
    """사건마다 같은 달 사건 없는 가동일에서 켜진 시간대 안 무작위 분"""
    pool = days[(days["runs"] > 0) & (days["event"] == 0)].reset_index(drop=True)
    month = pool["date"].dt.to_period("M")
    need = pd.Series(ev["date"]).dt.to_period("M").value_counts() * N_CTRL
    pick = np.concatenate(
        [rng.choice(np.flatnonzero(month == m), k, replace=False) for m, k in need.sort_index().items()]
    )
    c = pool.iloc[pick]
    minute = c["op_start"].to_numpy() + rng.integers(0, c["op_min"].to_numpy())
    return c["serial"].to_numpy(), (c["date"] - START).dt.days.to_numpy() * 1440 + minute


def lift_table(logs, ev, ctrl_key):
    ev_key = ev["dev"].to_numpy() * KEY + ev["t"].to_numpy()
    rows = []
    for code in MINUTE_CODES:
        kc = np.sort(logs.loc[logs["code"] == code, "key"].to_numpy())
        a = count_before(kc, ev_key, ALARM_MIN) > 0
        b = count_before(kc, ctrl_key, ALARM_MIN) > 0
        rows.append((code, CODE_NAME[code], int(a.sum()), a.mean(), b.mean()))
    t = pd.DataFrame(rows, columns=["code", "name", "support", "event_share", "control_share"])
    t["lift"] = t["event_share"] / t["control_share"]
    t["baseline"] = t.loc[t["code"].isin(BASELINE), "lift"].mean()
    t["ratio"] = t["lift"] / t["baseline"]
    t["candidate"] = (t["support"] >= MIN_SUPPORT) & (t["ratio"] >= MIN_RATIO)
    return t


def burden(logs, ev, codes):
    """평가 기간에 코드 하나를 경보로 쓸 때: 하루 경보, 하루 사건, 맞은 비율, 사건 중 경보가 앞선 비율"""
    te = logs[logs["date"] >= TEST_START]
    ev_te = ev[ev["date"] >= TEST_START]
    n_days = te["date"].nunique()
    ev_key = ev_te["dev"].to_numpy() * KEY + ev_te["t"].to_numpy()
    rows = []
    for code in codes:
        a = te[te["code"] == code]
        kc = np.sort(a["key"].to_numpy())
        caught = count_before(kc, ev_key, ALARM_MIN) > 0
        hits = a[a["y"] == 1]
        rows.append(
            (
                code,
                CODE_NAME[code],
                len(a) / n_days,
                len(ev_te) / n_days,
                a["y"].mean(),
                caught.mean(),
                (hits["lag"] <= 5).mean(),
            )
        )
    return pd.DataFrame(
        rows,
        columns=["code", "name", "alarms_per_day", "events_per_day", "precision", "recall", "hit_lag_1_5"],
    )


def top_precision(y, s, frac=0.1):
    """점수 상위 frac 의 정밀도. 경계에 같은 점수가 몰리면 (단순 규칙) 그 묶음의 정밀도로 나눠 채움"""
    k = max(1, int(round(len(s) * frac)))
    v, inv = np.unique(-s, return_inverse=True)
    n = np.bincount(inv, minlength=len(v))
    pos = np.bincount(inv, weights=y, minlength=len(v))
    before = np.cumsum(n) - n
    take = np.clip(k - before, 0, n)
    return float((pos * take / n).sum() / k)


def features(logs, days):
    keys = {c: np.sort(logs.loc[logs["code"] == c, "key"].to_numpy()) for c in MINUTE_CODES}
    at = logs["key"].to_numpy()
    X = {f"is_{c}": (logs["code"] == c).to_numpy().astype(float) for c in MINUTE_CODES}
    # 직전 30분 같은 기기 로그 (같은 분은 뺌)
    for c in MINUTE_CODES:
        X[f"prev30_{c}"] = count_before(keys[c], at, ALARM_MIN).astype(float)
    op = logs.merge(days[["serial", "date", "op_start"]], on=["serial", "date"], how="left")["op_start"]
    X["hour"] = (logs["minute"] // 60).to_numpy().astype(float)
    X["on_for"] = (logs["minute"] - op).to_numpy().astype(float)
    return pd.DataFrame(X)


def main():
    rng = np.random.default_rng(SEED + 8)
    logs, ev, days = load_minutes()
    logs["key"] = logs["dev"].to_numpy() * KEY + logs["t"].to_numpy()
    logs = logs.sort_values("key", kind="stable", ignore_index=True)
    print(f"분 단위 로그 {len(logs):,}, 사건 {len(ev):,}, 30분 안 사건이 오는 로그 {logs['y'].mean():.4f}")

    serial_idx = pd.Series(np.arange(len(load_devices())), index=load_devices()["serial"])
    c_serial, c_t = control_minutes(days, ev, rng)
    ctrl_key = np.sort(serial_idx[c_serial].to_numpy() * KEY + c_t)
    lt = lift_table(logs, ev, ctrl_key)
    RES.mkdir(parents=True, exist_ok=True)
    lt.round(4).to_csv(RES / "alarm_lift.csv", index=False)
    print(lt.round(3).to_string(index=False))

    shown = lt.loc[lt["candidate"], "code"].tolist()
    shown += lt.loc[lt["code"].isin(BASELINE), "code"].tolist()
    bt = burden(logs, ev, shown)
    bt.round(4).to_csv(RES / "alarm_burden.csv", index=False)
    print(bt.round(4).to_string(index=False))

    X = features(logs, days)
    y = logs["y"].to_numpy()
    te = (logs["date"] >= TEST_START).to_numpy()
    tr = ~te
    rule_rate = logs[tr].groupby("code")["y"].mean()
    score = {"단일 코드 규칙 (코드별 적중 비율)": logs.loc[te, "code"].map(rule_rate).fillna(0).to_numpy()}
    logit = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(max_iter=3000))
    score["로지스틱 회귀"] = logit.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    hgb = HistGradientBoostingClassifier(
        early_stopping=False, random_state=SEED, max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=500
    )
    score["HistGradientBoosting"] = hgb.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]

    yt, dev = y[te], logs.loc[te, "dev"].to_numpy()
    devs = np.unique(dev)
    pos_of = {d: np.flatnonzero(dev == d) for d in devs}
    boots = []
    for _ in range(N_BOOT):
        pick = np.concatenate([pos_of[d] for d in rng.choice(devs, len(devs), replace=True)])
        row = {}
        for k, s in score.items():
            row[k] = average_precision_score(yt[pick], s[pick])
            row[k + " top10"] = top_precision(yt[pick], s[pick])
        boots.append(row)
    b = pd.DataFrame(boots)
    rule = "단일 코드 규칙 (코드별 적중 비율)"
    rows = []
    for k, s in score.items():
        d = b[k] - b[rule]
        d10 = b[k + " top10"] - b[rule + " top10"]
        rows.append(
            (
                k,
                average_precision_score(yt, s),
                b[k].quantile(0.025),
                b[k].quantile(0.975),
                top_precision(yt, s),
                d.quantile(0.025),
                d.quantile(0.975),
                d10.quantile(0.025),
                d10.quantile(0.975),
            )
        )
    res = pd.DataFrame(
        rows,
        columns=[
            "model",
            "pr_auc",
            "pr_auc_lo",
            "pr_auc_hi",
            "p_top10",
            "diff_lo",
            "diff_hi",
            "diff10_lo",
            "diff10_hi",
        ],
    )
    res["x_base"] = res["pr_auc"] / yt.mean()
    res["passes"] = (res["diff_lo"] > 0) & (res["diff10_lo"] > 0)
    res.round(4).to_csv(RES / "alarm_model.csv", index=False)
    pd.DataFrame(
        {
            "split": ["학습", "평가"],
            "logs": [int(tr.sum()), int(te.sum())],
            "positives": [int(y[tr].sum()), int(y[te].sum())],
            "base_rate": [round(y[tr].mean(), 4), round(yt.mean(), 4)],
            "events": [int((ev["date"] < TEST_START).sum()), int((ev["date"] >= TEST_START).sum())],
            "features": [X.shape[1], X.shape[1]],
        }
    ).to_csv(RES / "alarm_data.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
