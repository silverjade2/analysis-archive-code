"""첫 사건 기기의 90일 안 재발: 첫 사건 때 아는 정보로 재발할 기기를 더 고를 수 있나

단순 규칙 (사건 유형 + 설치 30일 안) 대비 PR-AUC 와 상위 10% 정밀도 차이의 하한이 둘 다 0 을 넘어야 통과
"""

import numpy as np
import pandas as pd
from common import (
    CODES,
    DAYS,
    EARLY_DAYS,
    N_BOOT,
    RECUR_DAYS,
    RES,
    SEED,
    load_days,
    load_devices,
    load_event_logs,
    load_events,
    top_precision,
)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HOUR_BINS = [0, 9, 12, 15, 18, 24]


def first_events(ev, dev):
    ev = ev.sort_values(["serial", "date"])
    nxt = ev.groupby("serial")["date"].shift(-1)
    f = ev.assign(next_date=nxt).groupby("serial").head(1).copy()
    f = f[f["date"] <= DAYS[-1] - pd.Timedelta(days=RECUR_DAYS)]
    gap = (f["next_date"] - f["date"]).dt.days
    f["y"] = ((gap >= 1) & (gap <= RECUR_DAYS)).astype(int)
    inst = dev.set_index("serial").loc[f["serial"], "install_date"].to_numpy()
    f["age"] = (f["date"].to_numpy() - inst) / np.timedelta64(1, "D")
    f["early"] = (f["age"] < EARLY_DAYS).astype(int)
    f["type_b"] = (f["type"] == "B").astype(int)
    return f.reset_index(drop=True)


def features(f, logs):
    lg = logs.merge(f[["serial"]].assign(date=f["date"].dt.strftime("%Y-%m-%d")), on=["serial", "date"])
    flags = pd.crosstab(lg["serial"], lg["code"]).reindex(index=f["serial"], columns=CODES).fillna(0).clip(0, 1)
    hour = pd.get_dummies(pd.cut(f["minute"] // 60, HOUR_BINS, right=False), prefix="h").astype(float)
    wd = pd.get_dummies(f["date"].dt.day_of_week, prefix="wd").astype(float)
    X = pd.concat(
        [
            f[["type_b", "early"]].reset_index(drop=True),
            np.log1p(f["age"]).rename("log_age").reset_index(drop=True),
            hour.reset_index(drop=True),
            wd.reset_index(drop=True),
            flags.add_prefix("pre30_").reset_index(drop=True),
        ],
        axis=1,
    )
    return X


def cv_scores(model, X, y):
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def base_rate_match(f, days, rng):
    """첫 사건 날 가동했고 그때까지 사건이 없던 기기 하나씩: 다음 90일 안 사건 비율"""
    first_ev = days[days["event"] == 1].groupby("serial")["date"].min()
    out = []
    for d, g in f.groupby("date"):
        pool = days.loc[days["date"] == d, "serial"]
        pool = pool[~pool.isin(first_ev[first_ev <= d].index)].to_numpy()
        pick = pool[rng.integers(0, len(pool), len(g))]
        gap = (first_ev.reindex(pick) - d).dt.days
        out.append(((gap >= 1) & (gap <= RECUR_DAYS)).to_numpy())
    return float(np.concatenate(out).mean())


def main():
    dev = load_devices()
    ev = load_events()
    f = first_events(ev, dev)
    X = features(f, load_event_logs())
    y = f["y"].to_numpy()
    rng = np.random.default_rng(SEED)

    cells = f.groupby(["type", "early"])["y"].agg(["size", "mean"]).reset_index()
    cells.columns = ["type", "early", "first_events", "recur_rate"]
    cells.round(4).to_csv(RES / "first_event_cells.csv", index=False)

    match = base_rate_match(f, load_days(), rng)
    pd.DataFrame(
        {
            "first_events": [len(f)],
            "recur": [int(y.sum())],
            "recur_rate": [round(y.mean(), 4)],
            "matched_new_event_rate": [round(match, 4)],
            "features": [X.shape[1]],
        }
    ).to_csv(RES / "first_event_data.csv", index=False)

    rule_cols = ["type_b", "early"]
    scores = {
        "단순 규칙 (유형 + 설치 30일 안)": cv_scores(
            lambda: LogisticRegression(max_iter=1000), X[rule_cols].to_numpy(), y
        ),
        "로지스틱 회귀": cv_scores(
            lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X.to_numpy(), y
        ),
        "HistGradientBoosting": cv_scores(
            lambda: HistGradientBoostingClassifier(
                max_depth=3, min_samples_leaf=40, learning_rate=0.05, max_iter=150, random_state=SEED
            ),
            X.to_numpy(),
            y,
        ),
    }
    names = list(scores)
    n = len(y)
    boot = {k: [] for k in names}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        for k in names:
            boot[k].append((average_precision_score(y[i], scores[k][i]), top_precision(scores[k][i], y[i])))
    rule = np.array(boot[names[0]])
    rows = []
    for k in names:
        b = np.array(boot[k])
        d = b - rule
        rows.append(
            {
                "model": k,
                "pr_auc": round(average_precision_score(y, scores[k]), 4),
                "p_top10": round(top_precision(scores[k], y), 4),
                "diff_lo": round(np.quantile(d[:, 0], 0.025), 4),
                "diff_hi": round(np.quantile(d[:, 0], 0.975), 4),
                "diff10_lo": round(np.quantile(d[:, 1], 0.025), 4),
                "diff10_hi": round(np.quantile(d[:, 1], 0.975), 4),
            }
        )
    res = pd.DataFrame(rows)
    res["passes"] = (res["diff_lo"] > 0) & (res["diff10_lo"] > 0)
    res.loc[0, "passes"] = False
    res.to_csv(RES / "first_event_model.csv", index=False)
    print(f"첫 사건 {len(f):,}, 90일 안 재발 {y.mean():.3f}, 같은 날 사건 없던 기기 {match:.3f}")
    print(cells.round(3).to_string(index=False))
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
