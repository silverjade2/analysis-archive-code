"""알림 유형 분류: 직전 60분 가동 알림이 A 인지를 알림 때 아는 정보로 고를 수 있나

- 비교 기준: 시각대와 요일만 쓴 로지스틱 회귀
- 모델: 여기에 코드, 상태, 스테이션 거리, 같은 기기 직전 30분 알림 수, 지난 30일 알림 수,
  지난 30일 같은 자리 (0.5 m) 알림 수, 설치 경과일, 감지 기준 버전을 더함 (결과 전에 정함)
- 마지막 감지 기준 변경 전 알림으로 학습하고, 그 뒤 알림에 적용 (만든 모델은 앞으로 올 알림에 쓰므로)
- 적용 기간 기기 단위 부트스트랩 200번. PR-AUC 와 상위 10% 정밀도 차이 하한이 둘 다 0 초과면 통과
"""

import numpy as np
import pandas as pd
from common import (
    FALL,
    HOUR_BINS,
    N_BOOT,
    RES,
    SEED,
    SPOT_R,
    abs_minute,
    label_a,
    load_alerts,
    load_devices,
    load_operation,
    load_settings,
    top_precision,
)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def history(al):
    """같은 기기: 직전 30분 알림 수, 지난 30일 알림 수, 지난 30일 0.5 m 안 알림 수"""
    t = abs_minute(al)
    pre30 = np.zeros(len(al))
    past = np.zeros(len(al))
    same = np.zeros(len(al))
    for _, g in al.groupby("serial"):
        i = g.index.to_numpy()
        tt = t[i]
        xy = g[["x", "y"]].to_numpy()
        pre30[i] = np.searchsorted(tt, tt, side="left") - np.searchsorted(tt, tt - 30, side="left")
        lo = np.searchsorted(tt, tt - 30 * 1440, side="left")
        hi = np.searchsorted(tt, tt, side="left")
        past[i] = hi - lo
        for k in range(len(i)):
            if hi[k] > lo[k]:
                d = np.hypot(*(xy[lo[k] : hi[k]] - xy[k]).T)
                same[i[k]] = (d <= SPOT_R).sum()
    return pre30, past, same


def features(al, dev, st):
    hour = pd.cut(al["minute"] // 60, HOUR_BINS, right=False, labels=False)
    time = pd.concat(
        [
            pd.get_dummies(hour, prefix="h", dtype=float),
            pd.get_dummies(al["date"].dt.day_of_week, prefix="wd", dtype=float),
        ],
        axis=1,
    )
    pre30, past, same = history(al)
    inst = dev.set_index("serial").loc[al["serial"], "install_date"].to_numpy()
    sens = st[st["item"].str.startswith("넘어짐 감지")]
    other = pd.DataFrame(
        {
            "code_fall": (al["code"] == FALL).astype(float),
            "driving": (al["state"] == "주행").astype(float),
            "log_station_dist": np.log1p(np.hypot(al["x"], al["y"])),
            "pre30": pre30,
            "past30": np.log1p(past),
            "same_spot30": np.log1p(same),
            "log_age": np.log1p((al["date"].to_numpy() - inst) / np.timedelta64(1, "D")),
            "version": np.searchsorted(sens["date"].to_numpy(), al["date"].to_numpy(), side="right") + 1.0,
        },
        index=al.index,
    )
    return time, other


def main():
    rng = np.random.default_rng(SEED)
    al = load_alerts().rename_axis("alert_id").reset_index()
    pre, a = label_a(al, load_operation())
    al["a"] = a
    al = al[pre].reset_index(drop=True)
    st = load_settings()
    time, other = features(al, load_devices(), st)
    split = st.loc[st["item"].str.startswith("넘어짐 감지"), "date"].max()
    test = (al["date"] >= split).to_numpy()
    y = al["a"].to_numpy().astype(int)

    hgb = lambda: HistGradientBoostingClassifier(  # noqa: E731
        max_depth=4, min_samples_leaf=50, learning_rate=0.05, max_iter=200, random_state=SEED
    )
    logit = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))  # noqa: E731
    X_all = pd.concat([time, other], axis=1).to_numpy()
    sets = {
        "시각대 + 요일 (비교 기준)": (logit, time.to_numpy()),
        "로지스틱 회귀 (전체 feature)": (logit, X_all),
        "HistGradientBoosting (전체 feature)": (hgb, X_all),
        "HistGradientBoosting (시각대, 요일 뺌)": (hgb, other.to_numpy()),
    }
    scores = {k: m().fit(X[~test], y[~test]).predict_proba(X[test])[:, 1] for k, (m, X) in sets.items()}

    names = list(scores)
    yt = y[test]
    dev_rows = pd.Series(np.arange(len(yt))).groupby(al.loc[test, "serial"].to_numpy()).apply(np.array).to_numpy()
    boot = {k: [] for k in names}
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(dev_rows), len(dev_rows))
        i = np.concatenate(dev_rows[pick])
        for k in names:
            boot[k].append((average_precision_score(yt[i], scores[k][i]), top_precision(scores[k][i], yt[i])))
    base = np.array(boot[names[0]])
    rows = []
    for k in names:
        d = np.array(boot[k]) - base
        rows.append(
            {
                "model": k,
                "pr_auc": round(average_precision_score(yt, scores[k]), 4),
                "p_top10": round(top_precision(scores[k], yt), 4),
                "diff_lo": round(np.quantile(d[:, 0], 0.025), 4),
                "diff_hi": round(np.quantile(d[:, 0], 0.975), 4),
                "diff10_lo": round(np.quantile(d[:, 1], 0.025), 4),
                "diff10_hi": round(np.quantile(d[:, 1], 0.975), 4),
            }
        )
    res = pd.DataFrame(rows)
    res["passes"] = (res["diff_lo"] > 0) & (res["diff10_lo"] > 0)
    res.loc[0, "passes"] = False
    res.to_csv(RES / "alert_type_model.csv", index=False)

    by_hour = al.assign(hour=al["minute"] // 60).groupby("hour")["a"].agg(alerts="size", a_share="mean").round(3)
    by_hour.to_csv(RES / "alert_type_by_hour.csv")
    pd.DataFrame(
        {
            "alerts_pre_op": [len(al)],
            "a": [int(y.sum())],
            "a_share": [round(y.mean(), 4)],
            "devices": [al["serial"].nunique()],
            "features_time": [time.shape[1]],
            "features_all": [X_all.shape[1]],
            "split": [split.strftime("%Y-%m-%d")],
            "train_alerts": [int((~test).sum())],
            "train_a": [int(y[~test].sum())],
            "test_alerts": [int(test.sum())],
            "test_a": [int(yt.sum())],
            "test_a_share": [round(yt.mean(), 4)],
            "test_devices": [len(dev_rows)],
        }
    ).to_csv(RES / "alert_type_data.csv", index=False)
    out = al[["alert_id", "serial", "date", "minute", "a"]].assign(
        date=lambda d: d["date"].dt.strftime("%Y-%m-%d"), test=test
    )
    for i, k in enumerate(names):
        out.loc[test, f"score{i}"] = scores[k].round(4)
    out.to_csv(RES / "alert_type_scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(f"직전 60분 가동 알림 {len(al):,}, A {y.mean():.3f}, 적용 {split:%Y-%m-%d} 뒤 {test.sum():,}건")
    print(res.to_string(index=False))
    print(by_hour.T.to_string())


if __name__ == "__main__":
    main()
