"""설정 변경 앞뒤: 코드별 알림 비율, 1분 안 정상 복귀 비중, A 판정 비율"""

import numpy as np
import pandas as pd
from common import (
    CHANGE_WIN,
    FALL,
    FAST_MIN,
    LIFT,
    RES,
    label_a,
    load_alerts,
    load_days,
    load_operation,
    load_settings,
    per_1000,
    recovery_bucket,
)


def window(al, days, lo, hi):
    a = al[(al["date"] >= lo) & (al["date"] < hi)]
    n = int(((days["date"] >= lo) & (days["date"] < hi)).sum())
    return a, n


def main():
    al = load_alerts()
    days = load_days()
    st = load_settings()
    _, al["a"] = label_a(al, load_operation())
    RES.mkdir(parents=True, exist_ok=True)

    # 주별 코드별 비율 (가동 1,000일당)
    al["week"] = al["date"] - pd.to_timedelta(al["date"].dt.day_of_week, unit="D")
    days["week"] = days["date"] - pd.to_timedelta(days["date"].dt.day_of_week, unit="D")
    wk = al.pivot_table(index="week", columns="code", values="serial", aggfunc="size", fill_value=0)
    wk["A"] = al.groupby("week")["a"].sum()
    wk["days"] = days.groupby("week").size()
    for c in [FALL, LIFT, "A"]:
        wk[c] = per_1000(wk[c], wk["days"]).round(2)
    wk.reset_index().assign(week=lambda d: d["week"].dt.strftime("%Y-%m-%d")).to_csv(
        RES / "weekly_rate.csv", index=False
    )

    # 변경마다 앞뒤 28일
    rows = []
    for _, s in st.iterrows():
        d = s["date"]
        b, nb = window(al, days, d - pd.Timedelta(days=CHANGE_WIN), d)
        f, nf = window(al, days, d, d + pd.Timedelta(days=CHANGE_WIN))
        row = {"date": d.strftime("%Y-%m-%d"), "item": s["item"], "before": s["before"], "after": s["after"]}
        for c in [FALL, LIFT]:
            row[f"{c}_before"] = round(per_1000((b["code"] == c).sum(), nb), 2)
            row[f"{c}_after"] = round(per_1000((f["code"] == c).sum(), nf), 2)
            row[f"{c}_ratio"] = round(row[f"{c}_after"] / row[f"{c}_before"], 2)
        bf, ff = b[b["code"] == FALL], f[f["code"] == FALL]
        row["fast_before"] = round((bf["recover_min"] < FAST_MIN).mean(), 3)
        row["fast_after"] = round((ff["recover_min"] < FAST_MIN).mean(), 3)
        row["A_before"] = round(per_1000(b["a"].sum(), nb), 2)
        row["A_after"] = round(per_1000(f["a"].sum(), nf), 2)
        row["A_ratio"] = round(row["A_after"] / row["A_before"], 2)
        rows.append(row)
    eff = pd.DataFrame(rows)
    eff.to_csv(RES / "change_effect.csv", index=False)

    # 넘어짐 알림이 가장 크게 바뀐 변경: 정상 복귀 구간별로 무엇이 늘었나
    big = eff.loc[eff[f"{FALL}_ratio"].idxmax()]
    d = pd.Timestamp(big["date"])
    out = []
    for name, lo, hi in [
        ("before", d - pd.Timedelta(days=CHANGE_WIN), d),
        ("after", d, d + pd.Timedelta(days=CHANGE_WIN)),
    ]:
        a, n = window(al, days, lo, hi)
        n_a = int(a["a"].sum())  # A 판정은 두 코드 모두
        a = a[a["code"] == FALL]
        cnt = pd.Series(recovery_bucket(a["recover_min"].to_numpy())).value_counts()
        for k, v in cnt.items():
            out.append({"period": name, "bucket": k, "alerts": int(v), "per_1000": round(per_1000(v, n), 2)})
        out.append({"period": name, "bucket": "A 판정", "alerts": n_a, "per_1000": round(per_1000(n_a, n), 2)})
    bk = pd.DataFrame(out).pivot(index="bucket", columns="period", values=["alerts", "per_1000"])
    bk.columns = [f"{a}_{b}" for a, b in bk.columns]
    bk["increase"] = bk["alerts_after"] - bk["alerts_before"]
    tot = bk.loc[["1분 안", "1 ~ 5분", "5분 넘게"], "increase"].sum()
    bk["increase_share"] = np.where(bk.index == "A 판정", np.nan, (bk["increase"] / tot).round(3))
    bk = bk.loc[["1분 안", "1 ~ 5분", "5분 넘게", "A 판정"]]
    bk.to_csv(RES / "change_buckets.csv")
    print(eff.to_string(index=False))
    print(f"가장 큰 변경 {big['date']}, 넘어짐 알림 {big[f'{FALL}_ratio']}배")
    print(bk.to_string())


if __name__ == "__main__":
    main()
