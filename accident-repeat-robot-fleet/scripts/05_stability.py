"""기간 안정성 (평가 두 달을 7구간으로) 과 등급 밖 신규 설치 기기의 설치 30일 안 사고율"""

import numpy as np
import pandas as pd
from common import CUT, EARLY_DAYS, EVAL_END, N_PERIODS, RES, load_days, load_devices, per_1000


def main():
    dev = load_devices().set_index("serial")
    days = load_days()
    lv = pd.read_csv(RES / "grade_levels_by_device.csv", index_col="serial")["level"]
    ev_days = days[(days["date"] >= CUT) & (days["date"] < EVAL_END)].copy()
    edges = pd.date_range(CUT, EVAL_END, periods=N_PERIODS + 1).normalize()
    ev_days["period"] = np.searchsorted(edges[1:-1], ev_days["date"], side="right") + 1
    graded = ev_days[ev_days["serial"].isin(lv.index)].copy()
    graded["level"] = lv.loc[graded["serial"]].to_numpy()
    t = graded.groupby(["period", "level"]).agg(events=("event", "sum"), days=("event", "size")).reset_index()
    t["rate"] = per_1000(t["events"], t["days"])
    w = t.pivot(index="period", columns="level", values="rate")[["상", "중", "하"]]
    tot = graded.groupby("period").agg(events=("event", "sum"), days=("event", "size"))
    w["전체"] = per_1000(tot["events"], tot["days"])
    w["x_top"] = w["상"] / w["전체"]
    w["order_holds"] = (w["상"] > w["중"]) & (w["중"] > w["하"])
    w["start"] = edges[:-1].strftime("%m-%d")
    w["events"] = tot["events"]
    w.round(3).to_csv(RES / "stability.csv")
    print(w.round(2).to_string())

    # 등급 밖: 설치 30일 안 사고율 (전체 기간, 전체 기기) 과 7, 8월 신규 설치
    inst = dev.loc[days["serial"], "install_date"].to_numpy()
    age = (days["date"].to_numpy() - inst) / np.timedelta64(1, "D")
    early = age < EARLY_DAYS
    rows = [
        {
            "group": f"설치 {EARLY_DAYS}일 안 (전체 기간)",
            "events": int(days["event"][early].sum()),
            "days": int(early.sum()),
        },
        {
            "group": f"설치 {EARLY_DAYS}일 뒤 (전체 기간)",
            "events": int(days["event"][~early].sum()),
            "days": int((~early).sum()),
        },
    ]
    new = ev_days[~ev_days["serial"].isin(lv.index)]
    rows.append({"group": "7, 8월 등급 밖 기기", "events": int(new["event"].sum()), "days": len(new)})
    rows.append({"group": "7, 8월 등급 대상", "events": int(graded["event"].sum()), "days": len(graded)})
    r = pd.DataFrame(rows)
    r["rate"] = per_1000(r["events"], r["days"])
    allrate = per_1000(days["event"].sum(), len(days))
    r["x_all"] = r["rate"] / allrate
    r["devices"] = [np.nan, np.nan, new["serial"].nunique(), graded["serial"].nunique()]
    r.round(3).to_csv(RES / "outside_grade.csv", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
