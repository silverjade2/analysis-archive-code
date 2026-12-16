"""반복 기기 집중: 30일 안 사건 3건 이상인 때가 있던 기기에 사건, 상담이 얼마나 몰리나"""

import numpy as np
import pandas as pd
from common import CONSULT_DAYS, REPEAT_N, REPEAT_WIN, RES, load_consults, load_devices, load_events


def repeat_devices(ev):
    out = set()
    for serial, g in ev.groupby("serial"):
        t = g["date"].to_numpy()
        n_in = np.searchsorted(t, t + np.timedelta64(REPEAT_WIN, "D"), side="left") - np.arange(len(t))
        if (n_in >= REPEAT_N).any():
            out.add(serial)
    return out


def link_consults(con, ev):
    """상담마다 같은 기기의 0 ~ 7일 전 사건이 있으면 사건 상담"""
    e = ev[["serial", "date"]].rename(columns={"date": "ev_date"}).sort_values("ev_date")
    c = con[["serial", "date"]].sort_values("date", kind="stable").reset_index()
    m = pd.merge_asof(c, e, left_on="date", right_on="ev_date", by="serial", direction="backward")
    return (m["date"] - m["ev_date"]).dt.days.le(CONSULT_DAYS).set_axis(m["index"]).reindex(con.index)


def main():
    dev = load_devices()
    ev = load_events().sort_values(["serial", "date"])
    con = load_consults()
    rep = repeat_devices(ev)
    ev_dev = set(ev["serial"])
    group = pd.Series("사건 없는 기기", index=dev["serial"])
    group[group.index.isin(ev_dev)] = "그 밖 사건 기기"
    group[group.index.isin(rep)] = "반복 기기"
    con["linked"] = link_consults(con, ev)
    con["group"] = group.loc[con["serial"]].to_numpy()
    ev["group"] = group.loc[ev["serial"]].to_numpy()

    rows = []
    for g in ["반복 기기", "그 밖 사건 기기", "사건 없는 기기"]:
        rows.append(
            {
                "group": g,
                "devices": int((group == g).sum()),
                "events": int((ev["group"] == g).sum()),
                "consults": int((con["group"] == g).sum()),
                "consults_linked": int(((con["group"] == g) & con["linked"]).sum()),
            }
        )
    t = pd.DataFrame(rows)
    ev_devices = t.loc[t["group"] != "사건 없는 기기", "devices"].sum()
    t["device_share"] = np.where(t["group"] != "사건 없는 기기", t["devices"] / ev_devices, np.nan)
    t["event_share"] = t["events"] / t["events"].sum()
    t["consult_share"] = t["consults"] / t["consults"].sum()
    t["consults_per_event"] = t["consults"] / t["events"].replace(0, np.nan)
    t = t.round(4)
    t.to_csv(RES / "concentration.csv", index=False)
    pd.DataFrame(
        {
            "devices": [len(dev)],
            "event_devices": [ev_devices],
            "events": [len(ev)],
            "repeat_events": [len(ev) - ev_devices],
            "repeat_event_share": [round((len(ev) - ev_devices) / len(ev), 4)],
            "consults": [len(con)],
        }
    ).to_csv(RES / "events_summary.csv", index=False)
    group.rename("group").rename_axis("serial").to_csv(RES / "device_groups.csv")
    print(t.to_string(index=False))

    # 상담이 가장 많은 15대
    top = con.groupby("serial").size().sort_values(ascending=False, kind="stable").head(15)
    top15 = pd.DataFrame({"top_n": [15], "repeat_in_top": [int(top.index.isin(rep).sum())]})
    top15.to_csv(RES / "concentration_top15.csv", index=False)

    # 상담 접수 방식이 바뀐 날 전후: 사건 1건당 상담
    cut = pd.Timestamp("2025-06-09")
    pol = []
    for name, ce, ee in [
        ("6월 9일 전", con["date"] < cut, ev["date"] < cut),
        ("6월 9일부터", con["date"] >= cut, ev["date"] >= cut),
    ]:
        pol.append({"period": name, "events": int(ee.sum()), "consults": int((ce & con["linked"]).sum())})
    pol = pd.DataFrame(pol)
    pol["linked_per_event"] = (pol["consults"] / pol["events"]).round(4)
    pol.to_csv(RES / "consult_policy.csv", index=False)
    print(pol.to_string(index=False))
    print(f"상담 많은 15대 중 반복 기기 {top15['repeat_in_top'].iloc[0]}")


if __name__ == "__main__":
    main()
