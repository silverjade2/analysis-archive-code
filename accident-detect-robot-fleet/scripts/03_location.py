"""같은 자리 반복: 같은 기기 0.5 m 안에서 3번 이상 난 알림, 반복 자리의 세 가지 형태와 크기"""

import numpy as np
import pandas as pd
from common import FAST_MIN, RAW_FROM, RES, SPOT_N, SPOT_R, STATION_R, TOP, load_alerts


def spots_of_device(xy):
    """알림마다 0.5 m 안 알림 수, 반복 알림을 자리로 묶은 번호 (-1 = 반복 아님)"""
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    near = d <= SPOT_R
    cnt = near.sum(1)
    spot = np.full(len(xy), -1)
    rep = np.nonzero(cnt >= SPOT_N)[0]
    k = 0
    for i in rep[np.argsort(-cnt[rep], kind="stable")]:
        if spot[i] >= 0:
            continue
        members = rep[near[i, rep] & (spot[rep] < 0)]
        spot[members] = k
        k += 1
    return cnt, spot


def spot_type(g):
    cx, cy = g["x"].mean(), g["y"].mean()
    if np.hypot(cx, cy) < STATION_R:
        return "스테이션 근처"
    return "스테이션 밖, 여러 날" if g["date"].nunique() >= 2 else "스테이션 밖, 하루"


def main():
    al = load_alerts().rename_axis("alert_id").reset_index()
    al = al[al["date"] >= RAW_FROM].reset_index(drop=True)
    al["near_n"] = 0
    al["spot"] = ""
    for serial, g in al.groupby("serial"):
        cnt, spot = spots_of_device(g[["x", "y"]].to_numpy())
        al.loc[g.index, "near_n"] = cnt
        al.loc[g.index, "spot"] = np.where(spot >= 0, [f"{serial}-{s}" for s in spot], "")
    al["repeat"] = al["spot"] != ""
    types = al[al["repeat"]].groupby("spot").apply(spot_type, include_groups=False)
    al["type"] = al["spot"].map(types).fillna("반복 아님")

    summary = pd.DataFrame(
        {
            "alerts": [len(al)],
            "devices": [al["serial"].nunique()],
            "repeat_alerts": [int(al["repeat"].sum())],
            "repeat_share": [round(al["repeat"].mean(), 3)],
            "spots": [len(types)],
            "spot_devices": [al.loc[al["repeat"], "serial"].nunique()],
        }
    )
    summary.to_csv(RES / "location_summary.csv", index=False)

    order = ["스테이션 근처", "스테이션 밖, 여러 날", "스테이션 밖, 하루", "반복 아님"]
    rows = []
    for t in order:
        s = al[al["type"] == t]
        sp = s[s["repeat"]].groupby("spot")
        rows.append(
            {
                "type": t,
                "spots": int(sp.ngroups),
                "alerts": len(s),
                "alert_share": round(len(s) / len(al), 3),
                "fast_share": round((s["recover_min"] < FAST_MIN).mean(), 3),
                "driving_share": round((s["state"] == "주행").mean(), 3),
                "lift_share": round((s["code"] == "들림").mean(), 3),
                "median_days": float(sp["date"].nunique().median()) if sp.ngroups else np.nan,
            }
        )
    tt = pd.DataFrame(rows)
    tt.to_csv(RES / "location_types.csv", index=False)

    # 자리 크기: 알림 수 상위 10% 자리가 어느 형태인지, 형태마다 가장 큰 자리
    rp = al[al["repeat"]]
    size = rp.groupby("spot").agg(
        alerts=("alert_id", "size"), days=("date", "nunique"), still=("state", lambda s: (s != "주행").mean())
    )
    size["type"] = types
    size = size.sort_values("alerts", ascending=False, kind="stable")
    top = size.head(int(np.ceil(TOP * len(size))))
    big = size.groupby("type").head(1).set_index("type")
    sz = pd.DataFrame(
        {
            "top_spots": top["type"].value_counts().reindex(order[:3], fill_value=0),
            "median_alerts": size.groupby("type")["alerts"].median().reindex(order[:3]),
            "max_alerts": big["alerts"].reindex(order[:3]),
            "max_days": big["days"].reindex(order[:3]),
            "max_still": big["still"].round(3).reindex(order[:3]),
        }
    ).rename_axis("type")
    sz["top_share"] = (sz["top_spots"] / len(top)).round(3)
    sz.to_csv(RES / "location_size.csv")

    # 그림용 예: 형태마다 알림이 가장 많은 자리를 가진 기기 하나
    ex = []
    for t in order[:3]:
        top = al[al["type"] == t].groupby("spot").size().sort_values(ascending=False, kind="stable").index[0]
        serial = top.rsplit("-", 1)[0]
        g = al[al["serial"] == serial][["serial", "date", "x", "y", "state", "recover_min", "type"]]
        ex.append(g.assign(example=t))
    pd.concat(ex).assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_csv(
        RES / "location_examples.csv", index=False
    )
    al[["alert_id", "serial", "date", "minute", "spot", "type"]].assign(
        date=lambda d: d["date"].dt.strftime("%Y-%m-%d")
    ).to_csv(RES / "location_alerts.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(summary.to_string(index=False))
    print(tt.to_string(index=False))
    print(sz.to_string())


if __name__ == "__main__":
    main()
