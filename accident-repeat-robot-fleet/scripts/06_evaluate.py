"""ground truth 평가 (truth_* 는 여기서만 읽음): 등급, 반복 기기, 첫 사건 기기가 무엇을 골랐나"""

import pandas as pd
from common import DAYS, RECUR_DAYS, RES, load_devices, load_events
from sklearn.metrics import average_precision_score


def main():
    dev = load_devices().set_index("serial")
    dev["truth_risk"] = dev["truth_frailty"] * dev["truth_hard"]
    ev = load_events().sort_values(["serial", "date"])
    lv = pd.read_csv(RES / "grade_levels_by_device.csv", index_col="serial")["level"]
    grp = pd.read_csv(RES / "device_groups.csv", index_col="serial")["group"]
    nxt = ev.groupby("serial")["date"].shift(-1)
    f = ev.assign(next_date=nxt).groupby("serial").head(1)
    f = f[f["date"] <= DAYS[-1] - pd.Timedelta(days=RECUR_DAYS)]

    rows = []
    for name, idx in [
        ("등급 상", lv.index[lv == "상"]),
        ("등급 중", lv.index[lv == "중"]),
        ("등급 하", lv.index[lv == "하"]),
        ("반복 기기", grp.index[grp == "반복 기기"]),
        ("그 밖 사건 기기", grp.index[grp == "그 밖 사건 기기"]),
        ("첫 사건 뒤 90일을 볼 수 있는 기기", f["serial"].to_numpy()),
        ("기기 전체", dev.index),
    ]:
        sub = dev.loc[idx]
        rows.append(
            {
                "group": name,
                "devices": len(sub),
                "frailty_median": sub["truth_frailty"].median(),
                "hard_median": sub["truth_hard"].median(),
                "risk_median": sub["truth_risk"].median(),
            }
        )
    t = pd.DataFrame(rows).round(3)
    t.to_csv(RES / "eval_groups.csv", index=False)
    print(t.to_string(index=False))

    # 첫 사건 기기: 기기 위험을 알았다면 90일 재발을 얼마나 가를 수 있었나 (상한)
    gap = (f["next_date"] - f["date"]).dt.days
    y = ((gap >= 1) & (gap <= RECUR_DAYS)).astype(int).to_numpy()
    s = dev.loc[f["serial"]]
    oracle = (s["truth_risk"] * s["truth_usage"] * s["truth_on_p"]).to_numpy()
    model = pd.read_csv(RES / "first_event_model.csv").set_index("model")["pr_auc"]
    o = pd.DataFrame(
        {
            "score": ["기기 위험을 아는 점수 (truth)", "로지스틱 회귀", "단순 규칙 (유형 + 설치 30일 안)"],
            "pr_auc": [
                round(average_precision_score(y, oracle), 4),
                model["로지스틱 회귀"],
                model["단순 규칙 (유형 + 설치 30일 안)"],
            ],
        }
    )
    o["base_rate"] = round(y.mean(), 4)
    o.to_csv(RES / "eval_first_event.csv", index=False)
    print(o.to_string(index=False))


if __name__ == "__main__":
    main()
