"""ground truth 평가: 넣어 둔 전조 (M1), 모델이 고른 기기의 취약성, 주행 난이도, 분 단위 경보가 맞힌 로그"""

import numpy as np
import pandas as pd
from common import DATA, DAYS, RES, Panel, load_minutes, window_days


def main():
    p = Panel()
    dev = pd.read_csv(DATA / "devices.csv")
    truth = pd.read_csv(DATA / "events_truth.csv", parse_dates=["date"])
    idx = {s: i for i, s in enumerate(p.serials)}
    truth["row"] = truth["serial"].map(idx)
    truth["col"] = (truth["date"] - DAYS[0]).dt.days
    anchors = p.anchors()
    truth["anchor"] = anchors[truth["row"], truth["col"]]

    ar, ac = np.nonzero(anchors)
    wr, wc, wa = window_days(p, ar, ac, 7)
    hit = np.unique(wa[p.cnt["M1"][wr, wc] > 0])
    planted = set(zip(truth.loc[truth["truth_precursor"] == 1, "row"], truth.loc[truth["truth_precursor"] == 1, "col"]))
    from_planted = sum((ar[i], ac[i]) in planted for i in hit)
    pre = pd.DataFrame(
        {
            "events": [len(truth)],
            "planted_events": [int(truth["truth_precursor"].sum())],
            "planted_share": [round(truth["truth_precursor"].mean(), 4)],
            "planted_anchors": [int((truth["truth_precursor"] == 1)[truth["anchor"]].sum())],
            "anchors_with_m1": [len(hit)],
            "anchors_with_m1_planted": [from_planted],
        }
    )
    pre.to_csv(RES / "eval_precursor.csv", index=False)

    top = pd.read_csv(RES / "model_top5.csv", parse_dates=["date"])
    data = pd.read_csv(RES / "model_data.csv")
    f = dev.set_index("serial")
    test_dev = np.unique(np.nonzero(p.base()[:, DAYS >= pd.Timestamp("2025-09-01")])[0])
    rows = []
    for col in ["truth_frailty", "truth_hard", "truth_usage"]:
        rows.append(
            (
                col,
                round(f.loc[top["serial"], col].median(), 3),
                round(f.iloc[test_dev][col].median(), 3),
            )
        )
    sel = pd.DataFrame(rows, columns=["truth", "top5_median", "test_devices_median"])
    sel["top5_rows"] = len(top)
    sel["test_rows"] = int(data.loc[data["split"] == "평가", "rows"].iloc[0])
    sel.to_csv(RES / "eval_selection.csv", index=False)

    # 분 단위 경보: 30분 안에 사건이 온 로그 중 사건 직전 동반 기록으로 넣은 것
    logs, _, _ = load_minutes()
    near = logs.groupby("code").agg(
        logs=("y", "size"),
        hits=("y", "sum"),
        planted=("truth_near", "sum"),
        hits_planted=("truth_near", lambda x: int((x * logs.loc[x.index, "y"]).sum())),
    )
    near = near[near["planted"] > 0].reset_index()
    near["hits_planted_share"] = (near["hits_planted"] / near["hits"]).round(4)
    near.to_csv(RES / "eval_alarm.csv", index=False)
    print(pre.to_string(index=False))
    print(sel.to_string(index=False))
    print(near.to_string(index=False))


if __name__ == "__main__":
    main()
