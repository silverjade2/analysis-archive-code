"""ground truth 평가: 알림마다 실제로 무엇이었나 (truth_kind). 분석 단계에서는 이 열을 읽지 않음"""

import numpy as np
import pandas as pd
from common import (
    CHANGE_WIN,
    DATA,
    FALL,
    HOUR_BINS,
    RES,
    SPOT_R,
    TOP,
    load_alerts,
    load_settings,
    recovery_bucket,
)

KINDS = ["넘어짐", "기울어짐", "도킹 오감지", "사람 조작", "센서 오류"]


def mix(s, by):
    t = pd.crosstab(s[by], s["truth_kind"]).reindex(columns=KINDS, fill_value=0)
    out = t.div(t.sum(axis=1), axis=0).round(3)
    out["alerts"] = t.sum(axis=1)
    return out


def main():
    al = load_alerts().rename_axis("alert_id").reset_index()

    # 정상 복귀 구간별 실제 종류
    al["bucket"] = recovery_bucket(al["recover_min"].to_numpy())
    mix(al, "bucket").to_csv(RES / "eval_recovery_truth.csv")

    # 가장 큰 감지 기준 변경 앞뒤: 넘어짐 코드 알림의 실제 종류와 늘어난 몫
    eff = pd.read_csv(RES / "change_effect.csv")
    d = pd.Timestamp(eff.loc[eff[f"{FALL}_ratio"].idxmax(), "date"])
    w = pd.Timedelta(days=CHANGE_WIN)
    fa = al[al["code"] == FALL]
    b = fa[(fa["date"] >= d - w) & (fa["date"] < d)]["truth_kind"].value_counts()
    f = fa[(fa["date"] >= d) & (fa["date"] < d + w)]["truth_kind"].value_counts()
    ch = pd.DataFrame({"before": b, "after": f}).reindex(KINDS).fillna(0).astype(int)
    ch["increase"] = ch["after"] - ch["before"]
    ch["increase_share"] = (ch["increase"] / ch["increase"].sum()).round(3)
    ch.to_csv(RES / "eval_change_truth.csv")
    # 같은 변경 앞뒤를 정상 복귀 구간별로: 구간마다 늘어난 건수의 실제 종류
    win = fa[(fa["date"] >= d - w) & (fa["date"] < d + w)]
    inc = pd.crosstab([win["bucket"], win["date"] >= d], win["truth_kind"]).reindex(columns=KINDS, fill_value=0)
    inc = inc.xs(True, level=1) - inc.xs(False, level=1)
    inc.reindex(["1분 안", "1 ~ 5분", "5분 넘게"]).to_csv(RES / "eval_change_bucket_truth.csv")

    # 같은 자리 반복 형태별 실제 종류, 스테이션 밖 여러 날 자리가 실제 위험 자리와 겹치는 비율
    loc = pd.read_csv(RES / "location_alerts.csv.gz")
    loc = loc.merge(al[["alert_id", "x", "y", "truth_kind"]], on="alert_id")
    mix(loc, "type").to_csv(RES / "eval_location_truth.csv")
    sp = pd.read_csv(DATA / "spots_truth.csv")
    multi = loc[loc["type"] == "스테이션 밖, 여러 날"].groupby(["spot", "serial"])[["x", "y"]].mean().reset_index()
    m = multi.merge(sp, on="serial", how="left", suffixes=("", "_t"))
    m["hit"] = np.hypot(m["x"] - m["x_t"], m["y"] - m["y_t"]) <= SPOT_R
    hit = m.groupby("spot")["hit"].any()
    pd.DataFrame({"spots": [len(hit)], "on_true_spot": [int(hit.sum())], "share": [round(hit.mean(), 3)]}).to_csv(
        RES / "eval_spot_truth.csv", index=False
    )

    # A 판정: 실제 넘어짐 비중 (시각대별), 실제 넘어짐 중 A 로 잡힌 비율, 모델 상위 10% 의 실제 넘어짐
    sc = pd.read_csv(RES / "alert_type_scores.csv.gz").merge(al[["alert_id", "truth_kind"]], on="alert_id")
    sc["fall"] = sc["truth_kind"] == "넘어짐"
    sc["hour_bin"] = pd.cut(
        sc["minute"] // 60, HOUR_BINS, right=False, labels=[f"{a}~{b}시" for a, b in zip(HOUR_BINS, HOUR_BINS[1:])]
    )
    a = sc[sc["a"]]
    by = a.groupby("hour_bin", observed=True)["fall"].agg(a_alerts="size", fall_share="mean").round(3)
    by.index = by.index.astype(str)
    by.loc["전체"] = [len(a), round(a["fall"].mean(), 3)]
    by.to_csv(RES / "eval_a_truth.csv")
    # A 판정의 실제 종류를 정상 복귀 구간별로 (건수)
    ak = a.merge(al[["alert_id", "bucket"]], on="alert_id")
    pd.crosstab(ak["truth_kind"], ak["bucket"]).reindex(index=KINDS, columns=["1분 안", "1 ~ 5분", "5분 넘게"]).fillna(
        0
    ).astype(int).to_csv(RES / "eval_a_kind.csv")
    names = pd.read_csv(RES / "alert_type_model.csv")["model"].tolist()
    rows = [
        {"group": "직전 60분 가동 알림 전체", "alerts": len(sc), "fall_share": round(sc["fall"].mean(), 3)},
        {"group": "A 판정", "alerts": len(a), "fall_share": round(a["fall"].mean(), 3)},
    ]
    te = sc[sc["test"]]
    rows.append({"group": "적용 기간 알림", "alerts": len(te), "fall_share": round(te["fall"].mean(), 3)})
    for i, k in enumerate(names):
        top = te.nlargest(int(round(TOP * len(te))), f"score{i}", keep="first")
        rows.append({"group": f"상위 10%: {k}", "alerts": len(top), "fall_share": round(top["fall"].mean(), 3)})
    rows.append(
        {
            "group": "실제 넘어짐 중 A 판정",
            "alerts": int(sc["fall"].sum()),
            "fall_share": round(sc.loc[sc["fall"], "a"].mean(), 3),
        }
    )
    pd.DataFrame(rows).to_csv(RES / "eval_model_truth.csv", index=False)

    # 설정 이력에 없는 것: 변경마다 실제로 움직인 알림 종류 (앞뒤 28일, 건수)
    st = load_settings()
    out = []
    for _, s in st.iterrows():
        d = s["date"]
        b = al[(al["date"] >= d - w) & (al["date"] < d)]["truth_kind"].value_counts()
        f = al[(al["date"] >= d) & (al["date"] < d + w)]["truth_kind"].value_counts()
        row = {"date": d.strftime("%Y-%m-%d"), "item": s["item"]}
        for k in KINDS:
            row[k] = round(f.get(k, 0) / max(b.get(k, 0), 1), 2)
        out.append(row)
    pd.DataFrame(out).to_csv(RES / "eval_settings_truth.csv", index=False)

    for name in ["eval_recovery_truth", "eval_change_truth", "eval_location_truth", "eval_a_truth"]:
        print(name)
        print(pd.read_csv(RES / f"{name}.csv").to_string(index=False))
    print(pd.read_csv(RES / "eval_spot_truth.csv").to_string(index=False))
    print(pd.read_csv(RES / "eval_model_truth.csv").to_string(index=False))
    print(pd.read_csv(RES / "eval_settings_truth.csv").to_string(index=False))


if __name__ == "__main__":
    main()
