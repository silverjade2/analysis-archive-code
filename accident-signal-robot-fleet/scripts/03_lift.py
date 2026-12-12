"""K30 기준 시점 직전 1, 3, 7일의 코드별 배수. 달력일 분모와 가동일 분모, 활동량 baseline 대비"""

import numpy as np
import pandas as pd
from common import (
    BASELINE,
    CODE_CAT,
    CODE_NAME,
    MIN_RATIO,
    MIN_SUPPORT,
    RES,
    SCAN,
    WINDOWS,
    Panel,
    code_rate_by_month,
    window_lift,
)


def lift_table(p, rows, cols, pool):
    rates = {c: code_rate_by_month(p, c, pool) for c in SCAN}
    out = []
    for n in WINDOWS:
        t = window_lift(p, rows, cols, n, rates, pool)
        base = t.loc[t["code"].isin(BASELINE), "lift"].mean()
        t["window"] = n
        t["baseline"] = base
        t["ratio"] = t["lift"] / base
        t["ratio_lo"] = t["lift_lo"] / base
        out.append(t)
    return pd.concat(out, ignore_index=True)


def main():
    p = Panel()
    base = p.base()
    rows, cols = np.nonzero(p.anchors())
    print(f"사건 {int(p.event.sum()):,}, K30 기준 시점 {len(rows):,}, 기기 {np.unique(rows).size:,}")

    # 달력일 분모: 꺼진 날도 분모에 들어감 (가동을 많이 한 기기일수록 로그가 찍힐 날이 많음)
    cal = p.installed & ~p.event & ~p.after_k
    t_cal = lift_table(p, rows, cols, cal).assign(denom="달력일")
    t_op = lift_table(p, rows, cols, base).assign(denom="가동일")
    t = pd.concat([t_cal, t_op], ignore_index=True)
    t["name"] = t["code"].map(CODE_NAME)
    t["category"] = t["code"].map(CODE_CAT)
    t["candidate"] = (t["support"] >= MIN_SUPPORT) & (t["ratio"] >= MIN_RATIO)
    cols_out = ["denom", "window", "code", "name", "category", "observed", "expected", "lift", "lift_lo", "lift_hi"]
    cols_out += ["support", "baseline", "ratio", "ratio_lo", "candidate"]
    t = t[cols_out].round(3)
    RES.mkdir(parents=True, exist_ok=True)
    t.to_csv(RES / "lift.csv", index=False)

    s = t.groupby(["denom", "window"]).agg(
        baseline=("baseline", "first"),
        lift_ge2=("lift", lambda x: int((x >= 2).sum())),
        candidates=("candidate", "sum"),
    )
    s.reset_index().to_csv(RES / "lift_summary.csv", index=False)
    pd.DataFrame(
        {"anchors": [len(rows)], "anchor_devices": [np.unique(rows).size], "events": [int(p.event.sum())]}
    ).to_csv(RES / "anchors.csv", index=False)
    print(s.to_string())
    w7 = t[(t["window"] == 7)].pivot(index="code", columns="denom", values=["lift", "ratio", "support"])
    print(w7.round(2).to_string())


if __name__ == "__main__":
    main()
