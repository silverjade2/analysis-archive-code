"""무작위 기준 시점 기준선: 기준 시점과 같은 수, 같은 달 구성으로 기저 가동일을 뽑아 같은 계산을 200번"""

import numpy as np
import pandas as pd
from common import BASELINE, N_RANDOM, RANDOM_Q, RES, SCAN, SEED, WINDOWS, Panel, code_rate_by_month, window_lift


def main():
    p = Panel()
    base = p.base()
    rows, cols = np.nonzero(p.anchors())
    rates = {c: code_rate_by_month(p, c, base) for c in SCAN}
    rng = np.random.default_rng(SEED + 4)

    br, bc = np.nonzero(base)
    pool = {m: np.flatnonzero(p.month[bc] == m) for m in np.unique(p.month)}
    need = pd.Series(p.month[cols]).value_counts()

    draws = []
    for rep in range(N_RANDOM):
        pick = np.concatenate([rng.choice(pool[m], k, replace=False) for m, k in need.sort_index().items()])
        for n in WINDOWS:
            t = window_lift(p, br[pick], bc[pick], n, rates, base)
            t["ratio"] = t["lift"] / t.loc[t["code"].isin(BASELINE), "lift"].mean()
            draws.append(t[["code", "lift", "ratio"]].assign(rep=rep, window=n))
    d = pd.concat(draws, ignore_index=True)

    obs = pd.read_csv(RES / "lift.csv")
    obs = obs[obs["denom"] == "가동일"][["window", "code", "ratio", "support", "candidate"]]
    q = d.groupby(["window", "code"]).agg(
        random_median_lift=("lift", "median"),
        random_q95_ratio=("ratio", lambda x: x.quantile(RANDOM_Q)),
    )
    out = obs.merge(q.reset_index(), on=["window", "code"])
    out["above_random"] = out["ratio"] > out["random_q95_ratio"]
    out["candidate_final"] = out["candidate"] & out["above_random"]
    out = out.round(3)
    out.to_csv(RES / "random_baseline.csv", index=False)
    print(out.groupby("window")[["above_random", "candidate_final"]].sum())
    print(out[out["window"] == 7].sort_values("ratio", ascending=False).head(8).to_string(index=False))
    med = out["random_median_lift"]
    print(f"무작위 중앙값 lift {med.min():.2f} ~ {med.max():.2f}")


if __name__ == "__main__":
    main()
