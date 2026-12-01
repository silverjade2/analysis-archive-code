"""empirical Bayes 문장 순위. 사전분포 하나, 묶음마다 따로, 평균만 묶음마다 세 가지로 하위 10칸 비교

칸 = 문장 하나. 본인, 친구, 합 피드백 전부 (관리자 화면과 같은 대상)
"""

import re

import numpy as np
import pandas as pd
from common import DATA, RES
from scipy import stats

PRIOR_MIN, PRIOR_MAX = 2, 100  # 사전분포 강도(alpha + beta)를 자르는 범위
CREDIBLE = 0.8
SHOW = 10
LAYER = {"L10": "일간", "L11": "강한 십성", "L12": "약한 십성", "match": "합"}


def group_of(key: str) -> str:
    """축 카드는 일치 쪽, 유연, 반전 쪽으로 가르고 나머지는 층마다"""
    layer = key.split(":")[0]
    if layer != "L3":
        return LAYER[layer]
    if "-flexible" in key:
        return "유연"
    return "반전 쪽" if re.search(r"-(strong_)?twist-", key) else "일치 쪽"


def moments(cells: pd.DataFrame) -> tuple[float, float, float]:
    """칸 사이 분산의 적률식에 들어가는 항: 묶음 평균, 초과 제곱합, 척도"""
    N, K = cells["n"].sum(), len(cells)
    m = cells["yes"].sum() / N
    ss = (cells["n"] * (cells["yes"] / cells["n"] - m) ** 2).sum()
    d = N - (cells["n"] ** 2).sum() / N - (K - 1)
    return m, ss - m * (1 - m) * (K - 1), m * (1 - m) * d


def strength(excess: float, scale: float) -> float:
    raw = scale / excess - 1 if excess > 0 and scale > 0 else np.inf
    return float(min(PRIOR_MAX, max(PRIOR_MIN, raw)))


def posterior(cells: pd.DataFrame, mean, s) -> pd.DataFrame:
    out = cells.copy()
    a, b = out["yes"] + mean * s, out["n"] - out["yes"] + (1 - mean) * s
    tail = (1 - CREDIBLE) / 2
    out["prior_mean"], out["post"] = mean, a / (a + b)
    out["lo"], out["hi"] = stats.beta.ppf(tail, a, b), stats.beta.ppf(1 - tail, a, b)
    out["gap"] = out["post"] - out["prior_mean"]
    return out


def worst(ranked: pd.DataFrame, by: str, method: str) -> pd.DataFrame:
    top = ranked.sort_values([by, "n", "layer_key"], ascending=[True, False, True]).head(SHOW).copy()
    top.insert(0, "rank", range(1, SHOW + 1))
    top.insert(0, "method", method)
    cols = ["method", "rank", "layer_key", "group", "n", "yes", "prior_mean", "post", "lo", "hi", "gap", "headline"]
    return top[cols].round(4)


cells = pd.read_csv(DATA / "cells.csv").fillna({"headline": ""})
cells["group"] = cells["layer_key"].map(group_of)
overall, excess, scale = moments(cells)
s_one = strength(excess, scale)

# 사전분포 하나
one = posterior(cells, overall, s_one)

# 묶음마다 평균과 강도를 따로
parts = {g: moments(c) for g, c in cells.groupby("group")}
s_sep = {g: strength(e, sc) for g, (_, e, sc) in parts.items()}
separate = posterior(cells, cells["group"].map(lambda g: parts[g][0]), cells["group"].map(s_sep))

# 평균은 묶음마다, 강도는 묶음별 적률식을 더해 하나로
s_shared = strength(sum(e for _, e, _ in parts.values()), sum(sc for _, _, sc in parts.values()))
shared = posterior(cells, cells["group"].map(lambda g: parts[g][0]), s_shared)

groups = cells.groupby("group").agg(cells=("n", "size"), n=("n", "sum"), yes=("yes", "sum"))
groups["mean"] = (groups["yes"] / groups["n"]).round(4)
groups["strength_separate"] = pd.Series(s_sep).round(2)
groups["strength_shared"] = round(s_shared, 2)
groups.sort_values("n", ascending=False).to_csv(RES / "rank_groups.csv")

pd.DataFrame(
    [
        {
            "cells": len(cells),
            "feedback": int(cells["n"].sum()),
            "overall": round(overall, 4),
            "alpha": round(overall * s_one, 2),
            "beta": round((1 - overall) * s_one, 2),
            "strength": round(s_one, 2),
            "cells_hi_below_overall": int((one["hi"] < overall).sum()),
            "cells_hi_below_group_mean": int((shared["hi"] < shared["prior_mean"]).sum()),
        }
    ]
).to_csv(RES / "rank_prior.csv", index=False)

tables = [
    worst(one, "post", "사전분포 하나"),
    worst(separate, "gap", "묶음마다 따로"),
    worst(shared, "gap", "평균만 묶음마다"),
]
ranks = pd.concat(tables)
ranks.to_csv(RES / "rank_worst.csv", index=False)
mix = ranks.groupby(["method", "group"]).size().unstack(fill_value=0)
# 피드백 1~2건짜리 칸이 상위 5칸에 몇 개인지
few = ranks[(ranks["n"] <= 2) & (ranks["rank"] <= 5)]
mix["top5_n_le_2"] = few.groupby("method").size().reindex(mix.index, fill_value=0)
mix.to_csv(RES / "rank_mix.csv")
print(groups.sort_values("n", ascending=False).to_string())
print(pd.read_csv(RES / "rank_prior.csv").T.to_string(header=False))
print(mix.to_string())
print(ranks[["method", "rank", "layer_key", "group", "n", "yes", "post", "gap"]].to_string())
