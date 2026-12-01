"""사람 단위 random intercept 로지스틱 회귀와 likelihood ratio test

주 가설은 반전 계수 = 0 하나. 유연만 넣은 모형과 비교, 자유도 1
"""

import numpy as np
import pandas as pd
from common import RES, fit_glmm, load_feedback
from scipy import stats

df = load_feedback()
kind3, y = df["kind3"].to_numpy(), df["yes"].to_numpy()
groups = pd.factorize(df["person"])[0]

full = fit_glmm(kind3, y, groups, ["flexible", "twist"])
reduced = fit_glmm(kind3, y, groups, ["flexible"])
lr = 2 * (full["loglik"] - reduced["loglik"])
p_lr = stats.chi2.sf(lr, 1)
b, se = full["coef"]["twist"], full["se"]["twist"]

# 사람 묶음을 무시한 2x2 표의 odds ratio (비교용)
tab = df[df["kind3"] != "flexible"].groupby("kind3")["yes"].agg(yes="sum", n="size")
odds = tab["yes"] / (tab["n"] - tab["yes"])
pooled_or = odds["twist"] / odds["match"]

pd.DataFrame(
    [
        {
            "beta_twist": round(b, 3),
            "odds_ratio": round(np.exp(b), 3),
            "or_lo": round(np.exp(b - 1.96 * se), 3),
            "or_hi": round(np.exp(b + 1.96 * se), 3),
            "beta_flexible": round(full["coef"]["flexible"], 3),
            "const": round(full["coef"]["const"], 3),
            "sigma": round(full["sigma"], 3),
            "lr": round(lr, 2),
            "p_lr": round(p_lr, 4),
            "pooled_odds_ratio": round(pooled_or, 3),
            "reduced_const": round(reduced["coef"]["const"], 3),
            "reduced_flexible": round(reduced["coef"]["flexible"], 3),
            "reduced_sigma": round(reduced["sigma"], 3),
        }
    ]
).to_csv(RES / "glmm.csv", index=False)

full60 = fit_glmm(kind3, y, groups, ["flexible", "twist"], nodes=60, se=False)
nodes = pd.DataFrame({"gh30": full["coef"], "gh60": full60["coef"]})
nodes.loc["sigma"] = [full["sigma"], full60["sigma"]]
nodes.round(4).to_csv(RES / "glmm_nodes.csv")
print(pd.read_csv(RES / "glmm.csv").T.to_string(header=False))
print(nodes.round(4).to_string())
