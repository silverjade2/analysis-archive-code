"""검정 방법별 기각률 simulation

사람과 카드 종류 배치는 실제 그대로 두고 맞아요만 03의 적합값으로 다시 뽑음
- 차이 있음: full 모형 계수 (반전 계수 그대로)
- 차이 없음: 유연만 넣은 모형 계수 (반전 계수 0)
"""

import numpy as np
import pandas as pd
from common import ALPHA, RES, fit_glmm, load_feedback, rate_gap, sign_counts, within_person_perms
from scipy import stats

SIMS = 1000
SIMS_LR = 300  # LR은 적합을 두 번씩 해서 앞의 300회만
PERM_R = 999
SEED = 20261201

df = load_feedback().sort_values("person", kind="stable").reset_index(drop=True)
person, kind3 = df["person"].to_numpy(), df["kind3"].to_numpy()
groups = pd.factorize(person)[0]
fit = pd.read_csv(RES / "glmm.csv").iloc[0]
is_match, is_twist = kind3 == "match", kind3 == "twist"


def draw(rng, const, b_flex, b_twist, sigma):
    u = rng.normal(0, sigma, groups.max() + 1)[groups]
    lin = const + b_flex * (kind3 == "flexible") + b_twist * is_twist + u
    return (rng.random(len(lin)) < 1 / (1 + np.exp(-lin))).astype(int)


def p_values(y, rng, with_lr):
    m_yes, t_yes = y[is_match].sum(), y[is_twist].sum()
    _, p_fisher = stats.fisher_exact([[m_yes, is_match.sum() - m_yes], [t_yes, is_twist.sum() - t_yes]])
    up, down, _ = sign_counts(person, kind3, y)
    p_sign = stats.binomtest(up, up + down, 0.5).pvalue if up + down else 1.0
    null = rate_gap(within_person_perms(person, kind3, PERM_R, rng), y)
    p_perm = (1 + (null >= rate_gap(kind3, y) - 1e-12).sum()) / (1 + PERM_R)
    p_lr = np.nan
    if with_lr:
        full = fit_glmm(kind3, y, groups, ["flexible", "twist"], se=False)
        reduced = fit_glmm(kind3, y, groups, ["flexible"], se=False)
        p_lr = stats.chi2.sf(max(2 * (full["loglik"] - reduced["loglik"]), 0), 1)
    return p_fisher, p_sign, p_perm, p_lr


scenarios = {
    "차이 없음": (fit["reduced_const"], fit["reduced_flexible"], 0.0, fit["reduced_sigma"]),
    "차이 있음": (fit["const"], fit["beta_flexible"], fit["beta_twist"], fit["sigma"]),
}
rows = []
for name, params in scenarios.items():
    rng = np.random.default_rng(SEED)
    ps = np.array([p_values(draw(rng, *params), rng, i < SIMS_LR) for i in range(SIMS)])
    for j, method in enumerate(["Fisher exact", "sign test", "사람 안 permutation", "random intercept LR"]):
        col = ps[:, j][~np.isnan(ps[:, j])]
        rows.append(
            {"scenario": name, "method": method, "sims": len(col), "reject_rate": round((col < ALPHA).mean(), 3)}
        )
    print(name, "끝")

out = pd.DataFrame(rows)
out.to_csv(RES / "test_power.csv", index=False)
print(out.pivot(index="method", columns="scenario", values="reject_rate").to_string())
