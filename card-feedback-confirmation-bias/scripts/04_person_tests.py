"""사람 안 permutation test, 참고용 Fisher exact, 처음에 썼던 sign test"""

import numpy as np
import pandas as pd
from common import PERM_R, PERM_SEED, RES, load_feedback, rate_gap, sign_counts, within_person_perms
from scipy import stats

df = load_feedback().sort_values("person", kind="stable").reset_index(drop=True)
person, kind3, y = df["person"].to_numpy(), df["kind3"].to_numpy(), df["yes"].to_numpy()

# 사람마다 자기 피드백의 카드 종류만 섞음. 사람별 맞아요 수는 그대로
observed = rate_gap(kind3, y)
rng = np.random.default_rng(PERM_SEED)
null = rate_gap(within_person_perms(person, kind3, PERM_R, rng), y)
p_perm = (1 + (null >= observed - 1e-12).sum()) / (1 + PERM_R)
mixed = int((df.groupby("person")["kind3"].nunique() > 1).sum())

tab = df[df["kind3"] != "flexible"].groupby("kind3")["yes"].agg(yes="sum", n="size")
_, p_fisher = stats.fisher_exact(
    [
        [tab.loc["match", "yes"], tab.loc["match", "n"] - tab.loc["match", "yes"]],
        [tab.loc["twist", "yes"], tab.loc["twist", "n"] - tab.loc["twist", "yes"]],
    ]
)

# ties(두 비율이 같은 사람)는 검정에 들어가지 않음
up, down, ties = sign_counts(person, kind3, y)
p_sign = stats.binomtest(up, up + down, 0.5).pvalue

p_lr = pd.read_csv(RES / "glmm.csv")["p_lr"][0]
rows = [
    ("random intercept LR", "사람", "양측", p_lr, f"사람 {df['person'].nunique()}명"),
    (
        "사람 안 permutation",
        "사람",
        "단측",
        round(p_perm, 4),
        f"종류가 둘 이상인 사람 {mixed}명만 섞임, 관측 차이 {observed * 100:.1f}%p",
    ),
    ("Fisher exact", "피드백", "양측", round(p_fisher, 4), "사람 묶음 무시"),
    (
        "sign test",
        "사람",
        "양측",
        round(p_sign, 4),
        f"일치가 높은 사람 {up}, 반전이 높은 사람 {down}, 같은 사람 {ties}",
    ),
]
pd.DataFrame(rows, columns=["method", "unit", "side", "p", "note"]).to_csv(RES / "tests.csv", index=False)
pd.DataFrame({"gap": np.round(null, 4)}).to_csv(RES / "perm_null.csv", index=False)
print(pd.read_csv(RES / "tests.csv").to_string())
