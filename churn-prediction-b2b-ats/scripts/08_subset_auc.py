"""v2 AUC 0.852를 나눠 보기. 회사 범위, 잔여 기간 열, fold seed

계약이 9개월 넘게 남은 회사는 창 안에 갱신 결정이 없어 전부 y=0. 이 회사들을 가려내는 것만으로 AUC가 오른다.
같은 OOF 점수를 범위만 좁혀 다시 계산. truth_churn_p는 범위별 oracle AUC에만 씀
"""

import lightgbm as lgb
import pandas as pd
from common import CHURN_GRACE_DAYS, CUTOFF_T, DATA, REF_DATE, RESULTS, SEED
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

WINDOW = 9  # 개월. T ~ 기준일 90일 전. 05의 share_no_renewal_in_window와 같은 기준
assert round((REF_DATE - CUTOFF_T).days / 30.44 - CHURN_GRACE_DAYS / 30.44) == WINDOW

v2 = pd.read_csv(DATA / "features_v2.csv")
X, y = v2.drop(columns=["company_id", "y"]), v2.y
truth2 = pd.read_csv(DATA / "truth_v2_population.csv")
assert (truth2.company_id == v2.company_id).all()
ext_cols = list(pd.read_csv(DATA / "external.csv", nrows=0).columns.drop("company_id"))
rem = v2.remaining_months_T


def oof(drop, seed=123):
    # 05의 LightGBM, fold와 같은 설정. 05는 import하면 전체가 돌아서 옮겨 적음
    m = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        random_state=SEED,
        verbose=-1,
        n_jobs=1,
    )
    skf = StratifiedKFold(10, shuffle=True, random_state=seed)
    return cross_val_predict(m, X.drop(columns=drop), y, cv=skf, method="predict_proba")[:, 1]


scores = {
    "auc_all": oof([]),
    "auc_no_external": oof(ext_cols),
    "auc_no_remaining": oof(["remaining_months_T"]),
    "auc_remaining_only": -rem,  # 모델 없이 잔여 기간 짧은 순
    "auc_oracle": truth2.truth_churn_p,
}
subsets = {
    "all": rem.notna(),
    "remaining <= 9": rem <= WINDOW,
    "0 < remaining <= 9": (rem > 0) & (rem <= WINDOW),
}
assert y[rem > WINDOW].sum() == 0

rows = []
for name, m in subsets.items():
    aucs = {k: roc_auc_score(y[m], s[m]) for k, s in scores.items()}
    rows.append(dict(subset=name, n=int(m.sum()), n_churn=int(y[m].sum()), churn_rate=y[m].mean(), **aucs))
res = pd.DataFrame(rows).round(4)
res.to_csv(RESULTS / "subset_auc.csv", index=False)
print(res.to_string(index=False))

# 05와 같은 점수인지
mc = pd.read_csv(RESULTS / "model_compare.csv").set_index(["variant", "model"]).auc
ab = pd.read_csv(RESULTS / "external_ablation.csv").set_index("model").auc
assert abs(res.auc_all[0] - mc["v2 timecut (688)", "LightGBM"]) < 5e-4
assert abs(res.auc_no_external[0] - ab["LightGBM"]) < 5e-4

rows = []
for seed in range(10):
    a, b = oof([], seed), oof(ext_cols, seed)
    for name, m in subsets.items():
        rows.append(
            dict(seed=seed, subset=name, auc_all=roc_auc_score(y[m], a[m]), auc_no_external=roc_auc_score(y[m], b[m]))
        )
rep = pd.DataFrame(rows)
rep["diff"] = rep.auc_all - rep.auc_no_external
rep.round(4).to_csv(RESULTS / "subset_auc_seeds.csv", index=False)
print(rep.groupby("subset", sort=False)["diff"].agg(["min", "max", "mean"]).round(3))
