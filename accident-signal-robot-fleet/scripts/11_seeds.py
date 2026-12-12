"""seed 1 ~ 5 로 01 ~ 09 를 다시 돌려 주요 결과 비교 (outputs/results/seed_check.csv)

- 임시 폴더에 scripts 를 복사해 SEED 만 바꿔 실행. data/ 와 기존 결과 파일은 그대로
- seed 다섯 개는 동시에 실행, seed 42 행은 이 저장소 결과를 읽음
"""

import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from common import RES, ROOT, SEED

SEEDS = [1, 2, 3, 4, 5]
STEPS = [f"{p.name}" for p in sorted((ROOT / "scripts").glob("0[1-9]_*.py"))]
MATCHED = "월 + 주행 분위 + 설치 30일 1:4"


def summary(res, seed):
    lift = pd.read_csv(res / "lift.csv")
    m1 = lift[(lift["denom"] == "달력일") & (lift["window"] == 7) & (lift["code"] == "M1")].iloc[0]
    ls = pd.read_csv(res / "lift_summary.csv")
    mt = pd.read_csv(res / "matching.csv")
    mt = mt[mt["design"] == MATCHED].set_index("code")["ratio"]
    dr = pd.read_csv(res / "driving_anomaly.csv")
    md = pd.read_csv(res / "model_diff.csv").set_index("compared_to")
    alarm = pd.read_csv(res / "alarm_model.csv")
    return {
        "seed": seed,
        "anchors": int(pd.read_csv(res / "anchors.csv").loc[0, "anchors"]),
        "daily_candidates": int(ls["candidates"].sum()),
        "m1_ratio_7d": m1["ratio"],
        "m1_support_7d": int(m1["support"]),
        "matched_u1": mt["U1"],
        "matched_e2": mt["E2"],
        "matched_m1": mt["M1"],
        "driving_level_ratio": dr.loc[0, "ratio"],
        "driving_change_ratio": dr.loc[1, "ratio"],
        "logit_pr_auc": pd.read_csv(res / "model_preview.csv").loc[0, "pr_auc"],
        "no_error_diff_lo": md.loc["로지스틱 회귀 에러 뺀 모델", "diff_lo"],
        "no_error_diff_hi": md.loc["로지스틱 회귀 에러 뺀 모델", "diff_hi"],
        "no_activity_diff_lo": md.loc["로지스틱 회귀 활동 뺀 모델", "diff_lo"],
        "no_history_diff_lo": md.loc["로지스틱 회귀 이력 뺀 모델", "diff_lo"],
        "repeat_share": pd.read_csv(res / "recurrence_share.csv").loc[0, "repeat_share"],
        "alarm_models_passing": int(alarm["passes"].sum()),
    }


def run(seed):
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        shutil.copytree(ROOT / "scripts", t / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        (t / "outputs" / "results").mkdir(parents=True)
        common = t / "scripts" / "common.py"
        common.write_text(re.sub(r"^SEED = \d+$", f"SEED = {seed}", common.read_text(), flags=re.M))
        for s in STEPS:
            subprocess.run([sys.executable, str(t / "scripts" / s)], check=True, capture_output=True)
        return summary(t / "outputs" / "results", seed)


def main():
    with ThreadPoolExecutor(len(SEEDS)) as ex:
        rows = [summary(RES, SEED)] + list(ex.map(run, SEEDS))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "seed_check.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
