"""seed 1 ~ 5 로 01 ~ 05 를 다시 돌려 결론이 seed 에 따라 바뀌는지 본다

임시 폴더에 scripts 를 복사해 SEED 만 바꿔 실행하므로 data/ 와 결과 파일은 건드리지 않는다.
seed 42 행은 이 저장소의 결과를 그대로 읽는다. 결과: outputs/results/seed_check.csv
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from common import RES, ROOT, SEED

SEEDS = [1, 2, 3, 4, 5]
STEPS = ["01_generate.py", "02_concentration.py", "03_first_event.py", "04_grade.py", "05_stability.py"]


def summary(res, seed):
    c = pd.read_csv(res / "concentration.csv").set_index("group")
    fd = pd.read_csv(res / "first_event_data.csv").iloc[0]
    fe = pd.read_csv(res / "first_event_model.csv")
    g = pd.read_csv(res / "grade_compare.csv")
    st = pd.read_csv(res / "stability.csv")
    early = pd.read_csv(res / "outside_grade.csv").iloc[0]
    return {
        "seed": seed,
        "repeat_device_share": c.loc["반복 기기", "device_share"],
        "repeat_event_share": c.loc["반복 기기", "event_share"],
        "consults_per_event_repeat": c.loc["반복 기기", "consults_per_event"],
        "consults_per_event_other": c.loc["그 밖 사건 기기", "consults_per_event"],
        "first_recur_rate": fd["recur_rate"],
        "matched_new_event_rate": fd["matched_new_event_rate"],
        "first_models_passing": int(fe["passes"].sum()),
        "rule_x": g.loc[0, "x_mean"],
        "model_x": g.loc[1, "x_mean"],
        "model_diff_lo": g.loc[1, "diff_lo"],
        "model_diff_hi": g.loc[1, "diff_hi"],
        "env_only_x": g.loc[2, "x_mean"],
        "periods_order_holds": int(st["order_holds"].sum()),
        "early30_x": early["x_all"],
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
    rows = [summary(RES, SEED)]
    for s in SEEDS:
        rows.append(run(s))
        print(f"seed {s} 끝")
    out = pd.DataFrame(rows)
    out.to_csv(RES / "seed_check.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
