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
STEPS = ["01_generate.py", "02_change.py", "03_location.py", "04_alert_type.py", "05_evaluate.py"]


def summary(res, seed):
    e = pd.read_csv(res / "change_effect.csv").set_index("date").loc["2025-07-14"]
    bk = pd.read_csv(res / "change_buckets.csv").set_index("bucket")
    m = pd.read_csv(res / "alert_type_model.csv")
    ev = pd.read_csv(res / "eval_model_truth.csv").set_index("group")
    return {
        "seed": seed,
        "v3_fall_ratio": e["넘어짐_ratio"],
        "v3_lift_ratio": e["들림_ratio"],
        "v3_a_ratio": e["A_ratio"],
        "v3_fast_increase_share": bk.loc["1분 안", "increase_share"],
        "v3_long_ratio": round(bk.loc["5분 넘게", "per_1000_after"] / bk.loc["5분 넘게", "per_1000_before"], 2),
        "repeat_share": pd.read_csv(res / "location_summary.csv").loc[0, "repeat_share"],
        "top_spots_station_share": pd.read_csv(res / "location_size.csv").loc[0, "top_share"],
        "base_pr_auc": m.loc[0, "pr_auc"],
        "logit_diff_lo": m.loc[1, "diff_lo"],
        "logit_diff10_lo": m.loc[1, "diff10_lo"],
        "hgb_diff_lo": m.loc[2, "diff_lo"],
        "hgb_diff10_lo": m.loc[2, "diff10_lo"],
        "models_passing": int(m["passes"].sum()),
        "no_time_pr_auc": m.loc[3, "pr_auc"],
        "a_fall_share": ev.loc["A 판정", "fall_share"],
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
