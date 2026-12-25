"""공통 상수, 경로"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "outputs" / "results"
for p in (DATA, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

REF_DATE = pd.Timestamp("2024-02-15")  # 라벨 기준일. v1(대조군), v2(설계) 둘 다 이 날짜
CHURN_GRACE_DAYS = 90
CUTOFF_T = pd.Timestamp("2023-02-15")  # v2 cutoff 시점 (REF - 12M). 12개월 = 계약 주기
DATA_END = pd.Timestamp("2026-06-30")  # 06 sweep 때문에 미래까지 생성


def rng(offset=0):
    return np.random.default_rng(SEED + offset)


def churn_label(last_end: pd.Series, ref: pd.Timestamp) -> pd.Series:
    # 원본 Churn(): 최종 종료일 + 90일 지나면 1
    return ((ref - last_end).dt.days > CHURN_GRACE_DAYS).astype(int)
