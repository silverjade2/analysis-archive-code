"""경로, 기간, 결과 전 기준 상수, 공용 함수. 스크립트 위치 기준이라 어디서 실행해도 됨"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "outputs" / "results"

SEED = 42

START = pd.Timestamp("2025-01-06")  # 출시일
END = pd.Timestamp("2025-11-01")  # 관측 종료 (이 날 제외)
DAYS = pd.date_range(START, END - pd.Timedelta(days=1), freq="D")

FALL, LIFT = "넘어짐", "들림"  # 넘어짐 계열 알림 코드 두 가지

# 결과 보기 전 고정한 기준
FAST_MIN, SHORT_MIN = 1, 5  # 정상 복귀: 1분 안, 1 ~ 5분, 5분 넘게
CHANGE_WIN = 28  # 설정 변경 앞뒤로 비교할 날 수
SPOT_R = 0.5  # 같은 자리 = 같은 기기 0.5 m 안
SPOT_N = 3  # 같은 자리에서 3번 이상이면 반복
STATION_R = 0.5  # 스테이션 (지도 좌표 (0, 0)) 근처
A_PRE, A_LO, A_HI = 60, 60, 360  # A: 직전 60분 가동, 알림 뒤 1 ~ 6시간 가동 없음 (2편 규칙)
HOUR_BINS = [0, 7, 10, 13, 16, 19, 22, 24]
RAW_FROM = pd.Timestamp("2025-08-01")  # 위치까지 남은 원천 로그를 받은 석 달
TOP = 0.10
N_BOOT = 200


def load_devices() -> pd.DataFrame:
    return pd.read_csv(DATA / "devices.csv", parse_dates=["install_date"])


def load_days() -> pd.DataFrame:
    return pd.read_csv(DATA / "device_days.csv.gz", parse_dates=["date"])


def load_operation() -> pd.DataFrame:
    return pd.read_csv(DATA / "operation.csv.gz", parse_dates=["date"])


def load_alerts() -> pd.DataFrame:
    return pd.read_csv(DATA / "alerts.csv.gz", parse_dates=["date"])


def load_settings() -> pd.DataFrame:
    return pd.read_csv(DATA / "settings_history.csv", parse_dates=["date"])


def per_1000(n, days):
    return 1000 * n / days


def abs_minute(df, col="minute"):
    """출시일 0시부터 센 분"""
    return (df["date"] - START).dt.days.to_numpy() * 1440 + df[col].to_numpy()


def label_a(al, op):
    """알림마다 (직전 60분 가동, A). A = 직전 60분 가동 + 알림 뒤 1 ~ 6시간 가동 없음"""
    r = op.sort_values(["serial", "date", "start"])
    dev = pd.Index(r["serial"].unique())
    r_dev = dev.get_indexer(r["serial"])
    t0 = abs_minute(r, "start")
    t1 = t0 + r["minutes"].to_numpy()
    key = r_dev * 10**7 + t0
    a_dev = dev.get_indexer(al["serial"])
    t = abs_minute(al)

    def last_op(q):
        j = np.searchsorted(key, a_dev * 10**7 + q, side="right") - 1
        jj = np.maximum(j, 0)
        return (j >= 0) & (a_dev >= 0) & (r_dev[jj] == a_dev), jj

    ok, j = last_op(t)
    pre = ok & (t1[j] >= t - A_PRE)
    ok, j = last_op(t + A_HI)
    quiet = ~ok | (t1[j] <= t + A_LO)
    return pre, pre & quiet


def recovery_bucket(rec):
    return np.select([rec < FAST_MIN, rec <= SHORT_MIN], ["1분 안", "1 ~ 5분"], "5분 넘게")


def top_precision(score, y, top=TOP):
    """점수 상위 top 의 양성 비율. 경계의 동점 묶음은 비율대로 채움"""
    k = top * len(score)
    v, inv = np.unique(-score, return_inverse=True)
    n = np.bincount(inv, minlength=len(v))
    pos = np.bincount(inv, weights=y, minlength=len(v))
    before = np.cumsum(n) - n
    take = np.clip(k - before, 0, n)
    return float((pos * take / n).sum() / k)
