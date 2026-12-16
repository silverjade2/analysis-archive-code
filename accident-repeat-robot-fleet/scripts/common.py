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

# 사건 직전 30분 로그에 나오는 코드
CODE_NAME = {
    "U1": "유저 조작 1",
    "U2": "유저 조작 2",
    "U3": "유저 조작 3",
    "E1": "배터리 저전력",
    "E2": "배터리 방전 경고",
    "M2": "모터 과열",
    "V1": "센서 가림",
    "P1": "일시 정지",
    "C2": "통신 오류 2",
}
CODES = list(CODE_NAME)
ENV = ["thresholds", "area", "carpet", "drive_per_run"]  # 설치 환경 정보
ENV_NAME = {
    "thresholds": "문턱 수",
    "area": "공간 넓이",
    "carpet": "바닥 카펫",
    "drive_per_run": "주행 1회당 주행 기록",
}

# 결과 보기 전 고정한 기준
REPEAT_N, REPEAT_WIN = 3, 30  # 30일 안 사건 3건 이상인 때가 있었으면 반복 기기
CONSULT_DAYS = 7  # 사건 뒤 7일 안 상담을 그 사건에 붙임
EARLY_DAYS = 30  # 설치 초기
RECUR_DAYS = 90  # 첫 사건 뒤 재발을 보는 기간
CUT = pd.Timestamp("2025-07-01")  # 등급: 이 날 전까지가 이력
EVAL_END = pd.Timestamp("2025-09-01")  # 등급 평가 7, 8월
TRAIN_CUT = pd.Timestamp("2025-05-01")  # 모델 학습: 4월까지 이력으로 5, 6월 사고율 (등급보다 두 달 앞)
MIN_HIST_DAYS = 30  # 이력 가동일이 이보다 적으면 등급 밖
TOP = 0.10
N_BOOT = 200
N_PERIODS = 7  # 기간 안정성: 평가 두 달을 나눈 구간 수


def load_devices() -> pd.DataFrame:
    return pd.read_csv(DATA / "devices.csv", parse_dates=["install_date"])


def load_days() -> pd.DataFrame:
    return pd.read_csv(DATA / "device_days.csv.gz", parse_dates=["date"])


def load_events() -> pd.DataFrame:
    return pd.read_csv(DATA / "events.csv", parse_dates=["date"])


def load_consults() -> pd.DataFrame:
    return pd.read_csv(DATA / "consults.csv", parse_dates=["date"])


def load_event_logs() -> pd.DataFrame:
    return pd.read_csv(DATA / "event_logs.csv")


def per_1000(events, days):
    return 1000 * events / days


def top_rate(score, ev, days, top=TOP):
    """점수 상위 top 기기의 사고율 (가동 1,000일당). 동점은 원래 순서"""
    k = int(round(len(score) * top))
    idx = np.argsort(-score, kind="stable")[:k]
    return per_1000(ev[idx].sum(), days[idx].sum())


def top_precision(score, y, top=TOP):
    """점수 상위 top 의 양성 비율. 경계의 동점 묶음은 비율대로 채움"""
    k = top * len(score)
    v, inv = np.unique(-score, return_inverse=True)
    n = np.bincount(inv, minlength=len(v))
    pos = np.bincount(inv, weights=y, minlength=len(v))
    before = np.cumsum(n) - n
    take = np.clip(k - before, 0, n)
    return float((pos * take / n).sum() / k)
