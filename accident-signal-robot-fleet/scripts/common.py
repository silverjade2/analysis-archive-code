"""경로, 기간, 코드 목록, 기기-일 격자. 스크립트 위치 기준이라 어디서 실행해도 됨"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "outputs" / "results"

SEED = 42

START = pd.Timestamp("2025-01-06")  # 출시일
END = pd.Timestamp("2025-11-01")  # 관측 종료 (이 날 제외)
DAYS = pd.date_range(START, END - pd.Timedelta(days=1), freq="D")

# 범주별 코드. 범주는 막아야 할 사건 / 고장, 기능 정지 / 운영, 사용 기록 세 단계로 묶음
CATEGORY = {
    "주행": ["N1", "N2", "N3", "N4"],
    "유저 조작": ["U1", "U2", "U3"],
    "배터리": ["E1", "E2"],
    "기능 정지": ["M1", "M2", "V1", "P1"],
    "통신, SW": ["C1", "C2"],
    "부품 고장": ["F1", "F2", "F3", "F4", "F5", "F6"],
    "사고": ["ACC"],
}
STAGE = {
    "사고": "막아야 할 사건",
    "기능 정지": "고장, 기능 정지",
    "부품 고장": "고장, 기능 정지",
    "통신, SW": "고장, 기능 정지",
    "주행": "운영, 사용 기록",
    "유저 조작": "운영, 사용 기록",
    "배터리": "운영, 사용 기록",
}
CODES = [c for v in CATEGORY.values() for c in v]
CODE_CAT = {c: k for k, v in CATEGORY.items() for c in v}
CODE_NAME = {
    "N1": "주행 기록 1",
    "N2": "주행 기록 2",
    "N3": "주행 기록 3",
    "N4": "주행 기록 4",
    "U1": "유저 조작 1",
    "U2": "유저 조작 2",
    "U3": "유저 조작 3",
    "E1": "배터리 저전력",
    "E2": "배터리 방전 경고",
    "M1": "모터 구속",
    "M2": "모터 과열",
    "V1": "센서 가림",
    "P1": "일시 정지",
    "C1": "통신 오류 1",
    "C2": "통신 오류 2",
    "F1": "부품 1",
    "F2": "부품 2",
    "F3": "부품 3",
    "F4": "부품 4",
    "F5": "부품 5",
    "F6": "부품 6",
    "ACC": "사고",
}
SCAN = [c for c in CODES if c != "ACC"]  # 전조 후보로 훑는 코드
DRIVE_CODES = CATEGORY["주행"]
BASELINE = ["E1", "E2"]  # 활동량 baseline. 켜고 돈 만큼 찍히고 사고와 기전이 없는 배터리 경고

MINUTE_CODES = [c for c in SCAN if c not in DRIVE_CODES]  # 분 단위 로그가 있는 코드
ALARM_MIN = 30  # 분 단위 경보: 로그 뒤 이 시간 안에 사건이 시작되면 맞은 경보
KEY = 1_000_000  # 기기 x 분 정렬 키 (관측 기간 분 수보다 큼)

K_DAYS = 30  # 2편에서 정한 재발 접기
WINDOWS = [1, 3, 7]
EARLY_DAYS = 30  # 설치 초기

# 결과 보기 전 고정한 후보 기준
MIN_SUPPORT = 30
MIN_RATIO = 2.0
RANDOM_Q = 0.95
N_RANDOM = 200


def load_devices() -> pd.DataFrame:
    return pd.read_csv(DATA / "devices.csv", parse_dates=["install_date"])


def load_days() -> pd.DataFrame:
    return pd.read_csv(DATA / "device_days.csv.gz", parse_dates=["date"])


def load_minutes():
    """분 단위 로그. t = 관측 시작부터 분, lag = 다음 사건 시작까지 분, y = lag 가 ALARM_MIN 이하"""
    days = load_days()
    logs = pd.read_csv(DATA / "minute_logs.csv.gz", parse_dates=["date"])
    idx = pd.Series(np.arange(len(load_devices())), index=load_devices()["serial"])
    logs["dev"] = idx[logs["serial"]].to_numpy()
    logs["t"] = (logs["date"] - START).dt.days.to_numpy() * 1440 + logs["minute"].to_numpy()
    ev = days[days["event"] == 1]
    ev = pd.DataFrame(
        {
            "dev": idx[ev["serial"]].to_numpy(),
            "t": (ev["date"] - START).dt.days.to_numpy() * 1440 + ev["event_min"].to_numpy(),
            "date": ev["date"].to_numpy(),
        }
    ).sort_values(["dev", "t"], ignore_index=True)
    key_e = ev["dev"].to_numpy() * KEY + ev["t"].to_numpy()
    key_l = logs["dev"].to_numpy() * KEY + logs["t"].to_numpy()
    nxt = np.append(key_e, np.iinfo(np.int64).max)[np.searchsorted(key_e, key_l, side="right")]
    logs["lag"] = np.minimum(nxt - key_l, KEY)
    logs["y"] = (logs["lag"] <= ALARM_MIN).astype(int)
    return logs, ev, days


class Panel:
    """기기 x 달력일 격자. 가동하지 않은 날은 runs = 0, 로그 0"""

    def __init__(self, dev=None, days=None):
        dev = load_devices() if dev is None else dev
        days = load_days() if days is None else days
        self.serials = dev["serial"].to_numpy()
        n, t = len(dev), len(DAYS)
        idx = {s: i for i, s in enumerate(self.serials)}
        inst = ((dev["install_date"] - START).dt.days).to_numpy()
        self.inst_day = inst
        self.installed = np.arange(t)[None, :] >= inst[:, None]
        r = days["serial"].map(idx).to_numpy()
        c = ((days["date"] - START).dt.days).to_numpy()
        self.on = np.zeros((n, t), bool)
        self.on[r, c] = True
        self.runs = np.zeros((n, t), np.int32)
        self.runs[r, c] = days["runs"].to_numpy()
        self.event = np.zeros((n, t), bool)
        self.event[r, c] = days["event"].to_numpy() == 1
        self.cnt = {}
        for code in CODES:
            a = np.zeros((n, t), np.int32)
            a[r, c] = days[code].to_numpy()
            self.cnt[code] = a
        self.month = DAYS.month.to_numpy() + 12 * (DAYS.year.to_numpy() - DAYS.year[0])
        self.age = np.arange(t)[None, :] - inst[:, None]
        self.after_k = self._after_event(K_DAYS)

    def _after_event(self, k):
        """사건 다음 날부터 k일까지"""
        out = np.zeros_like(self.event)
        for lag in range(1, k + 1):
            out[:, lag:] |= self.event[:, :-lag]
        return out

    def base(self):
        """기저율 모집단: 설치 뒤 가동일, 사건 당일과 사건 뒤 K 구간 제외"""
        return self.installed & self.on & ~self.event & ~self.after_k

    def anchors(self):
        """K30 기준 시점: 직전 K일 안에 같은 기기 사건이 없는 사건"""
        return self.event & ~self.after_k


def poisson_ci(k, level=0.95):
    a = (1 - level) / 2
    lo = chi2.ppf(a, 2 * k) / 2 if k > 0 else 0.0
    return lo, chi2.ppf(1 - a, 2 * k + 2) / 2


def code_rate_by_month(p, code, pool):
    """달별 기저율 = 기저 가동일 중 그 코드가 찍힌 날의 비율"""
    hit = (p.cnt[code] > 0) & pool
    rate = np.zeros(p.month.max() + 1)
    for m in np.unique(p.month):
        cols = p.month == m
        den = pool[:, cols].sum()
        rate[m] = hit[:, cols].sum() / den if den else 0.0
    return rate


def window_days(p, rows, cols, n):
    """기준 시점 (rows, cols) 마다 직전 n일 (당일 제외) 의 (행, 열). 관측 기간 밖은 버림"""
    rr = np.repeat(rows, n)
    cc = (cols[:, None] - np.arange(1, n + 1)[None, :]).ravel()
    keep = cc >= 0
    return rr[keep], cc[keep], np.repeat(np.arange(len(rows)), n)[keep]


def window_lift(p, rows, cols, n, rates, denom):
    """창 안 코드가 찍힌 날 / 달별 기저율로 낸 기대. denom 이 False 인 날은 분자, 분모 모두에서 뺌"""
    wr, wc, wa = window_days(p, rows, cols, n)
    use = denom[wr, wc]
    wr, wc, wa = wr[use], wc[use], wa[use]
    out = []
    for code in SCAN:
        hit = p.cnt[code][wr, wc] > 0
        obs = int(hit.sum())
        exp = float(rates[code][p.month[wc]].sum())
        lo, hi = poisson_ci(obs)
        support = int(np.unique(wa[hit]).size)
        out.append((code, obs, exp, obs / exp if exp else np.nan, lo / exp, hi / exp, support))
    return pd.DataFrame(out, columns=["code", "observed", "expected", "lift", "lift_lo", "lift_hi", "support"])
