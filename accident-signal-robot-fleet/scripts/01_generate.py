"""기기 마스터와 기기-일 로그 생성

- 가동한 날마다 주행 횟수가 있고, 로그 대부분은 주행 횟수에 비례 (주행 기록, 유저 조작, 기능 정지)
- 사건 (A, B) hazard 는 주행 횟수 x 기기 취약성 x 환경 난이도 x 설치 첫 30일 x 사건 직후 재발
- 환경 난이도는 기기마다 고정. 주행 기록 비율과 사건 hazard 를 함께 올림
- 설치 첫 30일은 유저 조작 로그도 많음. U2 는 4월부터 기록 조건이 바뀌어 4배로 찍힘
- 통신 오류 C1 은 소수 기기에만 몰려서 찍힘
- 진짜 전조는 M1 하나: 사건 일부의 직전 7일에만 M1 을 더함
- 배터리 경고 E1, E2 는 주행 횟수에만 비례 (설치 초기, 환경 난이도와 무관)
- 분 단위: 가동일마다 켜진 시간대가 있고, 주행 기록을 뺀 로그와 사건 시각은 그 안에 고르게 놓임.
  사건 일부는 몇 분 전에 U3 나 P1 중 하나가 같이 찍힘 (사건 당일 로그에 더해짐)
"""

import numpy as np
import pandas as pd
from common import CODES, DATA, DAYS, MINUTE_CODES, SEED, START

N_DEV = 3000
INSTALL_W = [0.32, 0.20, 0.13, 0.08, 0.07, 0.05, 0.05, 0.04, 0.03, 0.03]  # 월별 설치 비중
RUNS_MEAN = 2.4  # 가동일 주행 횟수 평균 (설치 직후)
USAGE_FLOOR, USAGE_TAU = 0.6, 120  # 사용 감소
BUSY_PHI, BUSY_SD = 0.95, 0.75  # 기기 안 활동량 흔들림 (일 단위 AR(1), 정상 sd)
BUSY_ON = 0.4  # 바쁜 때는 켜는 날도 많음

BASE_H = 0.0015  # 주행 1회당 사건 hazard (취약성 1, 난이도 1)
EARLY_MULT = 2.2
RECUR_MULT, RECUR_TAU = 3.0, 4.0
FRAILTY_K = 0.6  # 감마 shape
HARD_SD = 0.35  # 환경 난이도 lognormal sd

# 주행 1회당 로그 기대값
PER_RUN = {
    "N1": 2.6, "N2": 1.3, "N3": 1.0, "N4": 0.7,
    "U1": 0.06, "U2": 0.015, "U3": 0.03,
    "M1": 0.0004, "M2": 0.012, "V1": 0.05, "P1": 0.03,
    "C2": 0.012,
}  # fmt: skip
# 가동일당 로그 기대값 (주행과 무관)
PER_DAY = {"F1": 0.006, "F2": 0.004, "F3": 0.003, "F4": 0.002, "F5": 0.0015, "F6": 0.001}
EARLY_USER = 2.0  # 설치 첫 30일 유저 조작, 일시 정지 배수
U2_STEP = pd.Timestamp("2025-04-01")
BURST_DEV, BURST_DAY, BURST_N = 0.06, 0.25, 35  # C1: 기기 비중, 그 기기의 몰림 날 비중, 그날 평균 건수

PRE_P = 0.006  # 사건 중 직전 7일에 M1 이 앞서는 비중 (진짜 전조)
PRE_DAY_P = 0.6

BATTERY = {"E1": 0.05, "E2": 0.02}  # 주행 1회당

# 분 단위
DAY_START, DAY_END = 360, 1380  # 켜진 시간대가 들어가는 범위 (06:00 ~ 23:00)
RUN_MIN = 40  # 주행 1회 길이 (분)
NEAR_P = {"U3": 0.12, "P1": 0.08}  # 사건 몇 분 전에 같이 찍히는 비중
NEAR_LAG_P = 0.13  # 몇 분 전인지 (기하분포)


def make_devices(rng):
    months = pd.date_range(START.to_period("M").to_timestamp(), periods=10, freq="MS")
    m = rng.choice(10, size=N_DEV, p=INSTALL_W)
    install = months[m] + pd.to_timedelta(rng.integers(0, 28, N_DEV), unit="D")
    install = install.where(install >= START, START + pd.to_timedelta(rng.integers(0, 5, N_DEV), unit="D"))
    return pd.DataFrame(
        {
            "serial": [f"R{i:05d}" for i in range(N_DEV)],
            "install_date": install,
            "truth_on_p": rng.beta(1.6, 1.2, N_DEV).round(3),
            "truth_usage": rng.lognormal(0, 0.6, N_DEV).round(3),
            "truth_hard": rng.lognormal(0, HARD_SD, N_DEV).round(3),
            "truth_frailty": rng.gamma(FRAILTY_K, 1 / FRAILTY_K, N_DEV).round(3),
            "truth_burst": (rng.random(N_DEV) < BURST_DEV).astype(int),
        }
    )


def simulate(dev, rng):
    n, t = len(dev), len(DAYS)
    inst = ((dev["install_date"] - START).dt.days).to_numpy()
    on_p = dev["truth_on_p"].to_numpy()
    usage = dev["truth_usage"].to_numpy()
    hard = dev["truth_hard"].to_numpy()
    frail = dev["truth_frailty"].to_numpy()
    runs = np.zeros((n, t), np.int32)
    event = np.zeros((n, t), bool)
    last = np.full(n, -10_000)
    busy = rng.normal(0, BUSY_SD, n)
    for d in range(t):
        busy = BUSY_PHI * busy + rng.normal(0, BUSY_SD * np.sqrt(1 - BUSY_PHI**2), n)
        age = d - inst
        live = age >= 0
        on = live & (rng.random(n) < on_p * np.exp(BUSY_ON * busy))
        decay = USAGE_FLOOR + (1 - USAGE_FLOOR) * np.exp(-np.maximum(age, 0) / USAGE_TAU)
        r = np.where(on, np.maximum(1, rng.poisson(RUNS_MEAN * usage * decay * np.exp(busy - BUSY_SD**2 / 2))), 0)
        mult = frail * hard * np.where(age < 30, EARLY_MULT, 1.0)
        mult *= 1 + RECUR_MULT * np.exp(-(d - last) / RECUR_TAU)
        ev = on & (rng.random(n) < 1 - np.exp(-BASE_H * r * mult))
        last = np.where(ev, d, last)
        runs[:, d] = r
        event[:, d] = ev
    return runs, event


def make_logs(dev, runs, event, rng):
    n, t = runs.shape
    on = runs > 0
    inst = ((dev["install_date"] - START).dt.days).to_numpy()
    early = (np.arange(t)[None, :] - inst[:, None]) < 30
    hard = dev["truth_hard"].to_numpy()[:, None]
    cnt = {}
    for code, rate in PER_RUN.items():
        lam = runs * rate
        if code.startswith("N"):
            lam = lam * hard
        if code.startswith("U") or code == "P1":
            lam = lam * np.where(early, EARLY_USER, 1.0)
        if code == "U2":
            lam = lam * np.where(DAYS >= U2_STEP, 4.0, 1.0)[None, :]
        cnt[code] = rng.poisson(lam)
    for code, rate in PER_DAY.items():
        cnt[code] = rng.poisson(rate * on)
    burst = dev["truth_burst"].to_numpy()[:, None] == 1
    burst_day = burst & on & (rng.random((n, t)) < BURST_DAY)
    cnt["C1"] = rng.poisson(np.where(burst_day, BURST_N, 0.002 * on))
    cnt["ACC"] = np.where(event, 1 + rng.poisson(0.5, (n, t)), 0)

    # 진짜 전조: 사건 일부의 직전 7일 가동일에 M1
    rows, cols = np.nonzero(event)
    pre = rng.random(len(rows)) < PRE_P
    for r, c in zip(rows[pre], cols[pre]):
        days = [d for d in range(max(0, c - 7), c) if on[r, d]]
        hit = [d for d in days if rng.random() < PRE_DAY_P] or days[-1:]
        for d in hit:
            cnt["M1"][r, d] += 1 + rng.poisson(1.0)
    for code, rate in BATTERY.items():
        cnt[code] = rng.poisson(runs * rate)
    truth = pd.DataFrame(
        {"serial": dev["serial"].to_numpy()[rows], "date": DAYS[cols], "truth_precursor": pre.astype(int)}
    )
    return {k: np.where(on, v, 0) for k, v in cnt.items()}, truth


def make_minutes(runs, event, cnt, rng):
    """켜진 시간대, 사건 시각, 로그 시각 (분). 사건 직전 동반 기록은 cnt 에도 더함"""
    on = runs > 0
    op_min = runs * RUN_MIN
    span = np.maximum(1, DAY_END - DAY_START - op_min)
    op_start = np.where(on, DAY_START + (rng.random(runs.shape) * span).astype(int), -1)
    er, ec = np.nonzero(event)
    ev_min = op_start[er, ec] + rng.integers(1, op_min[er, ec])
    parts = []
    for code in MINUTE_CODES:
        r, c = np.nonzero(cnt[code])
        k = cnt[code][r, c]
        r, c = np.repeat(r, k), np.repeat(c, k)
        m = op_start[r, c] + rng.integers(0, op_min[r, c])
        parts.append((r, c, m, code, 0))
    # 사건마다 동반 기록은 많아야 하나 (U3 또는 P1)
    u = rng.random(len(er))
    lag = rng.geometric(NEAR_LAG_P, len(er))
    lo = 0.0
    for code, q in NEAR_P.items():
        sel = (u >= lo) & (u < lo + q) & (lag <= ev_min - op_start[er, ec])
        lo += q
        np.add.at(cnt[code], (er[sel], ec[sel]), 1)
        parts.append((er[sel], ec[sel], ev_min[sel] - lag[sel], code, 1))
    logs = pd.concat(
        [pd.DataFrame({"row": r, "col": c, "minute": m, "code": code, "truth_near": t}) for r, c, m, code, t in parts]
    )
    event_min = np.full(runs.shape, -1)
    event_min[er, ec] = ev_min
    return op_start, op_min, event_min, logs.sort_values(["row", "col", "minute", "code"], kind="stable")


def main():
    rng = np.random.default_rng(SEED)
    dev = make_devices(rng)
    runs, event = simulate(dev, rng)
    cnt, truth = make_logs(dev, runs, event, rng)
    op_start, op_min, event_min, logs = make_minutes(runs, event, cnt, rng)

    rows, cols = np.nonzero(runs > 0)
    days = pd.DataFrame(
        {
            "serial": dev["serial"].to_numpy()[rows],
            "date": DAYS[cols].strftime("%Y-%m-%d"),
            "runs": runs[rows, cols],
            "event": event[rows, cols].astype(int),
            "op_start": op_start[rows, cols],
            "op_min": op_min[rows, cols],
            "event_min": event_min[rows, cols],
        }
    )
    for code in CODES:
        days[code] = cnt[code][rows, cols]

    DATA.mkdir(parents=True, exist_ok=True)
    out = dev.copy()
    out["install_date"] = out["install_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(DATA / "devices.csv", index=False)
    days.to_csv(DATA / "device_days.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    truth["date"] = truth["date"].dt.strftime("%Y-%m-%d")
    truth.to_csv(DATA / "events_truth.csv", index=False)
    logs.insert(0, "serial", dev["serial"].to_numpy()[logs.pop("row")])
    logs.insert(1, "date", DAYS[logs.pop("col")].strftime("%Y-%m-%d"))
    logs.to_csv(DATA / "minute_logs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(
        f"기기 {len(dev):,}, 가동일 {len(days):,}, 사건 {int(event.sum()):,}, "
        f"전조 넣은 사건 {int(truth['truth_precursor'].sum())}, 분 단위 로그 {len(logs):,}"
    )


if __name__ == "__main__":
    main()
