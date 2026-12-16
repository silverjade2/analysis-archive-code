"""기기 마스터, 기기-일 가동과 사건, 사건 직전 30분 로그, 상담 생성

- 사건 (A, B) hazard 는 주행 횟수 x 기기 취약성 x 환경 난이도 x 설치 초기 x 사건 직후 재발
- 설치 초기 배수는 설치 당일이 가장 크고 몇 주에 걸쳐 1 로 내려옴
- 설치 환경 정보 (문턱 수, 공간 넓이, 바닥 카펫) 는 환경 난이도와 약하게만 이어짐
- 6월 23일 주행 업데이트 전까지는 문턱과 카펫이 hazard 를 직접 키움 (업데이트 뒤에는 없음).
  업데이트는 사건 기록 어디에도 남지 않음
- 주행 기록 건수는 주행 횟수 x 환경 난이도 x 기기별 기록 성향 (기록 성향은 사고와 무관)
- 사건 유형은 환경이 어려울수록 B (주행 실패 뒤 유저 개입) 가 많음
- 사건 직전 30분 로그는 사건과 무관하게 찍히는 기록이 대부분이고, 일부 사건만 몇 분 전에 U3 나 P1
- 상담은 사건 뒤 7일 안에 고객 성향만큼 붙음. 6월 9일부터 넘어짐 알림에 상담이 자동으로 열려 늘어남.
  사건 없는 기기에도 드물게 붙음
"""

import numpy as np
import pandas as pd
from common import CODES, DATA, DAYS, SEED, START

N_DEV = 3000
INSTALL_W = [0.32, 0.20, 0.13, 0.08, 0.07, 0.05, 0.05, 0.04, 0.03, 0.03]  # 월별 설치 비중
RUNS_MEAN = 2.4  # 가동일 주행 횟수 평균 (설치 직후)
USAGE_FLOOR, USAGE_TAU = 0.6, 120  # 사용 감소
BUSY_PHI, BUSY_SD = 0.95, 0.75  # 기기 안 활동량 흔들림 (일 단위 AR(1), 정상 sd)
BUSY_ON = 0.4

BASE_H = 0.0014  # 주행 1회당 사건 hazard (취약성 1, 난이도 1)
EARLY_AMP, EARLY_TAU = 2.0, 15.0  # 설치 초기 배수 1 + 2 exp(-경과일 / 15)
RECUR_MULT, RECUR_TAU = 6.0, 5.0
FRAILTY_K = 1.2  # 감마 shape
HARD_SD = 0.35
ENV_THR, ENV_CARPET = 0.45, 0.9  # 업데이트 전: 문턱 1개당, 카펫 있음 (log 배수)
UPDATE = pd.Timestamp("2025-06-23")  # 주행 업데이트

DRIVE_PER_RUN = 5.6
VERBOSE_SD = 0.35  # 기기별 주행 기록 성향 (lognormal sd)
TYPE_B0, TYPE_B1 = 0.55, 1.5  # P(B) = logistic(B0 + B1 log 난이도)

# 사건 직전 30분: 주행 1회 (40분) 당 기록 기대값
PER_RUN = {
    "U1": 0.06,
    "U2": 0.015,
    "U3": 0.03,
    "E1": 0.05,
    "E2": 0.02,
    "M2": 0.012,
    "V1": 0.05,
    "P1": 0.03,
    "C2": 0.012,
}
RUN_MIN, PRE_MIN = 40, 30
NEAR_P = {"U3": 0.12, "P1": 0.08}
NEAR_LAG_P = 0.13

CONSULT_P = 0.20  # 사건 뒤 7일 안 상담 (고객 성향 1)
AUTO_DATE, AUTO_P = pd.Timestamp("2025-06-09"), 0.42  # 넘어짐 알림 자동 상담 뒤
CUST_SD = 0.5
OTHER_CONSULT = 0.004  # 사건과 무관한 상담, 가동 30일당 (고객 성향 1)


def make_devices(rng):
    months = pd.date_range(START.to_period("M").to_timestamp(), periods=10, freq="MS")
    m = rng.choice(10, size=N_DEV, p=INSTALL_W)
    install = months[m] + pd.to_timedelta(rng.integers(0, 28, N_DEV), unit="D")
    install = install.where(install >= START, START + pd.to_timedelta(rng.integers(0, 5, N_DEV), unit="D"))
    hard = rng.lognormal(0, HARD_SD, N_DEV)
    lh = np.log(hard) / HARD_SD  # 표준화한 난이도
    return pd.DataFrame(
        {
            "serial": [f"R{i:05d}" for i in range(N_DEV)],
            "install_date": install,
            "thresholds": rng.poisson(np.exp(0.2 + 0.25 * lh)),
            "area": np.round(rng.lognormal(np.log(70) + 0.08 * lh, 0.35), 0).astype(int),
            "carpet": (rng.random(N_DEV) < 1 / (1 + np.exp(-(-1.0 + 0.3 * lh)))).astype(int),
            "truth_on_p": rng.beta(1.6, 1.2, N_DEV).round(3),
            "truth_usage": rng.lognormal(0, 0.6, N_DEV).round(3),
            "truth_hard": hard.round(3),
            "truth_frailty": rng.gamma(FRAILTY_K, 1 / FRAILTY_K, N_DEV).round(3),
            "truth_verbose": rng.lognormal(0, VERBOSE_SD, N_DEV).round(3),
            "truth_cust": rng.lognormal(-(CUST_SD**2) / 2, CUST_SD, N_DEV).round(3),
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
    env = np.exp(ENV_THR * dev["thresholds"].to_numpy() + ENV_CARPET * dev["carpet"].to_numpy())
    env = env / env.mean()
    upd = (UPDATE - START).days
    busy = rng.normal(0, BUSY_SD, n)
    for d in range(t):
        busy = BUSY_PHI * busy + rng.normal(0, BUSY_SD * np.sqrt(1 - BUSY_PHI**2), n)
        age = d - inst
        live = age >= 0
        on = live & (rng.random(n) < on_p * np.exp(BUSY_ON * busy))
        decay = USAGE_FLOOR + (1 - USAGE_FLOOR) * np.exp(-np.maximum(age, 0) / USAGE_TAU)
        r = np.where(on, np.maximum(1, rng.poisson(RUNS_MEAN * usage * decay * np.exp(busy - BUSY_SD**2 / 2))), 0)
        mult = frail * hard * (1 + EARLY_AMP * np.exp(-np.maximum(age, 0) / EARLY_TAU))
        mult *= 1 + RECUR_MULT * np.exp(-(d - last) / RECUR_TAU)
        if d < upd:
            mult *= env
        ev = on & (rng.random(n) < 1 - np.exp(-BASE_H * r * mult))
        last = np.where(ev, d, last)
        runs[:, d] = r
        event[:, d] = ev
    return runs, event


def make_events(dev, runs, event, rng):
    er, ec = np.nonzero(event)
    hard = dev["truth_hard"].to_numpy()[er]
    p_b = 1 / (1 + np.exp(-(TYPE_B0 + TYPE_B1 * np.log(hard))))
    op_min = runs[er, ec] * RUN_MIN
    op_start = 360 + (rng.random(len(er)) * np.maximum(1, 1020 - op_min)).astype(int)
    since_on = rng.integers(1, op_min)
    return pd.DataFrame(
        {
            "serial": dev["serial"].to_numpy()[er],
            "date": DAYS[ec],
            "minute": op_start + since_on,
            "type": np.where(rng.random(len(er)) < p_b, "B", "A"),
            "since_on": since_on,
        }
    )


def make_event_logs(ev, dev, rng):
    """사건 직전 30분 (켜진 뒤만) 로그. lag = 사건 몇 분 전"""
    inst = dev.set_index("serial").loc[ev["serial"], "install_date"].to_numpy()
    early = (ev["date"].to_numpy() - inst) < np.timedelta64(30, "D")
    span = np.minimum(PRE_MIN, ev["since_on"].to_numpy())
    parts = []
    for code, rate in PER_RUN.items():
        lam = rate * span / RUN_MIN * np.where(early & (code.startswith("U") or code == "P1"), 2.0, 1.0)
        k = rng.poisson(lam)
        i = np.repeat(np.arange(len(ev)), k)
        parts.append(pd.DataFrame({"i": i, "lag": rng.integers(1, span[i] + 1), "code": code}))
    u = rng.random(len(ev))
    lag = rng.geometric(NEAR_LAG_P, len(ev))
    lo = 0.0
    for code, q in NEAR_P.items():
        sel = np.nonzero((u >= lo) & (u < lo + q) & (lag <= span))[0]
        lo += q
        parts.append(pd.DataFrame({"i": sel, "lag": lag[sel], "code": code}))
    logs = pd.concat(parts, ignore_index=True)
    logs["serial"] = ev["serial"].to_numpy()[logs["i"]]
    logs["date"] = ev["date"].dt.strftime("%Y-%m-%d").to_numpy()[logs["i"]]
    assert set(logs["code"]) <= set(CODES)
    return logs.sort_values(["serial", "date", "lag", "code"])[["serial", "date", "lag", "code"]]


def make_consults(dev, runs, ev, rng):
    cust = dev.set_index("serial")["truth_cust"]
    p = np.where(ev["date"] >= AUTO_DATE, AUTO_P, CONSULT_P) * cust.loc[ev["serial"]].to_numpy()
    hit = rng.random(len(ev)) < np.minimum(p, 0.95)
    after = rng.integers(0, 8, len(ev))
    linked = pd.DataFrame(
        {"serial": ev["serial"][hit], "date": ev["date"][hit] + pd.to_timedelta(after[hit], unit="D")}
    )
    # 사건과 무관한 상담
    lam = OTHER_CONSULT / 30 * (runs > 0) * dev["truth_cust"].to_numpy()[:, None]
    r, c = np.nonzero(rng.random(runs.shape) < lam)
    other = pd.DataFrame({"serial": dev["serial"].to_numpy()[r], "date": DAYS[c]})
    out = pd.concat([linked, other], ignore_index=True)
    out = out[out["date"] < DAYS[-1] + pd.Timedelta(days=1)]
    return out.sort_values(["serial", "date"], kind="stable")


def main():
    rng = np.random.default_rng(SEED)
    dev = make_devices(rng)
    runs, event = simulate(dev, rng)
    ev = make_events(dev, runs, event, rng)
    logs = make_event_logs(ev, dev, rng)
    consults = make_consults(dev, runs, ev, rng)

    rows, cols = np.nonzero(runs > 0)
    verbose = dev["truth_verbose"].to_numpy()[rows]
    hard = dev["truth_hard"].to_numpy()[rows]
    days = pd.DataFrame(
        {
            "serial": dev["serial"].to_numpy()[rows],
            "date": DAYS[cols].strftime("%Y-%m-%d"),
            "runs": runs[rows, cols],
            "event": event[rows, cols].astype(int),
            "drive_logs": rng.poisson(runs[rows, cols] * DRIVE_PER_RUN * hard * verbose),
        }
    )
    DATA.mkdir(parents=True, exist_ok=True)
    out = dev.copy()
    out["install_date"] = out["install_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(DATA / "devices.csv", index=False)
    days.to_csv(DATA / "device_days.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    ev["date"] = ev["date"].dt.strftime("%Y-%m-%d")
    ev.to_csv(DATA / "events.csv", index=False)
    logs.to_csv(DATA / "event_logs.csv", index=False)
    consults.assign(date=consults["date"].dt.strftime("%Y-%m-%d")).to_csv(DATA / "consults.csv", index=False)
    print(f"기기 {len(dev):,}, 가동일 {len(days):,}, 사건 {len(ev):,}")
    print(f"사건 직전 로그 {len(logs):,}, 상담 {len(consults):,}")


if __name__ == "__main__":
    main()
