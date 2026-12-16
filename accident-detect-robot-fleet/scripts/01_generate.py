"""기기 마스터, 기기-일 가동 구간, 넘어짐 계열 알림, 설정 이력 생성

가동: 가동일마다 아침에 켜서 밤에 끄는 구간 (기기마다 시각이 다르고, 10% 는 종일 가동). 주행은 그 안에서 40분씩.
넘어지거나 전원이 꺼진 동안은 가동 구간에서 빠짐. 꺼 둔 시간 (켜기 전, 끈 뒤) 에는 알림이 나지 않음

알림을 만드는 다섯 갈래 (truth_kind, 05 평가만 읽음)
- 넘어짐: 주행 중. 누가 세워 줄 때까지 멈춤 (밤이면 아침까지). 위험 자리가 있는 기기는 절반이 그 자리
- 기울어짐: 주행 중 기울었다가 대부분 바로 섬. 일부는 걸려서 스스로 빠져나오거나 (1 ~ 5분)
  누가 빼 줄 때까지 멈춤. 위험 자리가 있는 기기는 대부분 그 자리. 감지 기준이 바뀌면 늘고 줆
- 도킹 오감지: 일부 기기가 스테이션에서 충전, 대기 중에 냄, 1분 안 복귀. 감지 기준이 바뀌면 늘고 줆
- 사람 조작: 깨어 있는 시간에 사람이 들어 옮김. 주행 중이면 그 자리, 아니면 대부분 스테이션.
  들림 코드가 많고, 일부는 옮긴 뒤 전원을 꺼 둠
- 센서 오류: 하루 두 시간 안에 같은 자리에서 여러 번, 1분 안 복귀

설정 이력에는 날짜, 항목, 이전, 이후만 있고 바꾼 이유는 없다. 관제 알림 등급 변경은 로그에 영향이 없다
"""

import numpy as np
import pandas as pd
from common import DATA, DAYS, FALL, LIFT, SEED, START

N_DEV = 3000
INSTALL_W = [0.32, 0.20, 0.13, 0.08, 0.07, 0.05, 0.05, 0.04, 0.03, 0.03]  # 월별 설치 비중
RUNS_MEAN = 2.4  # 가동일 주행 횟수 평균 (설치 직후)
USAGE_FLOOR, USAGE_TAU = 0.6, 120  # 사용 감소
BUSY_PHI, BUSY_SD = 0.95, 0.75  # 기기 안 활동량 흔들림 (일 단위 AR(1), 정상 sd)
BUSY_ON = 0.4

ON_START, ON_END, ON_SD, DAY_SD = 510, 1290, (60, 75), 30  # 켜는 시각 8시 30분, 끄는 시각 21시 30분
ALWAYS_ON = 0.10
RUN_LEN = 40  # 주행 1회 (분)
NIGHT_LO, NIGHT_HI, WAKE = 420, 1320, 450  # 22시 ~ 7시는 사람이 자는 시간, 7시 30분에 일어남
STUCK_DAY = 150  # 낮에 넘어지면 세워 줄 때까지 중앙값 (분), 집을 비운 때가 많음

FRAILTY_K, HARD_SD = 1.2, 0.35
FALL_P = 0.0025  # 주행 1회당 넘어짐 (취약성 1, 난이도 1)
SPOT_RATE = 0.45  # 위험 자리 수 ~ Poisson(0.45 x 난이도), 3곳까지
FALL_AT_SPOT, TILT_AT_SPOT = 0.5, 0.7
TILT_RATE, TILT_SD, TILT_SPOT_X = 0.004, 0.6, 2.0  # 주행 1회당 기울어짐, 위험 자리가 있으면 2배
TILT_MIX = [0.80, 0.10, 0.10]  # 기울어짐: 바로 섬, 걸렸다 스스로 빠져나옴 (1 ~ 5분), 누가 빼 줄 때까지 멈춤
DOCK_SHARE, DOCK_RATE = 0.10, 0.03  # 도킹 오감지 기기 비율, 가동일당
PICK_RATE, PICK_SD, PICK_LIFT = 0.03, 0.7, 0.75  # 사람 조작 가동일당, 들림 코드 비율
PICK_MIX = [0.55, 0.35, 0.10]  # 1분 안 내려놓음, 1 ~ 5분, 전원 꺼 둠
GLITCH_P, GLITCH_K = 0.0006, 5  # 센서 오류 가동일당, 건수 = 3 + Poisson(5)

# 설정 이력: 날짜, 항목, 이전, 이후, 기울어짐 배수, 도킹 오감지 배수 (배수는 로그에만 남고 이력에는 없음)
SETTINGS = [
    ("2025-03-17", "넘어짐 감지 기준", "v1", "v2", 1.6, 1.3),
    ("2025-05-19", "관제 알림 등급 (넘어짐)", "2등급", "1등급", 1.0, 1.0),
    ("2025-07-14", "넘어짐 감지 기준", "v2", "v3", 8.0, 4.0),
    ("2025-09-22", "넘어짐 감지 기준", "v3", "v4", 0.75, 1.0),
]


def make_devices(rng):
    months = pd.date_range(START.to_period("M").to_timestamp(), periods=10, freq="MS")
    m = rng.choice(10, size=N_DEV, p=INSTALL_W)
    install = months[m] + pd.to_timedelta(rng.integers(0, 28, N_DEV), unit="D")
    install = install.where(install >= START, START + pd.to_timedelta(rng.integers(0, 5, N_DEV), unit="D"))
    hard = rng.lognormal(0, HARD_SD, N_DEV)
    on0 = np.clip(rng.normal(ON_START, ON_SD[0], N_DEV), 300, 720)
    on1 = np.clip(rng.normal(ON_END, ON_SD[1], N_DEV), on0 + 240, 1439)
    always = rng.random(N_DEV) < ALWAYS_ON
    return pd.DataFrame(
        {
            "serial": [f"R{i:05d}" for i in range(N_DEV)],
            "install_date": install,
            "area": np.round(rng.lognormal(np.log(70), 0.35, N_DEV), 0).astype(int),
            "truth_on_p": rng.beta(1.6, 1.2, N_DEV).round(3),
            "truth_usage": rng.lognormal(0, 0.6, N_DEV).round(3),
            "truth_on_start": np.where(always, 0, np.round(on0)).astype(int),
            "truth_on_end": np.where(always, 1440, np.round(on1)).astype(int),
            "truth_hard": hard.round(3),
            "truth_frailty": rng.gamma(FRAILTY_K, 1 / FRAILTY_K, N_DEV).round(3),
            "truth_spots": np.minimum(rng.poisson(SPOT_RATE * hard), 3),
            "truth_tilt": rng.lognormal(-(TILT_SD**2) / 2, TILT_SD, N_DEV).round(3),
            "truth_dock": (rng.random(N_DEV) < DOCK_SHARE).astype(int),
            "truth_person": rng.lognormal(-(PICK_SD**2) / 2, PICK_SD, N_DEV).round(3),
        }
    )


def make_spots(dev, rng):
    radius = np.sqrt(dev["area"].to_numpy() / np.pi)
    i = np.repeat(np.arange(len(dev)), dev["truth_spots"].to_numpy())
    r = rng.uniform(1.0, radius[i])
    a = rng.uniform(0, 2 * np.pi, len(i))
    return pd.DataFrame({"dev": i, "x": (r * np.cos(a)).round(2), "y": (r * np.sin(a)).round(2)})


def simulate_days(dev, rng):
    n, t = len(dev), len(DAYS)
    inst = ((dev["install_date"] - START).dt.days).to_numpy()
    on_p = dev["truth_on_p"].to_numpy()
    usage = dev["truth_usage"].to_numpy()
    runs = np.zeros((n, t), np.int32)
    busy = rng.normal(0, BUSY_SD, n)
    for d in range(t):
        busy = BUSY_PHI * busy + rng.normal(0, BUSY_SD * np.sqrt(1 - BUSY_PHI**2), n)
        age = d - inst
        on = (age >= 0) & (rng.random(n) < on_p * np.exp(BUSY_ON * busy))
        decay = USAGE_FLOOR + (1 - USAGE_FLOOR) * np.exp(-np.maximum(age, 0) / USAGE_TAU)
        r = np.where(on, np.maximum(1, rng.poisson(RUNS_MEAN * usage * decay * np.exp(busy - BUSY_SD**2 / 2))), 0)
        runs[:, d] = r
    return runs


def schedule(dev, runs, rng):
    """가동일마다 가동 구간과 그 안의 주행"""
    rows, cols = np.nonzero(runs > 0)
    s0 = dev["truth_on_start"].to_numpy()[rows]
    s1 = dev["truth_on_end"].to_numpy()[rows]
    always = (s0 == 0) & (s1 == 1440)
    a = np.where(always, 0, np.clip(np.round(s0 + rng.normal(0, DAY_SD, len(rows))), 0, 1300)).astype(int)
    b = np.where(always, 1440, np.clip(np.round(s1 + rng.normal(0, DAY_SD, len(rows))), a + 120, 1440)).astype(int)
    win = pd.DataFrame({"dev": rows, "day": cols, "t0": cols * 1440 + a, "t1": cols * 1440 + b})
    r = runs[rows, cols]
    g = np.repeat(np.arange(len(rows)), r)
    start = win["t0"].to_numpy()[g] + (rng.random(len(g)) * (b - a - RUN_LEN)[g]).astype(int)
    run = pd.DataFrame({"dev": rows[g], "day": cols[g], "t0": start, "t1": start + RUN_LEN})
    return win, run.sort_values(["dev", "t0"], kind="stable").reset_index(drop=True)


def sens(day, col):
    """그날의 감지 배수 (설정 변경이 쌓인 값)"""
    m = np.ones(len(day))
    for s in SETTINGS:
        d0 = (pd.Timestamp(s[0]) - START).days
        m = np.where(day >= d0, m * s[col], m)
    return m


def place(dev_i, radius, spots_of, at_spot_p, jitter, rng):
    """위험 자리가 있으면 at_spot_p 확률로 그 자리 (jitter), 아니면 집 안 아무 곳"""
    n = len(dev_i)
    rr = radius[dev_i] * np.sqrt(rng.random(n))
    a = rng.uniform(0, 2 * np.pi, n)
    x, y = rr * np.cos(a), rr * np.sin(a)
    for j, i in enumerate(dev_i):
        sp = spots_of.get(i)
        if sp is not None and rng.random() < at_spot_p:
            sx, sy = sp[rng.integers(0, len(sp))]
            x[j], y[j] = sx + rng.normal(0, jitter), sy + rng.normal(0, jitter)
    return x, y


def at_station(n, jitter, rng):
    return rng.normal(0, jitter, n), rng.normal(0, jitter, n)


def find(seg, dev_i, t):
    """(기기, 시각) 이 들어 있는 구간의 행 번호, 없으면 -1. seg 는 (dev, t0) 순"""
    key = seg["dev"].to_numpy() * 10**7 + seg["t0"].to_numpy()
    j = np.searchsorted(key, dev_i * 10**7 + t, side="right") - 1
    jj = np.maximum(j, 0)
    ok = (j >= 0) & (seg["dev"].to_numpy()[jj] == dev_i) & (t < seg["t1"].to_numpy()[jj])
    return np.where(ok, j, -1)


def cut(seg, blocks, drop_inside):
    """멈춘 동안을 구간에서 뺌. drop_inside 면 그 동안 시작하는 구간 (주행) 은 통째로 없앰"""
    by_dev = {d: g[["t0", "t1"]].to_numpy() for d, g in blocks.groupby("dev")}
    hit = seg["dev"].isin(by_dev).to_numpy()
    pieces = [seg[~hit]]
    for d, g in seg[hit].groupby("dev"):
        rows = g[["day", "t0", "t1"]].to_numpy().tolist()
        for b0, b1 in by_dev[d]:
            new = []
            for day, s0, s1 in rows:
                if s1 <= b0 or s0 >= b1:
                    new.append([day, s0, s1])
                elif drop_inside and s0 >= b0:
                    continue
                else:
                    if s0 < b0:
                        new.append([day, s0, b0])
                    if s1 > b1 and not drop_inside:
                        new.append([day, b1, s1])
            rows = new
        pieces.append(pd.DataFrame(rows, columns=["day", "t0", "t1"]).assign(dev=d))
    out = pd.concat(pieces, ignore_index=True)[["dev", "day", "t0", "t1"]]
    return out.sort_values(["dev", "t0"], kind="stable").reset_index(drop=True)


def stuck_minutes(t, rng):
    """넘어진 뒤 누가 세워 줄 때까지 (분). 자는 시간이면 아침까지"""
    clock = t % 1440
    day = rng.lognormal(np.log(STUCK_DAY), 1.0, len(t))
    to_wake = np.where(clock >= NIGHT_HI, 1440 - clock + WAKE, WAKE - clock)
    night = (clock < NIGHT_LO) | (clock >= NIGHT_HI)
    return np.where(night, to_wake + rng.lognormal(np.log(30), 0.6, len(t)), day)


def frame(dev_i, t, code, x, y, state, rec, kind):
    return pd.DataFrame({"dev": dev_i, "t": t, "code": code, "x": x, "y": y, "state": state, "rec": rec, "kind": kind})


def make_alerts(dev, runs, rng):
    radius = np.sqrt(dev["area"].to_numpy() / np.pi)
    spots = make_spots(dev, rng)
    spots_of = {i: g[["x", "y"]].to_numpy() for i, g in spots.groupby("dev")}
    frail = dev["truth_frailty"].to_numpy()
    hard = dev["truth_hard"].to_numpy()
    win, run = schedule(dev, runs, rng)
    on_win = win.copy()  # 켜 둔 구간 (넘어짐, 전원 끔으로 빼기 전)
    parts = []

    # 넘어짐: 주행 중. 세워 줄 때까지 가동이 멈춤
    p = 1 - np.exp(-FALL_P * frail[run["dev"]] * hard[run["dev"]])
    f = run[rng.random(len(run)) < p]
    fd = f["dev"].to_numpy()
    ft = f["t0"].to_numpy() + rng.integers(1, RUN_LEN, len(f))
    frec = stuck_minutes(ft, rng)
    x, y = place(fd, radius, spots_of, FALL_AT_SPOT, 0.12, rng)
    parts.append(frame(fd, ft, FALL, x, y, "주행", frec, "넘어짐"))
    blocks = [pd.DataFrame({"dev": fd, "t0": ft, "t1": ft + np.round(frec).astype(int)})]

    # 사람 조작: 깨어 있는 시간, 주행 중이면 그 자리, 아니면 대부분 스테이션
    on_r, on_c = np.nonzero(runs > 0)
    k = rng.poisson(PICK_RATE * dev["truth_person"].to_numpy()[on_r])
    di, dd = np.repeat(on_r, k), np.repeat(on_c, k)
    t = dd * 1440 + rng.integers(480, NIGHT_HI, len(di))
    driving = find(run, di, t) >= 0
    x, y = place(di, radius, {}, 0, 0, rng)
    sx, sy = at_station(len(di), 0.15, rng)
    home = ~driving & (rng.random(len(di)) < 0.8)
    x, y = np.where(home, sx, x), np.where(home, sy, y)
    state = np.where(driving, "주행", np.where(home & (rng.random(len(di)) < 0.5), "충전", "대기"))
    u = rng.random(len(di))
    rec = np.select(
        [u < PICK_MIX[0], u < PICK_MIX[0] + PICK_MIX[1]],
        [rng.uniform(0.1, 0.95, len(di)), rng.uniform(1.0, 5.0, len(di))],
        rng.lognormal(np.log(180), 0.7, len(di)),
    )
    code = np.where(rng.random(len(di)) < PICK_LIFT, LIFT, FALL)
    parts.append(frame(di, t, code, x, y, state, rec, "사람 조작"))
    off = rec > 5
    blocks.append(pd.DataFrame({"dev": di[off], "t0": t[off], "t1": t[off] + np.round(rec[off]).astype(int)}))

    blocks = pd.concat(blocks, ignore_index=True)
    win = cut(win, blocks, drop_inside=False)
    run = cut(run, blocks, drop_inside=True)

    # 기울어짐: 남은 주행 위에서, 감지 기준을 따라 늘고 줆
    dv = run["dev"].to_numpy()
    lam = TILT_RATE * dev["truth_tilt"].to_numpy()[dv] * np.where(dev["truth_spots"].to_numpy()[dv] > 0, TILT_SPOT_X, 1)
    k = rng.poisson(lam * sens(run["day"].to_numpy(), 4))
    ri = np.repeat(np.arange(len(run)), k)
    span = np.maximum(1, (run["t1"] - run["t0"]).to_numpy()[ri])
    t = run["t0"].to_numpy()[ri] + (rng.random(len(ri)) * span).astype(int)
    x, y = place(dv[ri], radius, spots_of, TILT_AT_SPOT, 0.12, rng)
    u = rng.random(len(ri))
    rec = np.select(
        [u < TILT_MIX[0], u < TILT_MIX[0] + TILT_MIX[1]],
        [rng.uniform(0.05, 0.95, len(ri)), rng.uniform(1.0, 5.0, len(ri))],
        stuck_minutes(t, rng),
    )
    parts.append(frame(dv[ri], t, FALL, x, y, "주행", rec, "기울어짐"))
    stall = rec > 5  # 걸려서 누가 빼 줄 때까지 멈춘 동안도 가동에서 뺌
    blocks = pd.DataFrame({"dev": dv[ri][stall], "t0": t[stall], "t1": t[stall] + np.round(rec[stall]).astype(int)})
    win = cut(win, blocks, drop_inside=False)
    run = cut(run, blocks, drop_inside=True)

    # 도킹 오감지: 해당 기기만, 주행 중이 아닐 때 스테이션에서
    dock = dev["truth_dock"].to_numpy()[on_r] == 1
    k = rng.poisson(DOCK_RATE * sens(on_c, 5) * dock)
    di, dd = np.repeat(on_r, k), np.repeat(on_c, k)
    t = dd * 1440 + rng.integers(0, 1440, len(di))
    keep = find(run, di, t) < 0
    di, t = di[keep], t[keep]
    x, y = at_station(len(di), 0.08, rng)
    state = np.where(rng.random(len(di)) < 0.6, "충전", "대기")
    parts.append(frame(di, t, FALL, x, y, state, rng.uniform(0.05, 0.95, len(di)), "도킹 오감지"))

    # 센서 오류: 하루 두 시간 안에 같은 자리에서 여러 번
    hit = rng.random(len(on_r)) < GLITCH_P
    gr, gc = on_r[hit], on_c[hit]
    n = 3 + rng.poisson(GLITCH_K, len(gr))
    station = rng.random(len(gr)) < 0.5
    gx, gy = place(gr, radius, {}, 0, 0, rng)
    gx, gy = np.where(station, 0.0, gx), np.where(station, 0.0, gy)
    w0 = rng.integers(0, 1300, len(gr))
    gi = np.repeat(np.arange(len(gr)), n)
    t = gc[gi] * 1440 + w0[gi] + rng.integers(0, 120, len(gi))
    state = np.where(find(run, gr[gi], t) >= 0, "주행", np.where(station[gi], "충전", "대기"))
    x, y = gx[gi] + rng.normal(0, 0.05, len(gi)), gy[gi] + rng.normal(0, 0.05, len(gi))
    parts.append(frame(gr[gi], t, FALL, x, y, state, rng.uniform(0.05, 0.95, len(gi)), "센서 오류"))

    al = pd.concat(parts, ignore_index=True)
    al = al[find(on_win, al["dev"].to_numpy(), al["t"].to_numpy()) >= 0]
    al = al[(al["t"] >= 0) & (al["t"] < len(DAYS) * 1440)]
    return al, win, spots


def main():
    rng = np.random.default_rng(SEED)
    dev = make_devices(rng)
    runs = simulate_days(dev, rng)
    al, win, spots = make_alerts(dev, runs, rng)
    serial = dev["serial"].to_numpy()

    DATA.mkdir(parents=True, exist_ok=True)
    gz = {"method": "gzip", "mtime": 0}
    out = dev.copy()
    out["install_date"] = out["install_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(DATA / "devices.csv", index=False)
    rows, cols = np.nonzero(runs > 0)
    days = pd.DataFrame({"serial": serial[rows], "date": DAYS[cols].strftime("%Y-%m-%d"), "runs": runs[rows, cols]})
    days.to_csv(DATA / "device_days.csv.gz", index=False, compression=gz)
    op = pd.DataFrame(
        {
            "serial": serial[win["dev"]],
            "date": DAYS[win["day"]].strftime("%Y-%m-%d"),
            "start": (win["t0"] - win["day"] * 1440).to_numpy(),
            "minutes": (win["t1"] - win["t0"]).to_numpy(),
        }
    )
    op.to_csv(DATA / "operation.csv.gz", index=False, compression=gz)
    a = pd.DataFrame(
        {
            "serial": serial[al["dev"]],
            "date": DAYS[al["t"].to_numpy() // 1440].strftime("%Y-%m-%d"),
            "minute": al["t"].to_numpy() % 1440,
            "code": al["code"].to_numpy(),
            "x": al["x"].round(2).to_numpy(),
            "y": al["y"].round(2).to_numpy(),
            "state": al["state"].to_numpy(),
            "recover_min": al["rec"].round(2).to_numpy(),
            "truth_kind": al["kind"].to_numpy(),
        }
    ).sort_values(["serial", "date", "minute", "code"], kind="stable")
    a.to_csv(DATA / "alerts.csv.gz", index=False, compression=gz)
    pd.DataFrame([s[:4] for s in SETTINGS], columns=["date", "item", "before", "after"]).to_csv(
        DATA / "settings_history.csv", index=False
    )
    spots.assign(serial=serial[spots["dev"]])[["serial", "x", "y"]].to_csv(DATA / "spots_truth.csv", index=False)
    print(f"기기 {len(dev):,}, 가동일 {len(days):,}, 가동 구간 {len(op):,}, 알림 {len(a):,}")
    print(a["truth_kind"].value_counts().to_string())


if __name__ == "__main__":
    main()
