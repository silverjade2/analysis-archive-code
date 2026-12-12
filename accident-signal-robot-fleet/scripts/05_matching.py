"""사건 창과 매칭 대조 창의 비교

- 창 = 기준 시점 직전 7일. 대조 = 다음 7일 안에 사건이 없는 기저 가동일의 직전 7일
- 매칭을 강하게 할수록 1로 내려가는 코드는 활동량 효과로 읽음
- 주행 이상: 노출 (주행 횟수) 과 이상 (주행 1회당 주행 기록) 을 나누고, 기기 자기 기준 변화도 봄
"""

import numpy as np
import pandas as pd
from common import CODE_NAME, DRIVE_CODES, EARLY_DAYS, RES, SCAN, SEED, Panel

N_BOOT = 200
TOP_Q = 0.8  # 주행 이상: 대조 상위 20% 구간에 드는 비율의 비
C_SMOOTH = 0.5  # 자기 기준 변화의 0 나눔 방지


def rolling_sum(a, n, lag=1):
    """t 마다 [t - lag - n + 1, t - lag] 합"""
    c = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1)
    t = np.arange(a.shape[1])
    hi = np.clip(t - lag + 1, 0, len(t))
    lo = np.clip(t - lag - n + 1, 0, len(t))
    return c[:, hi] - c[:, lo]


def windows(p):
    w = {"runs7": rolling_sum(p.runs, 7), "on7": rolling_sum(p.on.astype(int), 7)}
    for code in SCAN:
        w[code] = rolling_sum((p.cnt[code] > 0).astype(int), 7) > 0
    drive = sum(p.cnt[c] for c in DRIVE_CODES)
    d7, d28 = rolling_sum(drive, 7), rolling_sum(drive, 28, lag=8)
    r7, r28 = w["runs7"], rolling_sum(p.runs, 28, lag=8)
    on28 = rolling_sum(p.on.astype(int), 28, lag=8)
    with np.errstate(divide="ignore", invalid="ignore"):
        w["drive_per_run"] = np.where(r7 > 0, d7 / r7, np.nan)
        prior = np.where((r28 > 0) & (on28 >= 7), d28 / r28, np.nan)
        w["drive_per_run_change"] = (w["drive_per_run"] + C_SMOOTH) / (prior + C_SMOOTH)
        w["runs_change"] = np.where(on28 >= 7, (r7 / 7 + C_SMOOTH) / (r28 / 28 + C_SMOOTH), np.nan)
    return w


def frame(p, w, rows, cols):
    f = pd.DataFrame({k: v[rows, cols] for k, v in w.items()})
    f["month"] = p.month[cols]
    f["early"] = p.age[rows, cols] <= EARLY_DAYS
    f["serial_idx"] = rows
    return f


def matched_controls(a, ctrl, keys, k, rng):
    if not keys:
        return ctrl.iloc[rng.integers(0, len(ctrl), len(a) * k)], len(a)
    g = ctrl.groupby(keys).indices
    picks, ok = [], 0
    for key, idx in a.groupby(keys).indices.items():
        pool = g.get(key)
        if pool is None or len(pool) < k:
            continue
        ok += len(idx)
        picks.append(rng.choice(pool, len(idx) * k, replace=True))
    return ctrl.iloc[np.concatenate(picks)], ok


def main():
    p = Panel()
    rng = np.random.default_rng(SEED + 5)
    w = windows(p)
    ar, ac = np.nonzero(p.anchors())
    upcoming = rolling_sum(p.event.astype(int), 8, lag=-7) > 0  # t ~ t+7 에 사건
    cr, cc = np.nonzero(p.base() & ~upcoming)
    a = frame(p, w, ar, ac)
    ctrl = frame(p, w, cr, cc)
    cut = np.quantile(ctrl["runs7"], [0.2, 0.4, 0.6, 0.8])
    a["runs_q"] = np.searchsorted(cut, a["runs7"], side="right")
    ctrl["runs_q"] = np.searchsorted(cut, ctrl["runs7"], side="right")

    designs = [
        ("매칭 없음 1:4", [], 4),
        ("월 1:4", ["month"], 4),
        ("월 + 주행 분위 + 설치 30일 1:4", ["month", "runs_q", "early"], 4),
        ("월 + 주행 분위 + 설치 30일 1:10", ["month", "runs_q", "early"], 10),
    ]
    rows = []
    for name, keys, k in designs:
        c, matched = matched_controls(a, ctrl, keys, k, rng)
        for code in SCAN:
            ra, rc = a[code].mean(), c[code].mean()
            rows.append((name, code, CODE_NAME[code], int(a[code].sum()), ra, rc, ra / rc if rc else np.nan, matched))
    m = pd.DataFrame(
        rows, columns=["design", "code", "name", "anchors_with_code", "anchor_rate", "control_rate", "ratio", "matched"]
    )

    # 마지막 설계에 기준 시점 단위 부트스트랩 구간
    name, keys, k = designs[2]
    c, _ = matched_controls(a, ctrl, keys, k, rng)
    lo, hi = {}, {}
    boots = []
    for _ in range(N_BOOT):
        ia = rng.integers(0, len(a), len(a))
        ic = rng.integers(0, len(c), len(c))
        boots.append(a[SCAN].iloc[ia].mean() / c[SCAN].iloc[ic].mean())
    b = pd.DataFrame(boots)
    for code in SCAN:
        lo[code], hi[code] = b[code].quantile(0.025), b[code].quantile(0.975)
    m.loc[m["design"] == name, "ratio_lo"] = m.loc[m["design"] == name, "code"].map(lo)
    m.loc[m["design"] == name, "ratio_hi"] = m.loc[m["design"] == name, "code"].map(hi)
    m.round(4).to_csv(RES / "matching.csv", index=False)

    # 주행 이상: 같은 매칭에서 대조 상위 20% 구간에 드는 비율의 비
    out = []
    for feat, kind in [
        ("drive_per_run", "이상: 수준"),
        ("drive_per_run_change", "이상: 자기 기준 변화"),
        ("runs_change", "노출: 자기 기준 변화"),
    ]:
        aa, cc_ = a[feat].dropna(), c[feat].dropna()
        thr = cc_.quantile(TOP_Q)
        sa, sc = (aa > thr).mean(), (cc_ > thr).mean()
        bs = []
        for _ in range(N_BOOT):
            x = aa.iloc[rng.integers(0, len(aa), len(aa))]
            y = cc_.iloc[rng.integers(0, len(cc_), len(cc_))]
            bs.append((x > thr).mean() / (y > thr).mean())
        out.append(
            (
                feat,
                kind,
                len(aa),
                sa,
                sc,
                sa / sc,
                np.quantile(bs, 0.025),
                np.quantile(bs, 0.975),
                aa.median(),
                cc_.median(),
            )
        )
    d = pd.DataFrame(
        out,
        columns=[
            "feature",
            "kind",
            "anchors",
            "anchor_top20",
            "control_top20",
            "ratio",
            "ratio_lo",
            "ratio_hi",
            "anchor_median",
            "control_median",
        ],
    )
    d.round(4).to_csv(RES / "driving_anomaly.csv", index=False)

    piv = m.pivot(index="code", columns="design", values="ratio")[[x[0] for x in designs]]
    print(f"기준 시점 {len(a):,}, 대조 후보 {len(ctrl):,}")
    print(piv.round(2).to_string())
    print(
        m[m["design"] == name][["code", "anchors_with_code", "ratio", "ratio_lo", "ratio_hi"]]
        .round(2)
        .to_string(index=False)
    )
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
