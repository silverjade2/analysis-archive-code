"""에러 로그 구성: 범주별, 코드별 건수와 기기 수"""

import pandas as pd
from common import CATEGORY, CODE_CAT, CODE_NAME, CODES, RES, STAGE, load_days


def main():
    days = load_days()
    total = int(days[CODES].sum().sum())
    rows = []
    for code in CODES:
        s = days[code]
        dev = days.loc[s > 0, "serial"]
        per_dev = s.groupby(days["serial"]).sum()
        rows.append(
            {
                "code": code,
                "name": CODE_NAME[code],
                "category": CODE_CAT[code],
                "logs": int(s.sum()),
                "share": round(s.sum() / total, 4),
                "devices": int(dev.nunique()),
                "logs_per_device": round(s.sum() / max(dev.nunique(), 1), 1),
                "top_device_share": round(per_dev.max() / max(s.sum(), 1), 3),
                "day_rate": round((s > 0).mean(), 4),
            }
        )
    code = pd.DataFrame(rows).sort_values("logs", ascending=False)
    cat = (
        code.groupby("category", sort=False)
        .agg(codes=("code", "size"), logs=("logs", "sum"))
        .reindex(list(CATEGORY))
        .reset_index()
    )
    cat["stage"] = cat["category"].map(STAGE)
    cat["share"] = (cat["logs"] / total).round(4)
    RES.mkdir(parents=True, exist_ok=True)
    code.to_csv(RES / "log_by_code.csv", index=False)
    cat.to_csv(RES / "log_by_category.csv", index=False)
    top5 = code["logs"].head(5).sum() / total
    print(f"로그 {total:,}건, 코드 {len(CODES)}종, 상위 5개 비중 {top5:.3f}")
    print(cat.to_string(index=False))
    print(code[["code", "category", "logs", "share", "devices", "top_device_share", "day_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
