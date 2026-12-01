"""카드 구역을 본 리포트 중 피드백을 남긴 비율. 반전 카드에서 응답이 줄었는지 확인"""

import pandas as pd
from common import DATA, KIND5, KIND_LABEL, RES, wilson
from scipy import stats

seen = pd.read_csv(DATA / "exposure_axis.csv").set_index("kind").reindex(KIND5)
seen["rate"] = (seen["reacted"] / seen["seen"]).round(4)
bounds = [wilson(int(r.reacted), int(r.seen)) for r in seen.itertuples()]
seen["lo"] = [round(b[0], 4) for b in bounds]
seen["hi"] = [round(b[1], 4) for b in bounds]
seen.insert(0, "label", [KIND_LABEL[k] for k in seen.index])
seen.to_csv(RES / "response_rate.csv")

match = seen.loc[["strong_match", "match"], ["seen", "reacted"]].sum()
twist = seen.loc[["twist", "strong_twist"], ["seen", "reacted"]].sum()
table = [[match["reacted"], match["seen"] - match["reacted"]], [twist["reacted"], twist["seen"] - twist["reacted"]]]
chi2, p, _, _ = stats.chi2_contingency(table)
pd.DataFrame(
    [
        {
            "match_seen": int(match["seen"]),
            "match_rate": round(match["reacted"] / match["seen"], 4),
            "twist_seen": int(twist["seen"]),
            "twist_rate": round(twist["reacted"] / twist["seen"], 4),
            "chi2": round(chi2, 3),
            "p": round(p, 3),
        }
    ]
).to_csv(RES / "response_side.csv", index=False)
print(seen.to_string())
print(f"일치 쪽 {match['reacted'] / match['seen']:.3f}  반전 쪽 {twist['reacted'] / twist['seen']:.3f}  p={p:.3f}")
