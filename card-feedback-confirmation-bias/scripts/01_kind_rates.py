"""카드 종류별 맞아요 비율과 윌슨 95% 범위. 피드백을 서로 독립으로 본 단순 비교"""

import pandas as pd
from common import KIND5, KIND_LABEL, RES, load_feedback, wilson

df = load_feedback()
per_person = df.groupby("person").size()
pd.DataFrame(
    [
        {
            "feedback": len(df),
            "people": df["person"].nunique(),
            "per_person_median": per_person.median(),
            "per_person_max": per_person.max(),
            "people_multi": int((per_person > 1).sum()),
            "people_all_yes": int((df.groupby("person")["yes"].mean() == 1).sum()),
            "no_total": int((df["yes"] == 0).sum()),
            "no_people": int(df[df["yes"] == 0]["person"].nunique()),
        }
    ]
).to_csv(RES / "sample.csv", index=False)

by = df.groupby("kind")["yes"].agg(n="size", yes="sum").reindex(KIND5)
by["no"] = by["n"] - by["yes"]
by["rate"] = (by["yes"] / by["n"]).round(4)
bounds = [wilson(int(r.yes), int(r.n)) for r in by.itertuples()]
by["lo"] = [round(b[0], 4) for b in bounds]
by["hi"] = [round(b[1], 4) for b in bounds]
by.insert(0, "label", [KIND_LABEL[k] for k in by.index])
by.to_csv(RES / "kind_rates.csv")

side = df[df["kind3"] != "flexible"].groupby("kind3")["yes"].agg(n="size", yes="sum")
side["rate"] = (side["yes"] / side["n"]).round(4)
side.to_csv(RES / "side_rates.csv")
print(by[["label", "n", "yes", "rate", "lo", "hi"]].to_string())
print(side.to_string())
