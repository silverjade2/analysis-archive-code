"""사건이 같은 기기에 다시 나는 몫. 전조 대신 볼 질문의 근거"""

import numpy as np
import pandas as pd
from common import RES, Panel


def main():
    p = Panel()
    r, _ = np.nonzero(p.event)
    per_dev = np.bincount(r, minlength=len(p.serials))
    hit = np.sort(per_dev[per_dev > 0])[::-1]
    top = int(np.ceil(len(hit) * 0.1))
    out = pd.DataFrame(
        {
            "devices": [len(p.serials)],
            "events": [len(r)],
            "event_devices": [len(hit)],
            "event_device_share": [len(hit) / len(p.serials)],
            "first_events": [len(hit)],
            "repeat_events": [len(r) - len(hit)],
            "repeat_share": [1 - len(hit) / len(r)],
            "top10_devices": [top],
            "top10_event_share": [hit[:top].sum() / hit.sum()],
            "devices_3plus": [int((hit >= 3).sum())],
        }
    ).round(3)
    out.to_csv(RES / "recurrence_share.csv", index=False)
    print(out.T.to_string())


if __name__ == "__main__":
    main()
