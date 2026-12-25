# accident-detect-robot-fleet

[기기 사고 사전 탐지 5편: 기기가 넘어졌다는 알림을 믿을 수 있을까](https://analysis-archive.vercel.app/analyses/accident-detect-robot-fleet) 재현 코드.

1 ~ 4편이 사고의 재료로 쓴 넘어짐 알림 자체를 의심한 분석의 재현. 알림 유형 분류 (A 판정을 알림 때 아는 정보로 고를 수 있나), 설정 이력의 변경 앞뒤 비교, 같은 자리 반복 알림의 세 가지 형태. 실제 로그는 없고 구조 (가동 구간 안의 주행, 꺼 둔 시간에는 알림 없음, 넘어짐 알림을 만드는 다섯 갈래, 감지 기준이 바뀌면 늘고 주는 갈래, 스테이션과 위험 자리) 만 옮김.

## 실행

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
for s in scripts/[0-9]*.py; do .venv/bin/python "$s"; done
```

2분 안쪽 (07 seed 확인이 대부분). Python 3.14, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, pillow 12.3.0. 같은 환경에서 두 번 돌려 생성 데이터와 결과 CSV가 byte 단위로 같았음.

## 스크립트

| | 역할 | 주요 출력 |
|---|---|---|
| 01 | 기기 3,000대, 10개월. 가동일마다 가동 구간, 넘어짐 계열 알림 (코드, 위치, 상태, 정상 복귀까지 걸린 분), 설정 이력 | `data/devices.csv`, `device_days.csv.gz`, `operation.csv.gz`, `alerts.csv.gz`, `settings_history.csv` |
| 02 | 주별 코드별 알림 비율, 설정 변경마다 앞뒤 28일 비교, 가장 크게 바뀐 변경의 정상 복귀 구간별 증가 | `weekly_rate.csv`, `change_effect.csv`, `change_buckets.csv` |
| 03 | 같은 자리 반복 (같은 기기 0.5 m 안 3번 이상) 과 반복 자리의 세 가지 형태, 자리 크기 (알림 수 상위 10% 자리의 형태) | `location_summary.csv`, `location_types.csv`, `location_size.csv`, `location_examples.csv` |
| 04 | 알림 유형 분류: 직전 60분 가동 알림이 A 인지, 마지막 감지 기준 변경 전 알림으로 학습해 그 뒤 알림에서 시각대 + 요일 기준과 모델 비교 | `alert_type_data.csv`, `alert_type_model.csv`, `alert_type_by_hour.csv` |
| 05 | ground truth 평가 | `eval_*.csv` |
| 06 | 그림 5장 (설정 변경, 같은 자리 반복, 모델 비교, 정상 복귀 구간, 시각별 A 비율) | `outputs/figures/site/fig1~5` |
| 07 | seed 1 ~ 5 로 01 ~ 05 를 임시 폴더에서 다시 돌려 주요 결과 비교 (data/ 는 건드리지 않음) | `seed_check.csv` |

`truth_*` 열과 `spots_truth.csv` 는 05만 읽음.

판단 기준은 결과 전에 정해 `common.py` 상수에 둠. A 판정은 2편 규칙 (직전 60분 가동, 알림 뒤 1 ~ 6시간 가동 없음). 알림 유형 분류는 시각대 + 요일 기준 대비 PR-AUC 와 상위 10% 정밀도의 차이 하한이 둘 다 0 초과면 통과, 차이 구간은 기기 단위 부트스트랩 200번.

## 원본과 다른 점

- 원 분석은 알림을 사건으로 묶은 뒤 유형을 가렸고, 여기서는 알림 하나를 단위로 씀
- 원 분석의 알림 유형 분류는 A 와 C (사람이 옮긴 경우) 를 비교했고, 여기서는 A 와 나머지 전부를 비교함. 이 생성기에서 A 와 C 는 위치, 코드, 기기 알림 이력으로 쉽게 갈려 원 분석과 반대 결과가 나옴
- 원 분석에서는 같은 자리 반복의 상위 자리 대부분이 스테이션 근처였고, 여기서는 스테이션 밖 여러 날 자리가 더 많고 큼
- 상담과 현장 조치 기록은 만들지 않음
