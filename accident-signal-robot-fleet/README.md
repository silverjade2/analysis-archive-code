# accident-signal-robot-fleet

[기기 사고 사전 탐지 3편: 사고 전에 에러가 먼저 오는가](https://analysis-archive.vercel.app/analyses/accident-signal-robot-fleet) 재현 코드.

2편에서 정한 사고 (A, B 사건) 와 재발 접기 30일로 기준 시점을 잡고, 기준 시점 직전 1, 3, 7일에 평소보다 많이 찍히는 단일 에러 코드가 있는지 본 분석의 재현. 활동량 baseline 대비 배수, 무작위 기준 시점 기준선, 주행량 매칭, 분 단위 경보, 기기-일 모델 feasibility 점검 순서. 실제 로그는 없고 구조 (로그 대부분이 주행 기록, 로그와 사고가 함께 주행 횟수를 따라 움직임, 기기마다 다른 취약성, 사고 몇 분 전에 같이 찍히는 기록) 만 옮김.

## 실행

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
for s in scripts/[0-9]*.py; do .venv/bin/python "$s"; done
```

01 ~ 10 은 3분 안쪽 (06, 08 이 대부분), 11 은 seed 다섯 번을 함께 돌려 따로 3분 안쪽. Python 3.14, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, pillow 13.0.0. 같은 환경에서 두 번 돌려 생성 데이터와 결과 CSV가 byte 단위로 같았음.

## 스크립트

| | 역할 | 주요 출력 |
|---|---|---|
| 01 | 기기 3,000대, 10개월. 가동일마다 주행 횟수, 켜진 시간대, 코드별 로그 건수, A, B 사건과 시각. 주행 기록을 뺀 로그의 분 단위 시각 | `data/devices.csv`, `device_days.csv.gz`, `minute_logs.csv.gz`, `events_truth.csv` |
| 02 | 범주별, 코드별 로그 구성 | `log_by_category.csv`, `log_by_code.csv` |
| 03 | K30 기준 시점, 직전 1, 3, 7일 코드별 배수 (달력일, 가동일 분모), 활동량 baseline 대비 | `lift.csv`, `lift_summary.csv`, `anchors.csv` |
| 04 | 무작위 기준 시점 200번으로 낸 기준선 상위 5% | `random_baseline.csv` |
| 05 | 사건 창과 매칭 대조 창의 출현율 비, 주행 이상 (수준, 기기 자기 기준 변화) | `matching.csv`, `driving_anomaly.csv` |
| 06 | 기기-일 모델 feasibility 점검 (다음 7일 사건), 비교 기준과 묶음 빼기 | `model_preview.csv`, `model_diff.csv`, `model_data.csv`, `model_hgb_config.csv` |
| 07 | 사건이 같은 기기에 다시 나는 몫 | `recurrence_share.csv` |
| 08 | 분 단위 경보: 사건 직전 30분 출현 비율, 코드 하나를 경보로 쓸 때의 부담, 코드별 적중 비율 규칙과 모델 비교 | `alarm_lift.csv`, `alarm_burden.csv`, `alarm_model.csv`, `alarm_data.csv` |
| 09 | ground truth 평가 | `eval_*.csv` |
| 10 | 그림 8장. 4b 의 seed 1 ~ 5 점은 11 이 만든 `seed_check.csv` 를 읽음 | `outputs/figures/site/fig1~6`, `fig4b`, `fig5b` |
| 11 | seed 1 ~ 5 로 01 ~ 09 를 임시 폴더에서 다시 돌려 주요 결과 비교 (data/ 는 건드리지 않음) | `seed_check.csv` |

`truth_*` 열과 `events_truth.csv` 는 09만 읽음.

판단 기준은 결과 전에 정함. 후보 (`common.py` 상수) = support 30 이상, 활동량 baseline (배터리 경고 E1, E2) 대비 2배 이상, 무작위 기준선 상위 5% 초과. 주행 이상은 대조 상위 20% 구간에 드는 비율의 비 1.5. 분 단위 경보는 단순 규칙 대비 PR-AUC 와 상위 10% 정밀도의 차이 하한이 둘 다 0 초과. 모델 feasibility 점검의 "에러 feature 를 뺀 모델 대비 PR-AUC 차이 하한 > 0" 은 결과를 본 뒤 더한 기준.

## 원본과 다른 점

- 원 분석의 LightGBM 은 scikit-learn HistGradientBoosting 으로 바꿈. 설정 두 개 중 하나를 학습 기간 마지막 두 달로 고름
- 묶음별 gain 비중 대신 묶음을 하나씩 뺀 모델과 PR-AUC 를 비교
- 분 단위 로그는 주행 기록 4종을 빼고 만듦. 주행량은 기기-일 표의 주행 횟수로 대신함
- 일별 기록의 순서를 읽는 딥러닝 모델 비교는 없음
