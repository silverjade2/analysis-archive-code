# accident-repeat-robot-fleet

[기기 사고 사전 탐지 4편: 누가 또 넘어지나](https://analysis-archive.vercel.app/analyses/accident-repeat-robot-fleet) 재현 코드.

사고 시점을 미리 잡기 어렵다는 3편의 결론 뒤에, 질문을 "어느 기기가 또 넘어지나" 로 바꾼 분석의 재현. 첫 사건 기기의 90일 재발 순위, 반복 기기 집중과 상담, 과거 사고율 등급과 설치 환경 모델 비교, 기간 안정성 순서. 실제 로그는 없고 구조 (사건 hazard 가 주행 횟수, 기기 취약성, 환경 난이도, 설치 초기, 사건 직후 재발로 정해짐, 설치 환경 정보는 난이도와 약하게만 이어짐, 상담은 사건을 따라 붙음, 6월 23일 주행 업데이트 전까지는 문턱과 카펫이 사고를 키우고 그 업데이트는 기록에 남지 않음) 만 옮김.

## 실행

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
for s in scripts/[0-9]*.py; do .venv/bin/python "$s"; done
```

1분 안쪽 (08 seed 확인이 대부분). Python 3.14, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, pillow 13.0.0. 같은 환경에서 두 번 돌려 생성 데이터와 결과 CSV가 byte 단위로 같았음.

## 스크립트

| | 역할 | 주요 출력 |
|---|---|---|
| 01 | 기기 3,000대, 10개월. 가동일마다 주행 횟수, 주행 기록 건수, A, B 사건. 사건마다 유형, 시각, 직전 30분 로그. 상담, 설치 환경 정보 | `data/devices.csv`, `device_days.csv.gz`, `events.csv`, `event_logs.csv`, `consults.csv` |
| 02 | 반복 기기 (30일 안 사건 3건 이상인 때가 있던 기기) 의 기기, 사건, 상담 비중과 사건 1건당 상담 | `concentration.csv`, `consult_policy.csv`, `concentration_top15.csv` |
| 03 | 첫 사건 기기의 90일 안 재발: 단순 규칙 (유형 + 설치 30일 안) 과 모델 비교 | `first_event_data.csv`, `first_event_cells.csv`, `first_event_model.csv` |
| 04 | 위험 등급: 6월까지 이력으로 7, 8월 사고율. 과거 사고율 규칙, 4월까지 이력으로 5, 6월 사고율을 학습한 설치 환경 모델 (과거 사고율을 더한 것, 설치 환경만), 사건 포착 곡선, 바뀐 기기와 배수, 사건이 가장 많은 한 대를 뺀 비교 (사후 확인) | `grade_data.csv`, `grade_precheck.csv`, `grade_compare.csv`, `grade_capture.csv`, `grade_mix.csv`, `grade_without_top_device.csv`, `grade_coef.csv`, `grade_levels.csv` |
| 05 | 평가 두 달을 7구간으로 나눈 등급별 사고율, 등급 밖 기기와 설치 30일 안 사고율 | `stability.csv`, `outside_grade.csv` |
| 06 | ground truth 평가 | `eval_*.csv` |
| 07 | 그림 5장. `fig3_grade` 는 08의 `seed_check.csv` 를 읽음 (저장소에 같이 있음) | `outputs/figures/site/fig1~4` |
| 08 | seed 1 ~ 5 로 01 ~ 05 를 임시 폴더에서 다시 돌려 주요 결과 비교 (data/ 는 건드리지 않음) | `seed_check.csv` |

`truth_*` 열은 06만 읽음.

판단 기준은 결과 전에 정해 `common.py` 상수에 둠. 첫 사건 순위는 단순 규칙 대비 PR-AUC 와 상위 10% 정밀도의 차이 하한이 둘 다 0 초과. 등급은 상위 10% 기기의 7, 8월 사고율 (가동 1,000일당) 차이 하한이 0 초과여야 모델을 씀. 차이 구간은 기기 단위 부트스트랩 200번.

## 확인할 숫자

- 04: 상위 10%의 7, 8월 사고율은 과거 사고율 3.27배, 설치 환경을 더한 모델 1.89배. 차이 구간 −13.7~−0.5 (1,000일당)
- 04: 과거 사고율에만 든 56대 30.8, 모델에만 든 56대 5.4 (1,000일당). 앞쪽 64건 중 27건이 한 대 (R00731)
- 04: 그 한 대를 빼고 199대를 다시 채우면 2.77배 대 2.03배, 차이 구간 −6.9~−0.5. 과거 사고율에만 든 기기는 18.3
- 08: seed 여섯 개 모두 과거 사고율이 높음. 배수 차이 0.2~1.4, 구간 전체가 0 아래인 것은 셋

## 원본과 다른 점

- 등급 모델의 음이항 GLM 은 scikit-learn Poisson GLM (`PoissonRegressor`) 으로 바꿈. 모델은 등급보다 두 달 앞 (4월까지 이력, 5, 6월 사고율) 으로 학습해 6월까지 이력에 적용
- 상담은 사건 뒤 7일 안 붙는 것과 사건과 무관한 것 두 갈래로만 만듦. 처리 결과는 없음
- 사건과 복귀 불가 기록의 중복 확인, 복귀 불가가 잦은 기기 선별은 없음
