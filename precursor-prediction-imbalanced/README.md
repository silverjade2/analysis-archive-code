# precursor-prediction-imbalanced

[이상 이벤트 예측: 불균형 데이터에서 전조 신호 모델링](https://analysis-archive.vercel.app/analyses/precursor-prediction-imbalanced) 재현 코드.

기기 500대 x 180일 가상 로그에 전조 신호 2개와 함정 1개를 넣고, 원본(실제 기기 로그의 심각 이벤트 전조 예측, 양성 0.36%)과 같은 절차로 모델이 무엇을 학습하는지 본다. 원본에서 결과를 가른 건 불균형 처리가 아니라 분할, 지표, feature 검증 설계였고 그 순서를 그대로 따른다. 실제 로그는 없음.

## 실행

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
for s in scripts/0[1-8]*.py; do .venv/bin/python "$s"; done
.venv/bin/python scripts/09_seed_split_repeat.py
.venv/bin/python scripts/10_site_figures.py
```

01~08은 35초 정도 (05 학습 12초, 06 SHAP 11초). 09는 데이터 10벌을 다시 만들고 모델 120개를 학습해서 15분쯤, 인자로 seed를 주면 그것만 돌림 (`09_seed_split_repeat.py 42`).

Python 3.14, numpy 2.5, pandas 3.0, scikit-learn 1.9, LightGBM 4.7, shap 0.52, matplotlib 3.11. macOS는 LightGBM이 쓰는 libomp가 따로 필요 (`brew install libomp`). 06의 fig5만 shap 라이브러리가 그리는 그림이라 픽셀이 조금 다를 수 있음.

## 스크립트

| | 역할 | 주요 출력 |
| --- | --- | --- |
| 01 | 기기 500대 x 180일 일별 로그. 신호 3종 주입 | `data/device_events.csv`, `ground_truth.csv` |
| 02 | 넣은 신호가 들어갔는지 이벤트일 기준 정렬로 확인 | `fig1~3`, `signal_validation.csv`, `event_aligned.csv` |
| 03 | device-day feature 33개 + target (t+1~t+7 심각 이벤트) | `data/features.csv`, `feature_table_stats.csv` |
| 04 | leakage 검증 3종. point-in-time recomputation check, target 정의, positive control | `leakage_checks.csv` |
| 05 | time-based split (day 150부터 test, purge 7일) + LightGBM 불균형 처리 3종 | `model_compare.csv`, `split_stats.csv`, `pr_curves.csv`, `fig4`, `data/model_*.joblib` (미커밋) |
| 06 | SHAP 순위, W7 기여 방향, W7 제거 ablation | `shap_ranking.csv`, `ablation_w7.csv`, `shap_test_rows.csv`, `fig5~6` |
| 07 | test 구간 threshold sweep. 위젯 ThresholdExplorer 데이터 | `threshold_sweep.json` (사이트 `src/data/threshold-sweep.json`) |
| 08 | 06에서 W3 순위가 낮은 이유. 이벤트까지 남은 일수별 feature 평균, 단일 feature AUC | `w3_by_horizon.csv`, `single_feature_auc.csv` |
| 09 | 05의 비교를 seed 10개 x test 시작일 4개(day 120~150)로 반복, seed 42 test는 기기 단위 bootstrap CI | `model_compare_repeat.csv`, `model_compare_repeat_summary.csv`, `device_bootstrap.csv` |
| 10 | 아티클 그림 7장. 위 CSV를 읽어 그리기만 하고 feature 값과 기기군만 `data/`에서 붙임 | `figures/site/fig1~7` |

## 확인할 숫자

- 03: 77,446행, 양성 279 (0.36%, 1:277). 이 불균형이 글의 전제
- 04: point-in-time recomputation check 불일치 0건. positive control은 원천을 자르지 않고 만든 `w3_next_3d`(t+1~t+3 W3 건수)를 같은 재계산 루프에 넣은 것으로 50행 중 34건 불일치. 일부러 넣은 leakage를 검증이 잡는다는 뜻, 여기가 0이면 검증 쪽이 망가진 것
- 05: no_handling PR-AUC 0.609. 무작위 기준선 0.004의 150배쯤이고 불균형 처리 2종보다 높음
- 06: W7 제거 ablation 차이 -0.007. 함정은 빼도 성능 그대로
- 09: 05의 test 양성 42행은 기기 7대뿐이라, 05에서 no_handling이 class_weight보다 0.016 높은 건 seed 42, day 150 한 번의 값. 40회 반복하면 차이 평균 -0.006, no_handling이 높은 건 17회. seed 42 test를 기기 단위로 bootstrap해도 95% CI -0.063~0.080으로 0을 걸침
- 09: scale_pos_weight는 40회 중 39회 no_handling보다 낮고, 그중 17회는 0.3 아래

## 데이터

`device_events.csv` 251,914행. long 포맷으로 count > 0인 날만 기록. 열은 `device_id`(D0000~D0499), `event_date`(2025-01-01부터 180일), `event_type`(usage / warning / severe), `event_code`(U1, W1~W9, S1), `count`. `ground_truth.csv` 500행은 `group`(normal / severe / confounder)과 `severe_event_date`(severe 40대만). 평가와 검증에만 쓴다.

`features.csv` 77,446행 x 37열. 사용량의 7d/14d 평균, 표준편차, 기울기 6개 + 경고 코드별 7d/14d 건수와 7d 기울기 27개. window는 당일 포함 과거만 (t-13~t). 14일 window가 안 차는 초기 13일, target window가 잘리는 마지막 7일, 이벤트 발생일 이후 행은 없음.

## 넣어 둔 신호

- 신호 1. 이벤트 7일 전부터 W3 발생률 선형 증가, +0.5에서 +4.0건/일. `signal_validation.csv`의 w3 일 평균 0.29 -> 4.25
- 신호 2. 14일 전부터 사용량 분산만 증가, 평균 유지 (lognormal sigma 0.08 -> 0.60). 정규화 표준편차 0.21 -> 0.42
- 함정. 기기 12%는 W7이 평시의 10배로 상시 높지만 이벤트와 무관 (일 평균 3.28 vs normal 0.31, 경험률 0). severe 기기와 안 겹치게 뽑아서 모델은 "W7 많음 = 안전"을 배우고, 06이 이걸 SHAP 방향과 ablation으로 잡음

## 알려진 문제

- test 구간을 "마지막 30일"이라 부르지만 실제 행은 day 150~172의 23일치. 03이 마지막 7일을 버려서. 07의 일평균 경보는 23일로 나눈 값
- 넣은 신호 중 사용량 표준편차는 SHAP 1위인데 W3 계열은 7, 22, 25위이고 함정 `w7_cnt_7d`가 5위. 08로 본 원인은 라벨 창. 양성 행은 이벤트 1~7일 전인데 W3 ramp가 7일 전에 시작해 6~7일 전 행의 `w3_cnt_7d`는 음성 평균과 비슷하고 1일 전 행에서야 15.4 (`w3_by_horizon.csv`). 단일 feature AUC는 `w3_cnt_7d` 0.868, `u1_std_7d` 0.877로 비슷한데도 SHAP 순위가 벌어진 이유는 확인 안 함 (`single_feature_auc.csv`)
