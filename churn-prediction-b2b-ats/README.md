# churn-prediction-b2b-ats

[B2B 고객사 이탈 분류: 타깃을 정의한 열이 feature로 남았을 때](https://analysis-archive.vercel.app/analyses/churn-prediction-b2b-ats) 재현 코드.

원본은 실제 B2B ATS 고객사 데이터로 했던 이탈 예측. 당시 첫 리스트에 계약 종료가 한참 남은 회사가 고위험으로 올라와서 확인해 보니 일부 변수가 예측 시점 뒤 데이터로 계산돼 있었고, cutoff 날짜 하나를 고정해 그 이전 데이터만으로 다시 계산했다. 같은 schema로 가상 고객사 2000사를 만들고, 그렇게 기준일을 고정한 설계(v2)와 고정하지 않은 대조군(v1)을 같은 절차로 돌려 비교한다. 평가 기준은 생성기가 넣어 둔 갱신 확률 `truth_renew_p`. 실제 데이터는 없음.

## 실행

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
for s in scripts/0*.py; do .venv/bin/python "$s"; done
python verify.py   # 선택. 루트에서
```

3분쯤, 05가 2분. `verify.py`는 feature에 `truth_*`가 섞이지 않았는지, T cutoff 손검산 5사, v2 AUC가 oracle을 넘지 않는지 확인.

Python 3.12, pandas 2.3, scikit-learn 1.8, LightGBM 4.7, XGBoost 3.4, shap 0.52, lifelines 0.30 (Linux x86)에서 만든 결과. Apple Silicon이나 다른 버전에서는 `model_compare.csv`의 XGBoost/RF 행이 셋째 자리에서 흔들린다 (LightGBM, LR, oracle은 같음). 글의 AUC 범위(v2 0.835~0.859)는 그 값도 인용하니 커밋된 CSV 기준으로 볼 것.

## 스크립트

| | 역할 | 주요 출력 |
| --- | --- | --- |
| 01 | 고객사 2000사, 계약 이력, 외부데이터 생성. 갱신 확률 `truth_renew_p`와 join 탈락 selection bias를 넣음 | `data/companies.csv`, `contracts.csv`, `external.csv` |
| 02 | 원본 결합 절차 재현 (fillna 0, 연봉 median, right join, dropna 순). 탈락 편향 집계 | `merged_v1.csv`, `join_bias_*.csv` |
| 03 | 기준일(2024-02-15) 90일 규칙으로 라벨. 대조군 30열 (feature 29 + 타깃), 기준일 현재 계약 이력을 그대로 씀 | `features_v1.csv`, `future_revenue_leak.csv` |
| 04 | 설계. T(기준일 12개월 전) cutoff feature + oracle | `features_v2.csv`, `truth_v2_population.csv` |
| 05 | RF 회귀(원본처럼 이진 y를 회귀로), 분류기 4종 × v1/ablation/v2, v2 외부 제외 비교, oracle, SHAP, calibration | `model_compare.csv`, `external_ablation.csv`, `shap_importance_*.csv`, `shap_group_v2.csv` |
| 06 | 기준일 sweep. 기준일을 옮기면 라벨이 얼마나 바뀌는지 | `reference_date_sweep.csv`, `ref_sweep.json` |
| 07 | KM, Cox PH | `km_*.csv`, `cox_summary.csv` |
| 08 | v2 AUC를 나눠 보기. 이탈로 잡힐 수 있는 회사만, 잔여 기간 열 제외, 잔여 기간만, fold seed 0~9. 20초 | `subset_auc.csv`, `subset_auc_seeds.csv` |
| 09 | 그림 11장. results CSV와 fig5의 SHAP 점(`data/`)을 읽음. fig10은 08 결과를 읽음 | `outputs/figures/site/` (webp + png) |

라벨 규칙 `churn_label()`과 날짜 상수는 `common.py`에 있고 02, 03, 06이 공유한다.

## 확인할 숫자

- 02: 2000사 중 1201사 결합 (60%). 빠진 799사는 작은 회사에 몰림 (50명 미만은 12%만 결합)
- 03: 이탈률 0.392
- 05: v1(대조군) LightGBM AUC 0.978 > oracle(1141) 0.876. oracle보다 높으면 leakage. v2(설계) LightGBM 0.852 < oracle(688) 0.871
- 05: v2에서 external.csv 13열을 빼면 LightGBM 0.852 -> 0.801, LR 0.835 -> 0.799. v2 SHAP 비중은 외부 13열 합 40%
- 08: v2 LightGBM 0.852를 `remaining_months_T <= 9`인 421사에서만 재면 0.729 (외부 제외 0.628), T에 계약이 남은 385사에서는 0.646 (0.515). oracle은 같은 범위에서 0.749, 0.742. 잔여 기간 열을 빼면 0.797, 잔여 기간 하나로만 세우면 0.800
- 08: fold seed를 0~9로 바꿔도 외부 포함과 제외의 차이는 0.032~0.054. 갱신 확률을 외부 열로 만들었으니 방향은 당연하고, 실제 데이터의 차이는 알 수 없음
- 07: concordance 0.664. Cox 계수 부호 6개가 넣어 둔 방향과 전부 일치

## 데이터

`companies.csv` 2000행, `contracts.csv` 6682행 (다년 계약은 연 단위 세금계산서 행으로 split), `external.csv` 1201행 (규모 클수록 존재. 매출/영업이익 56.5% 결측, 연봉 31.6% 결측, 단위 오류 1건). 계약 체결일은 2026-06(`DATA_END`)까지, 다년 계약 종료일은 2029-06까지 생성돼 있고 snapshot cutoff는 쓰는 쪽에서 `contract_date <= 기준일`로 한다.

`features_v1.csv`(대조군)의 `rev_2015`, `rev_2024~2027`, `n_contracts`, `total_revenue`, `gubun_*`, `first_year/month`가 계약 이력 파생 열. 기준일 현재 값을 그대로 써서 라벨 정보가 섞임.

`features_v2.csv`의 `remaining_months_T`가 36건 음수인 건 모집단 정의(last_end >= T-90d) 때문이고 의도한 값.

## 원본과 다른 점

PyCaret setup/compare/tune 대신 sklearn KFold, StratifiedKFold, cross_val_predict. 95/5 split, 10-fold, random_state 786은 원본과 같음. 회귀는 결합 후 전체 회사에서 돌리므로 설계(v2)의 모집단과 다름, 재현의 RF 회귀는 v1 feature로 돌림. 상품 구성(`product_*`)은 원본 최종 feature에 없었는데 v2에는 넣었다. T의 12개월은 기본 계약 주기. 당시 운용에서는 계약 종료 6개월 전에 미갱신 위험을 점수화했고, 영업이 그 순위로 컨택 순서를 정했다.

## 알려진 문제

- `external_ablation.csv`의 제외 행은 macOS(Python 3.14, scikit-learn 1.9)에서 만든 값. 포함 쪽 AUC는 `model_compare.csv`의 v2 행을 그대로 쓰고, XGBoost/RF는 Linux에서 셋째 자리가 다를 수 있음. 08의 두 CSV도 macOS에서 만들었고 05와 LightGBM 값이 맞는지 assert로 확인
- oracle의 갱신 결정 횟수 k를 12개월 단위로 세서 24/36개월 계약 회사는 k가 과대. oracle AUC가 그만큼 약간 높음. 글은 이 오차보다 큰 차이만 다룸
