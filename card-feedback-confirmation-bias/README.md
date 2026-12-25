# card-feedback-confirmation-bias

글: ["맞아요"는 무엇을 재는가](https://analysis-archive.vercel.app/analyses/card-feedback-confirmation-bias)

직접 운영하는 사주 x MBTI 리포트 서비스 grain의 카드 피드백(맞아요 / 아니에요) 분석. 다른 폴더와 달리 가상데이터가 아니고 2026-11-08 00:00 KST까지 쌓인 실제 피드백이다. 05의 simulation만 적합값으로 뽑은 가짜 응답을 쓴다.

## 데이터

| 파일 | 단위 | 내용 |
| --- | --- | --- |
| `data/feedback_axis.csv` | 본인이 축 카드에 남긴 피드백 1건 | `person`(임의 번호), `kind`(카드 종류 5개), `yes`. 199행, 70명 |
| `data/exposure_axis.csv` | 카드 종류 | 그 종류의 축 카드 구역을 본 리포트 수와 그중 피드백이 있는 리포트 수 |
| `data/cells.csv` | 문장 칸 | 칸 키, 피드백 수, 맞아요 수, 문장 제목. 72칸 435건 (본인, 친구, 합 피드백 전부) |

- 운영 DB에서 읽을 때 검수용 행과 운영자 방문은 뺌
- 사람 = 계정, 계정 없는 리포트는 리포트 하나를 한 사람으로
- `person`은 무작위로 다시 매긴 번호. 계정 id, 시각, MBTI, 축 이름은 싣지 않음
- 추출 쿼리는 운영 DB가 있어야 돌아서 저장소에 없음

카드 종류는 사주 쪽 글자와 본인이 고른 MBTI 글자의 관계다. 같으면 일치, 다르면 반전, 사주 쪽 방향이 약하면 유연. 사주 쪽 세기가 기준 이상이면 강한 일치, 강한 반전.

## 실행

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
for s in scripts/0*.py; do .venv/bin/python "$s"; done
```

05가 5분쯤 걸리고 나머지는 수 초. Python 3.14, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, matplotlib 3.11.2. 같은 환경에서 두 번 돌려 결과 CSV가 byte 단위로 같았음.

## 스크립트

| | 역할 | 주요 출력 |
|---|---|---|
| 01 | 카드 종류별 맞아요 비율과 윌슨 범위, 표본 요약 | `sample.csv`, `kind_rates.csv`, `side_rates.csv` |
| 02 | 노출 대비 응답률, 일치 쪽과 반전 쪽 카이제곱 | `response_rate.csv`, `response_side.csv` |
| 03 | 사람 단위 random intercept 로지스틱 회귀, LR test, Gauss-Hermite 30점과 60점 | `glmm.csv`, `glmm_nodes.csv` |
| 04 | 사람 안 permutation test, Fisher exact, sign test | `tests.csv`, `perm_null.csv` |
| 05 | 검정 방법별 기각률 simulation | `test_power.csv` |
| 06 | empirical Bayes 문장 순위를 사전분포 세 방식으로 | `rank_prior.csv`, `rank_groups.csv`, `rank_worst.csv`, `rank_mix.csv` |
| 07 | 그림 5장. fig5의 사람별 점만 `data/feedback_axis.csv`에서 바로 읽음 | `outputs/figures/site/fig1~5` |

주 가설은 결과 전에 하나로 정했다: 03의 반전 계수 = 0, 양측 5%. "차이 있음"은 사람 단위 두 방법(03 LR, 04 permutation)이 모두 5% 아래일 때.

## 알려진 문제

- random intercept 모형은 statsmodels 없이 scipy로 marginal likelihood를 직접 최대화한다. 일치 쪽 80건 중 아니에요가 2건이라 odds ratio의 Wald 범위가 넓고 경계 근처에서 정확하지 않다
- 05에서 LR test는 적합이 느려 300회만 돌렸다. 차이가 없을 때 기각률 7.3%는 이 횟수에서 5%와 구별되지 않는다
- 카드 종류와 문장이 1:1이라 반전 카드의 낮은 맞아요가 내용 탓인지 문장 탓인지 이 데이터로는 가를 수 없다
