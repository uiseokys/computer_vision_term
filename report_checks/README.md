# 보고서 검산과 추가 합성

저장소 최상위 폴더에서 아래 순서로 실행한다. 기본 결과가 포함되어 있으며, 26장 조합 검증을 실행할 때 그림 생성에 쓰이는 5프레임 간격 추출본이 없으면 자동으로 만든다. 검산 파일은 모두 `report_checks`에 있다. 각 명령은 해당 검산의 통계 또는 합성본을 갱신하며 원본 영상과 직접 지정한 좌표는 그대로 둔다.

```sh
python3 report_checks/E3/verify.py
python3 report_checks/E1a/verify.py
python3 report_checks/E1b/verify.py
python3 report_checks/combined/compare_detectors.py
python3 report_checks/combined/verify.py
python3 report_checks/harris/verify.py
python3 report_checks/harris/coordinates.py
python3 report_checks/harris/figures.py
```

마지막 두 명령은 그림 8~15의 좌표를 확인하고 사진 위에 매칭, 오차, 누락 위치 등을 다시 그린다. 마지막 명령에는 나눔고딕이 필요하다. 자동으로 찾지 못하면 `NANUM_FONT`에 글꼴 파일 경로를 지정한다. 그림은 `report_checks/harris/figures`에 저장한다. 검산 명령과 별개로 그림 7의 위치는 `python3 report_checks/E1b/locations.py`로 확인할 수 있다.

### 4.1~4.2절의 검출기와 기술자

- [표 3a](../results/harris/E1a/table.csv)의 인접 사진은 자동 매칭에서 추정한 모델의 인라이어를 센다. 모델과 독립적으로 표시한 [점별 오차](../report_checks/E1a/errors.csv)를 정합 정확도의 기준으로 삼았다. 축소본과 회전본은 제공된 정답 변환에서 거리가 2 px 미만인 매칭을 센다.
- [표 3b의 7조건](../report_checks/combined/detectors/comparison.csv)에서 `mean_px`는 기준 시드 42의 15점 평균이다. `seed_mean_px`와 `seed_sd_px`는 [기준 시드 10개](../report_checks/combined/detectors/seeds.csv)에 대한 평균과 표본표준편차다. 각 시드에 쌍의 앞 번호 0·1·2를 더한다. [쌍별 결과](../report_checks/combined/detectors/pairs.csv), [점별 결과](../report_checks/combined/detectors/errors.csv), [모델 행렬](../report_checks/combined/detectors/models.json), [시드별 비교 요약](../report_checks/harris/E1_seeds.csv)을 함께 저장한다.
- `base`는 강의식·1,000회·반복 재추정, `lecture`는 강의식·500회·재추정 1회, `BC`와 `ABC`는 개선 기술자·500회·재추정 1회다. 세 쌍 모두 거리비 0.75와 3 px를 유지한다. 검출기만 비교할 때는 같은 행을 비교한다.
- [SIFT 누적 및 제거 실험](../results/harris/E1b/table.csv)의 A는 검출 층에 따라 표본 간격을 1 또는 √2로 설정한다. Harris는 한 층이며 코드의 층 번호 0은 고정 스케일을 뜻한다. 따라서 간격 1로 고정하고 [강의식, 방향 보간 B, B+C, 성분 상한 C](../results/harris/E1b/harris.csv)를 6개 변환에서 비교했다. 표 3b의 Harris A+B+C는 적용 대상이 없어 빈칸(—)으로 표시했다.
- 표 6은 [요소 제거 실험](../results/harris/E1b/table.csv)에서 `step`이 `minus_A`, `minus_B`, `minus_C`인 행의 `delta_correct`와 `delta_precision_pp`다. 각 값은 한 요소를 제거한 뒤의 정답 수와 정밀도에서 A+B+C의 값을 뺀 차이다.
- [SIFT 90° 비교](../report_checks/E1b/comparison.csv)에서 A로 사라진 [8쌍](../report_checks/E1b/removed.csv)은 모두 경계에서 제외됐다. 강의식에도 같은 후보 조건을 적용하면 정답 1,043쌍이 일치했다.

### Harris 기준 E2~E9

| 위치 | 재현 자료와 해석 |
|---|---|
| 4.3절 | [표 7](../report_checks/harris/E2_summary.csv)은 재추정 전 합의 수의 합계를 매칭 수 합계로 나눈다. 99% 성공 확률의 필요 반복 횟수는 각 쌍에서 추정한 뒤 중앙값을 취한다. 조건별 실제 실행은 1,000회다. |
| 4.4절 | [표 8](../results/harris/E3/table.csv)과 [모델](../results/harris/E3/models.json)은 같은 자동 매칭에서 뽑은 4점과 합의 집합을 사용한다. [점별 오차](../results/harris/E3/errors.csv)는 추정에 사용하지 않은 15쌍에서 계산했다. |
| 4.5절 | [270개 4점 모델](../report_checks/harris/E4_models.csv)의 합의 수를 저장된 실험과 대조했다. [조건별 검증 오차](../report_checks/harris/E4_comparison.csv)는 조건당 세 쌍 × 5점 × 10회다. 500회, 3 px에서 3.601 px로 가장 작았다. |
| 4.6절 | [표 10](../report_checks/harris/E5_summary.csv)의 분모는 유효 영역 4,808,096개다. [두 보간법의 12조건](../report_checks/harris/E5_comparison.csv)은 정상일 때 0개, 실제 쓰기 함수에서 한 픽셀을 건너뛸 때 1개를 검출했다. 미기록 값 −1과 검정 0을 구분한다. |
| 4.7절 | [표 11](../report_checks/harris/E6_summary.csv)은 각 폭에서 세 쌍의 평균이다. 경계와 잔상 위험 지표는 밝기 기반 간접값이다. 아래 확대부는 [2–3 합성본](../results/harris/E6/)의 x=339~372, y=376~389다. |
| 4.8절 | [프레임 간격](../results/harris/E7/table.csv)마다 마지막 번호가 달라 [공통 720번](../report_checks/harris/E7_comparison.csv)도 평가했다. 평균은 60프레임 간격에서 가장 작지만 두 번째 점은 오차가 가장 컸다. |
| 4.9절 | [네 기준](../results/harris/E8/all_references.csv)의 `area_0`~`area_3`은 면적 배율, `raw_width`와 `raw_height`는 자르거나 축소하기 전 크기다. 분모가 영상 안에서 0을 지나면 `inf`다. 1·2번 모두 유한했고 1번의 최대 면적 배율과 캔버스가 더 작았다. [검산](../report_checks/harris/E8_reference_comparison.csv) |
| 4.10절 | [Set 2](../results/harris/E9/table.csv)의 매칭 664쌍 중 548쌍이 인라이어였다. [영역별 통계](../report_checks/harris/E9_inlier_regions.csv)에서 상단(y < 415)에 533쌍이 몰렸다. 우측 하단(x ≥ 850, y ≥ 600)의 8쌍은 모두 탈락했다. 인형의 452.01 px는 별도로 표시한 5쌍의 평균이다. |
| 5절 | [재추정 비교](../report_checks/harris/refit.csv)는 정규화한 4점, 1회, 반복 순으로 3.578, 3.257, 3.297 px다. [동점·퇴화 검사](../report_checks/harris/beyond_lecture.csv)와 [분모 검사](../report_checks/harris/E8_denominator.csv)는 Harris 기준이다. [저대비 극값 제거](../report_checks/beyond_lecture.csv)는 SIFT 검출기에만 해당한다. |

### 5절의 추가 조합

[Harris 조합 실험](../report_checks/combined/harris/comparison.csv)은 B+C, 500회, 3 px, 재추정 1회, 혼합 폭 50 px를 적용했다. 기본 설정과 비교해 네 장의 인라이어는 394쌍에서 460쌍으로 늘고 오차는 3.297에서 3.298 px로 거의 같았다. 30프레임 간격 26장은 720번을 360번으로 옮긴 5점에서 3.108에서 3.071 px로 줄었다. 평가점이 달라 두 입력은 각각의 기본 결과와 비교했다. 혼합 폭은 좌표 오차를 평가한 후 합성 단계에만 사용했다. 여러 설정을 함께 바꿨으므로 차이를 한 요소의 효과로 단정하기 어렵다.

- [네 장의 변환](../report_checks/combined/harris/four.json)과 [26장의 변환](../report_checks/combined/harris/step30.json)에는 원본 번호, 기준 번호, 쌍별 행렬과 오차가 있다.
- `python3 report_checks/combined/verify.py --detector sift`는 [기존 SIFT A+B+C 비교](../report_checks/combined/sift/comparison.csv)를 다시 계산한다. 기본 합성본과 Harris 통계는 바뀌지 않는다.

### E3 재측정과 기존 검산 기록

작성자는 0–1 쌍의 1번 모서리를 [세 번 다시 지정](../report_checks/E3/E3_clicks.csv)하고 당시의 **SIFT** 모델을 검산했다. `python3 report_checks/E3/verify.py`는 그때의 입력 사본으로 [기존 결과](../report_checks/E3/verification.txt)를 대조한다. [재측정 방법](../report_checks/E3/README.md)과 [측정 화면](../report_checks/E3/start.html)을 보존했다.

최종 보고서의 [Harris 추가 검산](../report_checks/harris/E3_sensitivity.csv)은 같은 좌표 성분만 다시 사용했다. 두 행렬과 나머지 14점을 고정했을 때 15점 평균 차이(재추정 − 4점)는 −0.318, −0.328, −0.332 px였다. 최초 15점에서 한 점씩 제외한 15가지 경우에도 재추정 오차가 작았다. 이 추가 계산은 Codex가 실행했고 표 8에는 처음 지정한 검증점의 결과를 유지했다.

기존 검산 명령의 SIFT 결과는 각 실험의 원래 폴더에 보존했다. Harris 검산은 `report_checks/harris/verify.py`에서 해당 검산 코드에 `--harris`를 전달한다. `report_checks/E5/sift_skip_1.csv`는 초기 SIFT 최근접 여섯 조건의 기록이다.
