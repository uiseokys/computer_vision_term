# 구현과 비교 실험

모든 명령은 저장소 최상위 폴더에서 실행한다. [입력 자료](../data/README.md)와 [보고서 검산](../report_checks/README.md)은 별도로 정리했다.

## 단계별 코드 (pipeline)

| 단계 | 파일 | 내용 |
|---|---|---|
| 검출 | [detection.py](../pipeline/detection.py) | `detect()`가 SIFT와 Harris 중 하나를 선택한다. SIFT는 옥타브 2개, 옥타브마다 Gaussian 5장과 DoG 4장을 만들고 가운데 두 층에서 이웃 26개와 비교한다. Harris는 Sobel 미분, 구조 텐서, 응답 R, 임계값, 5×5 국소 최댓값 순서다. |
| 기술 | [description.py](../pipeline/description.py) | `describe()`가 36칸 히스토그램으로 주방향을 정하고, 그 방향으로 돌린 16×16 창을 4×4 셀의 8칸 히스토그램으로 요약해 L2 정규화한다. |
| 매칭 | [matching.py](../pipeline/matching.py) | `lowe_ratio_test()`가 최근접 거리 d1과 다음 거리 d2에서 d1 < 0.75 × d2인 쌍만 남긴다. |
| 호모그래피 | [homography.py](../pipeline/homography.py) | `dlt()`가 좌표를 정규화하고 Ah = 0을 SVD로 푼다. `ransac()`은 4쌍씩 뽑아 최대 합의 집합을 찾고 그 집합 전체로 다시 맞춘다. |
| 연결 | [chaining.py](../pipeline/chaining.py) | `chain_homographies()`가 인접 변환을 곱해 모든 프레임을 기준 프레임(frame_001)으로 옮긴다. |
| 워핑 | [warping.py](../pipeline/warping.py) | `inverse_warp()`는 역행렬과 쌍선형 보간을 쓰고 −1로 채운 임시 배열에서 기록 여부를 판정한다. `forward_warp()`는 정방향 최근접 비교본이다. |
| 블렌딩 | [blending.py](../pipeline/blending.py) | `alpha_map()`이 각 행의 겹침 구간에서 가중치를 1에서 0으로 줄인다. |

[main.py](../pipeline/main.py)의 `run()`에서 처리 순서를 볼 수 있다.

## 실험별 측정 (experiments)

`python3 experiments/run.py --experiment E1a`에서 마지막 값을 실험 이름으로 바꾼다. `all`은 전체 실험을 실행한다. 다음 결과는 Harris를 기본으로 사용한 실험이다.

| 파일 | 바꾸는 조건과 측정값 |
|---|---|
| [E1a.py](../experiments/E1a.py) · [결과](../results/harris/E1a/table.csv) | Harris와 SIFT 검출기. 축소본은 `test_pairs.py`의 정답 변환에서 오차가 2 px 미만인 정답 수와 정밀도를 적는다. 인접 쌍은 검출기별 RANSAC 모델에서 3 px 미만인 인라이어 수와 그 비율을 적는다. 직접 고른 15쌍의 오차는 별도 검산으로 확인한다. |
| [E1b.py](../experiments/E1b.py) · [결과](../results/harris/E1b/table.csv) | 강의식 기술자 → A(표본 간격) → AB(방향 보간) → ABC(성분 상한), 그리고 요소를 하나씩 뺀 BC, AC, AB. Harris에서는 강의식, B, BC, C를 비교한다. |
| [E2.py](../experiments/E2.py) · [결과](../results/harris/E2/table.csv) | 거리비 off, 0.6, 0.75, 0.9. 매칭 수, 인라이어 비율, 99% 신뢰도에 필요한 반복 횟수. |
| [E3.py](../experiments/E3.py) · [결과](../results/harris/E3/table.csv) | 정규화 유무와 4점 추정·인라이어 재추정을 조합한 네 조건에서 수동 검증점의 평균 재투영 오차를 비교한다(표 8). |
| [E4.py](../experiments/E4.py) · [결과](../results/harris/E4/table.csv) | 반복 20·100·500회와 임계값 1·3·10 px. 시드 42~51의 10회 평균과 표본분산. |
| [E5.py](../experiments/E5.py) · [결과](../results/harris/E5/table.csv) | 정방향·역방향, 최근접·쌍선형의 빈 픽셀 수. |
| [E6.py](../experiments/E6.py) · [결과](../results/harris/E6/table.csv) | 혼합 폭 0·10·50·200 px와 전체 겹침의 경계·잔상 지표. |
| [E7.py](../experiments/E7.py) · [결과](../results/harris/E7/table.csv) | 프레임 간격 5·15·30·60. 쌍당 인라이어와 360번 기준 누적 오차. |
| [E8.py](../experiments/E8.py) · [결과](../results/harris/E8/table.csv) | 기준 0~3번을 한 번에 비교한다. 네 기준의 면적과 캔버스는 [all_references.csv](../results/harris/E8/all_references.csv)에, 기존 0·1번 결과는 table.csv와 areas.csv에 있다. |
| [E9.py](../experiments/E9.py) · [결과](../results/harris/E9/table.csv) | Set 2의 300번과 450번 두 장에 같은 파이프라인을 적용한다. 먼 배경, 지붕, 1 m 안의 인형에서 예측 위치와 관측 위치의 거리를 잰다. |

- E1a의 [table.csv](../results/harris/E1a/table.csv)에서 `rule=ransac_inliers_3px`이면 `correct`와 `precision` 열은 인라이어 수와 비율이다. `rule=known_T_2px`이면 두 열은 정답 수와 정밀도다.
- E2와 E4의 `inliers`는 재추정 전 4점 모델의 합의 수, `refit_inliers`는 재추정 후의 값이다.
- E2의 `estimated_iterations_99`는 그 실행에서 찾은 합의 비율로 계산하므로 모델을 찾지 못한 실행에서는 과대 추정된다. `baseline_iterations_99`는 기본 모델에 맞는 매칭 비율로 계산한 값이다.
- E6의 두 지표는 밝기 차이를 이용한 간접값이며 이중 윤곽의 개수를 뜻하지 않는다. 그림 12의 아래 행은 [E6 합성본](../results/harris/E6/) 중 `2-3_0.png`부터 `2-3_full.png`까지 다섯 장에서 같은 건물 모서리(왼쪽 위 기준 x=339~372, y=376~389)를 확대한 것이다.

## 검증점과 비교점을 새로 지정하는 경우

**기존 측정값을 재현할 때는 이 단계를 건너뛴다.** 좌표를 새로 확정하면 해당 실험의 입력 파일이 바뀐다.

겹침 영역에 점들이 고르게 분포하도록 건물 모서리 등 식별하기 쉬운 지점을 고른다. 추출한 두 사진에서 같은 위치를 직접 표시한다. 자동 매칭 결과는 클릭 화면에 표시하지 않는다. 왼쪽 사진에서 한 번, 같은 지점을 오른쪽 사진에서 한 번 클릭하고 5쌍을 채우면 Enter로 확정한다. Backspace는 마지막 클릭 취소, Esc는 중단이다.

```sh
python3 experiments/mark_points.py               # E3 검증점: 인접 세 쌍, 5쌍씩 → checkpoints.json
python3 experiments/mark_points.py --target E9   # Set 2 먼 배경, 지붕, 1 m 안의 인형 5쌍씩 → parallax_points.json
python3 experiments/mark_points.py --target E7   # 360번과 끝 프레임의 같은 5점 → interval_points.json
```

E7에서는 첫 쌍에서 고른 왼쪽 5점을 고정하고 이후에는 오른쪽만 클릭한다. 저장하면 해당 실험이 다시 실행되며 이전 좌표 파일은 시각을 붙인 이름으로 같은 폴더에 남는다.

## 라이브러리 사용 범위

직접 구현한 파이프라인에서 OpenCV는 영상 입출력, 색 변환, 점과 선 그리기에 사용한다. 검출, 기술, 매칭, DLT, RANSAC, 워핑, 블렌딩은 NumPy로 작성했고 선형대수는 `numpy.linalg`를 쓴다. 실험 그래프와 최초 좌표 지정에는 Matplotlib을 사용했다. E3 추가 검증의 확대 화면과 클릭 기록은 브라우저에서 HTML과 JavaScript로 처리한다. 수업 제공 파일 `extract_frames.py`와 `test_pairs.py`는 그대로 사용하며, `test_pairs.py`의 자체 점검용 검출기와 매처는 호출하지 않는다.

## 참고와 기록

- E1b의 세 변경은 D. G. Lowe, [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), IJCV 60, 91–110 (2004), §§5–6.1에서 착안했다. 검출기의 초기 σ = 1.6과 저대비 극값 제거는 같은 논문 §§3–4를 참고했다. 논문의 옥타브당 3구간과 보간 후 임계값 0.03을 이번 구현에서는 2구간(√2 간격)과 보간 전 `|DoG| / 255 > 0.01`로 바꿨다.
- R. Szeliski, [Image Alignment and Stitching: A Tutorial](https://www.microsoft.com/en-us/research/wp-content/uploads/2004/10/tr-2004-92.pdf), §§2.2–2.3, 4.3 식 (120), 5.2.
- 보고서 6절과 [개발 기록](../docs/LOG.md)에 본인의 판단과 AI를 사용한 작업을 구분했다. [실험 전 예상 초안](../docs/predictions.md)은 2.2 결과를 알고 작성한 2.3 실행 전 AI 초안이다. 보고서 문장은 실험 이후 검토하고 다듬었다. 최종 검출기 결정과 재실험 시점은 개발 기록 마지막에 구분했다.
