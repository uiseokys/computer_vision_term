# Image Panorama Stitching

**2026-2 컴퓨터 비전 텀 프로젝트** · 스마트폰으로 촬영한 동영상에서 프레임을 추출하고 NumPy로 파노라마를 합성했다. 같은 장면에서 검출기, 매칭 조건, 호모그래피 추정, 워핑, 블렌딩을 바꿔 정합 오차와 왜곡을 비교했다.

![Set 1에서 Harris 검출기와 SIFT 기술자로 합성한 야간 파노라마](results/panorama/harris/panorama.png)

[전체 투영](results/panorama/harris/panorama_full.png) · [SIFT 비교본](results/panorama/sift/panorama.png) · [Set 2 시차 사례](results/harris/E9/panorama.png) · [실험별 결과](results/harris/) · [검산 방법](report_checks/README.md)

## 실행

Python 환경에서 저장소 최상위 폴더를 기준으로 실행한다. 기본 실험에 필요한 프레임과 직접 지정한 검증점은 포함되어 있다. 재현에 사용한 환경은 Python 3.14.6, NumPy 2.5.4, OpenCV 5.1.0, Matplotlib 3.11.2다.

```sh
python3 -m pip install -r requirements.txt
python3 pipeline/main.py
python3 pipeline/main.py --detector sift
python3 experiments/run.py --experiment all
```

개별 실험은 `--experiment`에 이름을 지정한다. 예를 들어 호모그래피 정규화와 재추정은 다음과 같이 재현한다.

```sh
python3 experiments/run.py --experiment E3
python3 experiments/run.py --experiment E3 --detector sift
```

- **기본 설정**은 Harris 검출기, 강의식 SIFT 기술자, 거리비 0.75, 정규화 DLT, RANSAC 1,000회·3 px, 반복 재추정, 기준 프레임 1번, 역방향 쌍선형 보간과 전체 겹침 혼합이다.
- E1a는 두 검출기를 비교하고 E1b는 SIFT 기술자의 개선 효과와 Harris의 고정 스케일 조건을 비교한다. E2~E9는 기본적으로 Harris를 쓴다. [SIFT의 초기 실험 통계](results/sift/)도 보존했다.
- 실험을 실행하면 해당 검출기의 결과가 갱신된다. 원래 결과를 유지하려면 `CV23_RESULTS` 환경 변수로 실험 출력 경로를 바꾸거나 파노라마 실행 시 `--output`을 지정한다.
- E7은 [5프레임 간격으로 추출한 155장](data/frames5/)을 사용한다. 모든 실험은 저장된 사진으로 실행할 수 있다. 동영상에서 사진을 다시 추출하려면 [촬영 자료와 추출 방법](data/README.md)을 참고한다.

## 주요 결과

제자리 회전으로 촬영한 Set 1에서는 인접 프레임의 정합을 우선해 **Harris**를 선택했다. 기본 설정에서 세 쌍의 인라이어 합계는 비슷했지만 Harris의 인라이어 비율이 높았고 시드를 바꾼 10회 모두 수동 검증점 오차가 작았다.

| 검출기 | 인라이어 / 전체 매칭 | 인라이어 비율 | 검증점 오차, 기준 시드 42 | 검증점 오차, 10회 평균 |
|---|---:|---:|---:|---:|
| Harris | 394 / 597 | 66.0% | 3.297 px | 3.317 px |
| SIFT | 395 / 858 | 46.0% | 3.487 px | 3.600 px |

[인접 프레임과 축소본](results/harris/E1a/table.csv) · [검출기별 7가지 조합](report_checks/combined/detectors/comparison.csv) · [시드별 오차](report_checks/combined/detectors/seeds.csv)

2배 축소본에서는 SIFT가 253쌍, Harris가 2쌍을 맞혔다. 옆으로 걸으며 촬영한 Set 2에서는 인라이어 비율이 82.5%였지만 가까운 인형의 평균 오차가 452.01 px였다. 먼 배경 위주로 맞춘 하나의 호모그래피로는 깊이에 따른 시차를 보정하기 어려웠다.

## 코드와 실험 자료

| 위치 | 내용 |
|---|---|
| [pipeline/](pipeline/) | 검출부터 블렌딩까지 단계별 구현과 실행 파일. [독립 실행 예제](pipeline/standalone/)에는 Harris.py와 SIFT.py가 있다. |
| [experiments/](experiments/) | E1a, E1b, E2~E9 및 수동 대응점 지정 도구 |
| [data/](data/) | 영상 트랙만 담은 MOV 2개, 기본 추출본 10장, E7용 155장, 추출 기록, [수동 검증점](data/points/) |
| [provided/](provided/) | 수업에서 제공한 프레임 추출과 정답 변환 생성·채점 코드 |
| [results/](results/) | 파노라마, 실험별 통계, 호모그래피 및 비교 이미지 |
| [report_checks/](report_checks/) | 보고서의 재측정, 픽셀 누락 검사, 검출기 조합 비교 및 그림 생성 코드 |

[실험별 명령과 해석](docs/EXPERIMENTS.md) · [개발 및 AI 사용 기록](docs/LOG.md) · [실험 전 예상 초안](docs/predictions.md)
