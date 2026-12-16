# 촬영 자료와 프레임 추출

| 입력 | 촬영 조건 | 추출 사진 | 추출 기록 |
|---|---|---|---|
| [Set1.MOV](Set1.MOV) | 제자리 회전 · 774프레임 | [4장](Set1_frames/), 원본 4·297·555·770번 | [summary.json](Set1_frames/summary.json) · [manifest.csv](Set1_frames/manifest.csv) |
| [Set1.MOV](Set1.MOV) | E7과 26장 조합 검증 | [155장](frames5/), 원본 0~770번에서 5프레임 간격 | [summary.json](frames5/summary.json) · [manifest.csv](frames5/manifest.csv) |
| [Set2.MOV](Set2.MOV) | 측면 이동 · 827프레임 | [6장](Set2_frames/), 원본 0·150·300·450·600·750번 | [summary.json](Set2_frames/summary.json) · [manifest.csv](Set2_frames/manifest.csv) |

공개용 동영상은 재인코딩 없이 촬영본의 영상 트랙만 복사해 만들었다. GPS 위치 정보와 오디오를 제외했다. 두 파일 모두 원본과 공개본을 OpenCV로 디코딩해 전체 1,601프레임의 픽셀값을 대조했다.

## 촬영 조건

두 영상은 iPhone 18 Pro Max의 후면 메인 카메라 1×, 가로 1920×1080, 30 fps에서 촬영했다. 초점과 노출을 고정하고 손떨림 보정을 껐다. 수평 화각 70°를 가정한 Set 1의 회전각 추정치는 80.6°다. 과제 상한을 0.6° 넘지만 수업 제공 추출기는 90°를 초과할 때 상한 경고를 낸다.

Set 2는 iPhone 측정 앱으로 출발점과 도착점에 둔 두 물체 사이의 거리 2.82 m와 촬영 위치의 발끝에서 인형까지의 거리 0.85~0.9 m를 쟀다. 두 값은 촬영 환경을 기록한 근사치다. 기본 추출로는 양 끝 사진에 인형이 보이지 않아 150프레임 간격으로 추출했다. E9는 인형이 함께 보이는 300번과 450번을 쓴다.

## 추출 재현

저장소 최상위 폴더에서 실행한다. 아래 명령은 같은 출력 폴더의 기존 프레임을 다시 생성한다.

```sh
python3 provided/extract_frames.py data/Set1.MOV -o data/Set1_frames
python3 provided/extract_frames.py data/Set2.MOV --set 2 --every 150 -o data/Set2_frames
```

E7과 26장 조합 검증은 `data/frames5/`의 추출본을 사용한다. 사진이 누락되면 제공 스크립트로 다시 추출한다. 직접 추출할 때는 다음 명령을 쓴다.

```sh
python3 provided/extract_frames.py data/Set1.MOV --set 1 --every 5 -o data/frames5
```

영상을 다시 읽을 때만 HEVC를 지원하는 OpenCV 환경이 필요하다. 환경에 따라 제공 스크립트의 `--ffmpeg` 옵션을 사용할 수 있지만, 재인코딩하면 픽셀과 실험 수치가 달라질 수 있다.

## 평가 좌표

- [checkpoints.json](points/checkpoints.json)에는 Set 1 인접 프레임 세 쌍에 직접 지정한 대응점이 5쌍씩 있다.
- [interval_points.json](points/interval_points.json)은 E7에서 360번과 공통 끝점 720번 및 간격별 마지막 프레임을 비교하는 좌표다.
- [parallax_points.json](points/parallax_points.json)에는 E9의 배경·지붕·인형에 지정한 대응점이 각 5쌍씩 있다.

기존 결과를 재현할 때는 점을 다시 찍을 필요가 없다. [실험 안내](../docs/EXPERIMENTS.md)에 새로 지정하는 절차를 정리했다.
