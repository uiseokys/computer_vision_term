"""각 파일의 run()이 독립적으로 사용할 입출력과 2.2 연결부."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from functools import lru_cache

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PIPE = ROOT / "pipeline"
DATA = ROOT / "data"
POINTS = DATA / "points"
sys.path[:0] = [str(PIPE), str(ROOT / "provided")]
import detection as det  # noqa: E402
import description as desc  # noqa: E402
from homography import project, ransac, dlt  # noqa: E402,F401
import test_pairs  # noqa: E402

# 기본 출력과 기존 SIFT 대조군을 별도 폴더에 둔다.
DETECTOR = os.getenv("CV23_DETECTOR", "harris")
if DETECTOR not in ("harris", "sift"):
    raise ValueError("CV23_DETECTOR must be harris or sift")
OUTPUT = Path(os.getenv("CV23_RESULTS", ROOT / "results" / DETECTOR))
CACHE = Path(os.getenv("CV23_CACHE", HERE / ".cache"))
RATIO = 0.75
SEED = 42
PAIRS = ("0-1", "1-2", "2-3")
SIZES = ("1.5x", "2x", "3x")
ROTATIONS = ("15deg", "30deg", "90deg")


def folder(name):
    directory = OUTPUT / name
    directory.mkdir(exist_ok=True, parents=True)
    return directory


def table(name, rows, file="table.csv"):
    with (folder(name) / file).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def drawing():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.titleweight": "bold",
                         "axes.prop_cycle": plt.cycler(color=["#126489", "#cf561a", "#159176",
                                                            "#7a51a2", "#b28416", "#ab3659"])})
    return plt


def graph(name, fig, filename="figure.png"):
    fig.savefig(folder(name)/filename, dpi=155, bbox_inches="tight", facecolor="white")
    drawing().close(fig)


@lru_cache(maxsize=8)
def image(i, dataset=1):
    path = DATA / f"Set{dataset}_frames" / f"frame_{i:03d}.jpg"
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(path)
    return frame


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def copies():
    g = gray(image(0))
    for name, factor in zip(SIZES, test_pairs.FACTORS):
        yield name, *test_pairs.downscaled_copy(g, factor)
    for name, angle in zip(ROTATIONS, test_pairs.ANGLES):
        yield name, *test_pairs.rotated_copy(g, angle)


def features(g, detector=DETECTOR):
    """캐시에는 입력 및 검출/기술 코드의 지문을 붙여 다른 입력의 결과와 구분한다."""
    sig = hashlib.sha256(g.tobytes() + str(g.shape).encode() + detector.encode())
    for name in ("description.py", "detection.py"):
        sig.update((PIPE/name).read_bytes())
    path = CACHE / (sig.hexdigest() + ".npz")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        xy, d = desc.describe(*det.detect(g.astype(np.float32), detector))
        np.savez(path, xy=xy, d=d)
    with np.load(path) as f:
        return f["xy"], f["d"]


def neighbors(a, b):
    """직접 계산한 유클리드 최근접 두 점. 제곱 거리 전개로 큰 3차원 배열을 피한다."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(b) < 2 or len(a) == 0:
        raise ValueError("대응 후보가 부족합니다.")
    dists, indices = [], []
    bb = (b*b).sum(axis=1)
    for k in range(0, len(a), 256):
        q = a[k:k+256]
        dis = (q*q).sum(axis=1)[:, None] + bb - 2*(q @ b.T)
        rows = np.arange(len(q))
        j = np.argmin(dis, axis=1)
        first = dis[rows, j].copy()
        dis[rows, j] = np.inf
        second = dis.min(axis=1)
        dists.append(np.sqrt(np.maximum(0, np.column_stack([first, second]))))
        indices.append(j)
    return np.concatenate(indices), np.vstack(dists)


def select(nn, ratio=RATIO):
    j, d = nn
    use = np.arange(len(j)) if ratio is None else np.flatnonzero(d[:, 0] < ratio*d[:, 1])
    return np.column_stack([use, j[use]])


@lru_cache(maxsize=8)
def adjacent(i, detector=DETECTOR, dataset=1):
    x, a = features(gray(image(i, dataset)), detector)
    y, b = features(gray(image(i+1, dataset)), detector)
    return x, y, neighbors(a, b)


def matched(i, detector=DETECTOR, dataset=1, ratio=RATIO):
    x, y, nn = adjacent(i, detector, dataset)
    a, b = select(nn, ratio).T
    return x[a], y[b]


@lru_cache(maxsize=8)
def model(i, detector=DETECTOR, dataset=1):
    return ransac(*matched(i, detector, dataset), seed=SEED+i)


def marks():
    path = POINTS / "checkpoints.json"
    data = read_json(path)
    for i, pair in enumerate(PAIRS):
        pts = np.asarray(data[pair], float)
        if pts.shape != (5, 4) or not np.isfinite(pts).all():
            raise ValueError(f"{pair}에 정상적인 대응점 5쌍이 필요합니다.")
        for side in (0, 1):
            xy = pts[:, 2*side:2*side+2]
            if (xy < 0).any() or (xy >= image(i+side).shape[1::-1]).any():
                raise ValueError(f"{pair}의 좌표가 이미지 밖입니다.")
    return data, path.name


def error(H, x, y):
    return np.linalg.norm(project(H, x)-y, axis=1)


def evaluate(fa, fb, T):
    x, a = fa
    y, b = fb
    pairs = select(neighbors(a, b))
    ok = test_pairs.correct_matches(x, y, pairs, T)
    return dict(matches=len(ok), correct=int(ok.sum()),
                precision=float(ok.mean()) if len(ok) else None)
