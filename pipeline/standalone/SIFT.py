"""컴퓨터 비전 과제 2.2 · SIFT 검출기 → SIFT 기술자 → Lowe 매칭

실행   python pipeline/standalone/SIFT.py
입력   data/Set1_frames/frame_000.jpg와 frame_001.jpg
사용   xy, descriptors = sift(gray)    # 0~255 흑백 배열

강의 6의 76~78쪽처럼 해상도가 다른 두 옥타브에서 DoG 극값을 찾는다.
기술자와 거리비 계산은 두 파일에서 동일하게 구현했다. 서로 import할 필요가 없다.

읽는 순서   main → extract_frame → extract_features → detect_sift
매칭 창     대응점 연결선만 표시한다. A 키로 전체 보기, Esc 키로 처음 화면 복귀.
"""

from pathlib import Path
from typing import NamedTuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection


# 입력과 설정. 아래 수치는 이 실습의 기본값이다.
FRAME_DIR = Path(__file__).resolve().parents[2] / "data" / "Set1_frames"
IMAGE_A = FRAME_DIR / "frame_000.jpg"
IMAGE_B = FRAME_DIR / "frame_001.jpg"
CONTRAST = 0.01       # |DoG| / 255 기준
RATIO = 0.75          # 가장 가까운 거리 / 두 번째 거리의 상한
MAX_LINES = 40        # 그림에 처음 보이는 연결선 수. 전체 매칭 개수는 제한하지 않는다.


# 1. 가우시안 필터 ------------------------------------------------------

def gaussian_kernel(kernel_size, sigma):
    """중심에서 멀수록 작은 가중치를 주고, 합이 1이 되도록 정규화한다."""
    center = kernel_size // 2
    kernel = np.zeros((kernel_size, kernel_size), dtype=float)
    for i in range(kernel_size):
        for j in range(kernel_size):
            x, y = j - center, i - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def zero_padding(image, pad):
    height, width = image.shape
    padded = np.zeros((height + 2 * pad, width + 2 * pad), dtype=image.dtype)
    padded[pad:pad + height, pad:pad + width] = image
    return padded


def gaussian_filter(image, kernel_size, sigma):
    """가우시안은 대칭 커널이므로 같은 위치끼리 곱하고 더하면 된다."""
    h, w = image.shape
    kernel = gaussian_kernel(kernel_size, sigma)
    padded = zero_padding(image, kernel_size // 2)
    result = np.zeros((h, w), dtype=np.float32)
    for u in range(kernel_size):
        for v in range(kernel_size):
            # 커널의 한 칸에 해당하는 모든 픽셀을 한 번에 누적한다.
            result += kernel[u, v] * padded[u:u + h, v:v + w]
    return result


# 2. SIFT 특징점 검출 (강의 76~78쪽) --------------------------------------------

SIGMA = 1.6
K = np.sqrt(2.0)           # 두 구간을 지나면 σ가 두 배가 된다.


def gaussian_scale_space(image, base_sigma=0.0):
    """한 옥타브에서 G0~G4를 만든다. 입력에 이미 적용된 블러는 중복하지 않는다."""
    gaussians = []
    for level in range(5):
        target = SIGMA * K**level
        # 연속된 가우시안 블러는 분산이 더해진다.
        extra = np.sqrt(target**2 - base_sigma**2)
        if extra == 0:
            gaussians.append(image)
        else:
            size = 2 * int(np.ceil(3 * extra)) + 1
            gaussians.append(gaussian_filter(image, size, extra))
    return gaussians


def downsample(image):
    h, w = image.shape
    # 두 줄마다 한 줄씩, 두 열마다 한 열씩 선택한다. 홀수 길이의 마지막 칸은 제외한다.
    return image[:h - h % 2:2, :w - w % 2:2].copy()


def next_octave(gaussians):
    # G2(σ=3.2)를 절반으로 줄이면 새 픽셀 기준으로는 이미 σ=1.6이다.
    base = downsample(gaussians[2])
    return gaussian_scale_space(base, base_sigma=SIGMA)


def compute_dog(gaussians):
    # 부호를 유지해야 극대점과 극소점을 모두 찾을 수 있다.
    return [b - a for a, b in zip(gaussians, gaussians[1:])]


def detect_extrema(dogs, octave):
    """D1, D2에서 앞 층 9개 + 현재 층 8개 + 뒤 층 9개를 모두 비교한다."""
    h, w = dogs[0].shape
    points = []
    for s in range(1, len(dogs) - 1):
        center = dogs[s][1:-1, 1:-1]
        is_max = np.ones(center.shape, dtype=bool)
        is_min = np.ones(center.shape, dtype=bool)

        for ds in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (ds, dy, dx) == (0, 0, 0):
                        continue
                    neighbor = dogs[s + ds][1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
                    is_max &= center > neighbor
                    is_min &= center < neighbor

        # 가장자리를 제외했으므로 원래 인덱스로 돌아갈 때 1씩 더한다.
        ys, xs = np.nonzero(is_max | is_min)
        for y, x in zip(ys + 1, xs + 1):
            points.append((int(x), int(y), octave, s, float(dogs[s][y, x])))
    return points


def contrast_threshold(keypoints, threshold=CONTRAST):
    return [kp for kp in keypoints if abs(kp[4]) / 255.0 > threshold]


def detect_sift(gray, threshold=CONTRAST):
    """두 옥타브의 가우시안 영상과 (x, y, 옥타브, 층, DoG 값)을 반환한다."""
    first = gaussian_scale_space(gray.astype(np.float32))
    pyramid = [first, next_octave(first)]
    keypoints = []
    for octave, gaussians in enumerate(pyramid):
        dogs = compute_dog(gaussians)
        extrema = detect_extrema(dogs, octave)
        keypoints.extend(contrast_threshold(extrema, threshold))
    return pyramid, keypoints


# 3. 주방향 할당과 회전 정렬 (강의 86~88쪽) ------------------------------------

def compute_orientation(image, x, y):
    """16×16 안의 기울기 크기를 10도씩 36칸에 누적한다."""
    # 짝수 크기이므로 정수 좌표 사이의 4픽셀 평균을 이용해 중심을 맞춘다.
    # 19×19 → 반 픽셀 이동 후 18×18 → 상하좌우 중앙 차분 후 16×16
    p = image[y-9:y+10, x-9:x+10].astype(float)
    p = (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:]) / 4
    gx = p[1:-1, 2:] - p[1:-1, :-2]
    gy = p[2:, 1:-1] - p[:-2, 1:-1]

    magnitude = np.sqrt(gx**2 + gy**2)
    orientation = np.degrees(np.arctan2(gy, gx)) % 360
    histogram = np.zeros(36)
    for angle, weight in zip(orientation.flat, magnitude.flat):
        histogram[int(angle / 10) % 36] += weight

    # 이미지의 y축이 아래로 향하므로 0도는 오른쪽, 90도는 아래쪽이다.
    dominant_angle = int(np.argmax(histogram)) * 10 + 5
    return gx, gy, magnitude, orientation, histogram, dominant_angle


def assign_orientation(pyramid, keypoints):
    """유효한 각 점에 36칸 히스토그램의 대표 방향 하나를 추가한다."""
    oriented = []
    for x, y, o, s, value in keypoints:
        img = pyramid[o][s]
        h, w = img.shape
        if not (9 <= x < w - 9 and 9 <= y < h - 9):
            continue

        _, _, _, _, hist, theta = compute_orientation(img, x, y)
        if hist.max() > 0:
            oriented.append((x, y, o, s, value, theta))
    return oriented


def bilinear(img, X, Y):
    """실수 좌표 (X, Y)에서 인접한 네 픽셀을 이용해 밝기를 보간한다."""
    i = np.floor(X).astype(int)
    j = np.floor(Y).astype(int)
    dx, dy = X - i, Y - j

    # 먼저 위아래 두 행을 각각 가로로 보간한 뒤 세로로 보간한다.
    top = (1 - dx) * img[j, i] + dx * img[j, i + 1]
    bottom = (1 - dx) * img[j + 1, i] + dx * img[j + 1, i + 1]
    return (1 - dy) * top + dy * bottom


def rotated_grid(x, y, theta):
    """정렬된 16×16 격자의 각 점을 가우시안 이미지의 좌표로 되돌린다."""
    # 16개의 표본은 각 축에서 -7.5부터 +7.5까지 분포한다.
    row, col = np.indices((16, 16))
    u, v = col - 7.5, row - 7.5

    t = np.radians(theta)
    c, sn = np.cos(t), np.sin(t)
    X = x + c * u - sn * v
    Y = y + sn * u + c * v

    return X, Y


# 4. SIFT 기술자 (강의 90~91쪽) ------------------------------------------------

def make_descriptor(img, x, y, theta):
    """강의 90~91쪽의 4×4 셀, 셀당 8방향, L2 정규화 기술자를 만든다."""
    X, Y = rotated_grid(x, y, theta)
    h, w = img.shape

    # 중앙 차분(±1)과 쌍선형 보간에 필요한 여백이 없으면 이 점은 건너뛴다.
    if X.min() < 1 or X.max() >= w - 2 or Y.min() < 1 or Y.max() >= h - 2:
        return None

    # 주방향에 맞춰 원본에서 표본을 읽고, 각 기울기 방향에서는 주방향을 뺀다.
    gx = bilinear(img, X + 1, Y) - bilinear(img, X - 1, Y)
    gy = bilinear(img, X, Y + 1) - bilinear(img, X, Y - 1)

    mag = np.sqrt(gx**2 + gy**2)
    angle = (np.degrees(np.arctan2(gy, gx)) - theta) % 360

    # 22.5도를 더한 뒤 나누면 0°, 45°, ..., 315° 중 가장 가까운 방향을 고른다.
    row, col = np.indices((16, 16))
    bins = ((angle + 22.5) // 45).astype(int) % 8
    hist = np.zeros((4, 4, 8))
    # 같은 셀과 방향에 들어간 모든 픽셀의 기울기 크기를 빠짐없이 누적한다.
    np.add.at(hist, (row // 4, col // 4, bins), mag)

    # 셀을 행 순서로 연결하면 4 × 4 × 8 = 128개 성분이 된다.
    d = hist.ravel()  # 행 → 열 → 방향 순서
    norm = np.sqrt(np.sum(d**2))
    if norm == 0:
        return None
    return d / norm  # L2 정규화


def describe_keypoints(pyramid, oriented):
    """최종 특징점과 기술자 행의 순서를 일치시킨다."""
    points, descriptors = [], []

    for kp in oriented:
        x, y, o, s, value, theta = kp
        d = make_descriptor(pyramid[o][s], x, y, theta)
        if d is not None:
            points.append(kp)
            descriptors.append(d)

    return points, np.asarray(descriptors, dtype=np.float32).reshape(-1, 128)


# 5. 최근접 이웃과 Lowe의 거리비 검사 (강의 95쪽) ------------------------------

def lowe_ratio_test(descriptors_a, descriptors_b, ratio=RATIO):
    """A의 각 기술자와 B에서 가장 가까운 두 기술자 사이의 유클리드 거리를 비교한다.

    matches는 통과한 (A 인덱스, B 인덱스) 쌍이다. neighbors와 distances는
    탈락한 점도 포함해 A의 각 행에 [최근접, 차근접] 순서로 후보와 거리를 저장한다.
    """
    if not 0 < ratio < 1:
        raise ValueError("거리비 임계값은 0과 1 사이여야 합니다.")

    matches = []
    neighbors = np.full((len(descriptors_a), 2), -1, dtype=int)
    distances = np.full((len(descriptors_a), 2), np.inf)
    if len(descriptors_b) < 2:
        return np.empty((0, 2), dtype=int), neighbors, distances

    # 한 번에 A의 한 점만 처리해 (N, M, 128) 배열을 만들지 않는다.
    target = np.asarray(descriptors_b, dtype=float)
    for i, feature in enumerate(descriptors_a):
        diff = target - feature
        d = np.sqrt(np.sum(diff**2, axis=1))

        j1 = np.argmin(d)
        d1 = d[j1]
        d[j1] = np.inf             # 첫 번째 후보를 제외하고 다음 최솟값 탐색
        j2 = np.argmin(d)
        d2 = d[j2]
        neighbors[i] = (j1, j2)
        distances[i] = (d1, d2)

        # 강의 95쪽의 d1 / d2 < ratio와 같다. 두 후보가 모두 거리 0이면 탈락한다.
        if d1 < ratio * d2:
            matches.append((i, j1))

    return np.asarray(matches, dtype=int).reshape(-1, 2), neighbors, distances


# 6. 검출기와 기술자 연결 --------------------------------------------------------

def extract_features(gray, threshold=CONTRAST):
    """검출과 기술자 계산은 옥타브 좌표에서 하고 최종 좌표만 원본으로 환산한다."""
    pyramid, keypoints = detect_sift(gray, threshold)
    oriented = assign_orientation(pyramid, keypoints)
    oriented.sort(key=lambda kp: abs(kp[4]), reverse=True)
    points, descriptors = describe_keypoints(pyramid, oriented)
    xy = np.asarray([(x * 2**o, y * 2**o) for x, y, o, *_ in points],
                    dtype=np.float32).reshape(-1, 2)
    return xy, descriptors, points, pyramid


def sift(gray, threshold=CONTRAST):
    """흑백 배열 → 원본 좌표 (N, 2)와 단위 길이의 기술자 (N, 128)."""
    xy, descriptors, _, _ = extract_features(gray, threshold)
    return xy, descriptors


class FrameFeatures(NamedTuple):
    """points[i], xy[i], descriptors[i]는 같은 특징점을 나타낸다."""
    name: str
    rgb: np.ndarray
    pyramid: list
    points: list
    xy: np.ndarray
    descriptors: np.ndarray


def extract_frame(image_path, threshold=CONTRAST):
    image_path = Path(image_path)
    print(f"[{image_path.name}] SIFT 특징점을 계산합니다.", flush=True)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"이미지를 읽지 못했습니다. {image_path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    xy, descriptors, points, pyramid = extract_features(gray, threshold)
    print(f"두 옥타브의 최종 특징점 {len(points)}개, 기술자 배열 {descriptors.shape}")
    return FrameFeatures(image_path.name, rgb, pyramid, points, xy, descriptors)


def main():
    a = extract_frame(IMAGE_A)
    b = extract_frame(IMAGE_B)
    matches, _, distances = lowe_ratio_test(a.descriptors, b.descriptors, RATIO)
    print(f"Lowe 거리비 < {RATIO} 통과 {len(matches)}쌍 / 후보 {len(a.points)}개")
    visualize_matches(a, b, matches, distances)
    plt.show()


# 7. 두 사진에서 대응하는 특징점만 연결하기 ---------------------------------------

def visualize_matches(a, b, matches, distances, max_lines=MAX_LINES):
    """매칭된 두 점과 연결선을 같은 색으로 그린다. A는 전체, Esc는 처음 화면."""
    # 두 원본을 나란히 놓는다. 오른쪽 좌표에만 왼쪽 사진의 폭과 간격을 더한다.
    h1, w1 = a.rgb.shape[:2]
    h2, w2 = b.rgb.shape[:2]
    offset = w1 + 8
    canvas = np.zeros((max(h1, h2), offset + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = a.rgb
    canvas[:h2, offset:] = b.rgb

    # 거리비가 작은 쌍부터 표시한다. 원래 matches와 두 사진의 좌표는 그대로 둔다.
    d = distances[matches[:, 0]]
    order = np.argsort(d[:, 0] / d[:, 1])
    pairs = matches[order]
    left = a.xy[pairs[:, 0]]
    right = b.xy[pairs[:, 1]] + [offset, 0]

    fig, ax = plt.subplots(figsize=(14, 14 * canvas.shape[0] / canvas.shape[1]))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    def draw(count):
        ax.clear()
        ax.imshow(canvas)
        ax.axis("off")
        colors = plt.get_cmap("turbo")(np.linspace(0.16, 0.86, count))
        segments = np.stack((left[:count], right[:count]), axis=1)
        ax.add_collection(LineCollection(segments, colors=colors, linewidths=1,
                                         alpha=0.45 if count > max_lines else 0.9))
        for points in (left[:count], right[:count]):
            ax.scatter(*points.T, s=18, c=colors, edgecolors="black", linewidths=0.4, zorder=3)
        fig.canvas.manager.set_window_title(f"SIFT   |   {count} / {len(pairs)} matches")
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "a":
            draw(len(pairs))
        elif event.key == "escape":
            draw(min(max_lines, len(pairs)))

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw(min(max_lines, len(pairs)))
    return fig


if __name__ == "__main__":
    main()
