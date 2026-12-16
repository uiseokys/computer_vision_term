"""2. 두 검출기 모두 같은 SIFT 기술자를 사용한다. 강의 6의 86~91쪽."""

import numpy as np

# 주방향 할당과 회전 정렬 (강의 86~88쪽) ------------------------------------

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


# SIFT 기술자 (강의 90~91쪽) ------------------------------------------------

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


def describe(pyramid, keypoints):
    """매칭에 사용할 원본 좌표 (N, 2)와 기술자 (N, 128)의 행을 일치시킨다."""
    oriented = assign_orientation(pyramid, keypoints)
    oriented.sort(key=lambda kp: abs(kp[4]), reverse=True)
    points, descriptors = describe_keypoints(pyramid, oriented)
    # 1번 옥타브의 한 픽셀은 원본의 두 픽셀이다.
    xy = [(x * 2**o, y * 2**o) for x, y, o, *_ in points]
    return np.asarray(xy, dtype=float).reshape(-1, 2), descriptors
