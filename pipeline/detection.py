"""1. 일반 흑백 영상(0~255)에서 SIFT 또는 Harris로 특징점을 찾는다.

반환값은 (가우시안 영상 목록, 특징점 목록)이다.
각 점은 (x, y, 옥타브, 가우시안 층, 응답) 순서이고 좌표는 해당 옥타브 기준이다.
"""

import numpy as np

CONTRAST = 0.01    # SIFT의 |DoG| / 255 임계값
ALPHA = 0.04       # Harris 응답식
THRESHOLD = 0.01   # 최대 Harris 응답의 1%
NMS_RADIUS = 2     # 5×5 이웃에서 최댓값 검사


# 공통 가우시안 필터 ------------------------------------------------------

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


# SIFT 특징점 검출 (강의 76~78쪽) --------------------------------------------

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


# Harris 코너 검출 (강의 52~58쪽) ------------------------------------------

def sobel_gradients(gray):
    """3×3 Sobel 필터. 오른쪽과 아래쪽으로 밝아질수록 양수다."""
    a = gray.astype(np.float32)
    ix = np.zeros_like(a)
    iy = np.zeros_like(a)

    # x 방향은 좌우 차이에 세로 가중치 [1, 2, 1]을 적용한다.
    dx = a[:, 2:] - a[:, :-2]
    ix[1:-1, 1:-1] = (dx[:-2] + 2 * dx[1:-1] + dx[2:]) / 8

    # y 방향은 상하 차이에 가로 가중치 [1, 2, 1]을 적용한다.
    dy = a[2:, :] - a[:-2, :]
    iy[1:-1, 1:-1] = (dy[:, :-2] + 2 * dy[:, 1:-1] + dy[:, 2:]) / 8
    return ix, iy


def structure_tensor(ix, iy):
    """주변의 기울기 곱에 가우시안 가중치를 적용한다. M = [[a, b], [b, c]]."""
    a = gaussian_filter(ix * ix, 11, 1.5)
    b = gaussian_filter(ix * iy, 11, 1.5)
    c = gaussian_filter(iy * iy, 11, 1.5)
    return a, b, c


def harris_response(a, b, c, alpha=ALPHA):
    # 평탄한 곳은 0 근처, 직선 경계는 음수, 코너는 큰 양수가 된다.
    det = a * c - b**2
    trace = a + c
    return det - alpha * trace**2


def threshold_response(response, threshold=THRESHOLD):
    cutoff = threshold * max(0.0, float(response.max()))
    return response > cutoff


def non_maximum_suppression(response, candidates, radius=NMS_RADIUS):
    """주변보다 엄격히 큰 점만 남겨 한 코너의 중복 검출을 줄인다."""
    h, w = response.shape
    result = np.zeros_like(candidates, dtype=bool)
    if radius < 1:
        raise ValueError("반경은 1 이상이어야 합니다.")
    if min(h, w) <= 2 * radius:
        return result

    r = radius
    center = response[r:-r, r:-r]
    keep = candidates[r:-r, r:-r].copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            neighbor = response[r + dy:h - r + dy, r + dx:w - r + dx]
            keep &= center > neighbor
    result[r:-r, r:-r] = keep
    return result


def detect_harris(gray, threshold=THRESHOLD):
    """같은 크기의 창을 모든 위치에 적용한다. 반환된 (x, y)는 원본 좌표다."""
    ix, iy = sobel_gradients(gray)
    a, b, c = structure_tensor(ix, iy)
    response = harris_response(a, b, c)
    candidates = threshold_response(response, threshold)
    maxima = non_maximum_suppression(response, candidates)

    ys, xs = np.nonzero(maxima)
    corners = [(int(x), int(y), 0, 0, float(response[y, x])) for y, x in zip(ys, xs)]
    # Harris는 고정 스케일 한 층만 사용한다. SIFT 기술자를 계산할 사진을 함께 반환한다.
    fixed = gaussian_filter(gray, 11, 1.6)
    return [[fixed]], corners


def detect(gray, detector="sift"):
    if detector == "sift":
        return detect_sift(gray)
    if detector == "harris":
        return detect_harris(gray)
    raise ValueError("검출기는 sift 또는 harris 중에서 선택하세요.")
