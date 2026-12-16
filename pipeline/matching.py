"""3. 인접한 두 사진의 기술자를 비교한다. 강의 6의 95쪽."""

import cv2
import numpy as np


def lowe_ratio_test(descriptors_a, descriptors_b, ratio=0.75):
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


def draw_matches(image_a, image_b, src, dst, ratios, limit=40):
    """한 쌍의 매칭 그림. 거리비가 작은 순서로 그린다. limit=0은 전체 표시."""
    h1, w1 = image_a.shape[:2]
    h2, w2 = image_b.shape[:2]
    offset = w1 + 8
    canvas = np.zeros((max(h1, h2), offset + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = image_a
    canvas[:h2, offset:] = image_b

    order = np.argsort(ratios)
    if limit > 0:
        order = order[:limit]
    # BGR 순서. OpenCV는 선과 점을 그릴 때만 사용한다.
    palette = [(80, 235, 255), (255, 192, 0), (140, 255, 50), (255, 80, 220),
               (32, 126, 255), (235, 255, 90), (176, 115, 255), (100, 220, 160)]
    for k, i in enumerate(order):
        a = tuple(np.rint(src[i]).astype(int))
        b = tuple(np.rint(dst[i] + [offset, 0]).astype(int))
        color = palette[k % len(palette)]
        cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)
        for p in (a, b):
            cv2.circle(canvas, p, 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, p, 4, color, -1, cv2.LINE_AA)
    return canvas
