"""5. 모든 사진의 좌표를 기준 사진의 좌표로 통일한다."""

import numpy as np


def chain_homographies(pairwise, reference=1):
    """pairwise[i]는 i → i+1. 반환값 transforms[i]는 i → reference."""
    count = len(pairwise) + 1
    if not 0 <= reference < count:
        raise ValueError("기준 번호가 프레임 범위를 벗어났습니다.")

    transforms = [None] * count
    transforms[reference] = np.eye(3)

    # 예를 들어 기준이 1이면 H(0→1)은 그대로 쓴다.
    for i in range(reference - 1, -1, -1):
        transforms[i] = transforms[i + 1] @ pairwise[i]

    # 기준이 1이면 H(3→1) = H(1→2)^(-1) @ H(2→3)^(-1)
    for i in range(reference + 1, count):
        transforms[i] = transforms[i - 1] @ np.linalg.inv(pairwise[i - 1])
    return transforms


def canvas_geometry(images, transforms, reference, full=False, max_side=4096):
    """기준 좌표 → 출력 좌표. 기본은 네 사진 중심을 포함하는 원본 배율의 실용 영역이다.

    full=True는 투영된 모서리를 모두 포함하고, 긴 변이 max_side를 넘으면
    메모리 절약을 위해 가로와 세로를 같은 비율로 축소한다.
    """
    if len(images) != len(transforms):
        raise ValueError("사진 수와 변환 행렬 수가 다릅니다.")
    corners, centers = [], []
    for image, H in zip(images, transforms):
        h, w = image.shape[:2]
        points = np.array([[0, 0, 1], [w-1, 0, 1], [w-1, h-1, 1],
                           [0, h-1, 1], [(w-1)/2, (h-1)/2, 1]])
        q = points @ H.T
        z = q[:, 2:]
        # 분모의 부호가 바뀌면 이미지 내부가 무한대로 발산한다.
        if not np.isfinite(q).all() or (z.min() <= 1e-10 and z.max() >= -1e-10):
            raise ValueError("투영이 발산합니다. 매칭과 기준 사진을 확인하세요.")
        xy = q[:, :2] / z
        corners.extend(xy[:4])
        centers.append(xy[4])

    if full:
        x0, y0 = np.floor(np.min(corners, axis=0))
        x1, y1 = np.ceil(np.max(corners, axis=0))
    else:
        # 넓은 시야를 평면에 투영할 때 양 끝이 심하게 늘어나는 부분만 잘라낸다.
        h, w = images[reference].shape[:2]
        x0, x1 = np.min(centers, axis=0)[0], np.max(centers, axis=0)[0]
        x0, x1 = np.floor(x0 - (w-1)/2), np.ceil(x1 + (w-1)/2)
        y0, y1 = 0, h - 1

    scale = min(1.0, (max_side - 1) / max(x1 - x0, y1 - y0, 1))
    width = int(np.ceil(scale * (x1 - x0))) + 1
    height = int(np.ceil(scale * (y1 - y0))) + 1
    canvas = np.array([[scale, 0, -scale*x0], [0, scale, -scale*y0], [0, 0, 1]])
    # 왼쪽에서 오른쪽 순서로 합성한다. 오른쪽에서 왼쪽으로 찍은 영상도 처리한다.
    order = np.argsort(np.asarray(centers)[:, 0]).tolist()
    return (height, width), [canvas @ H for H in transforms], order
