"""4. 대응점으로 H 추정. 방향은 항상 앞 사진 (x, y) → 뒤 사진 (u, v)."""

import numpy as np


def project(H, xy):
    """열벡터 식 p' ~ H p를 N개 좌표에 적용한다. 무한원점은 유효하지 않다."""
    xy = np.asarray(xy, dtype=float)
    points = np.column_stack((xy, np.ones(len(xy))))
    q = points @ H.T
    z = q[:, 2:3]
    return np.divide(q[:, :2], z, out=np.full_like(q[:, :2], np.inf),
                     where=np.abs(z) > 1e-12)


def normalize_points(xy):
    """평균 위치를 원점으로 옮기고 원점까지의 평균 거리를 √2로 맞춘다."""
    center = xy.mean(axis=0)
    distance = np.linalg.norm(xy - center, axis=1).mean()
    if distance < 1e-10:
        raise ValueError("서로 다른 점이 필요합니다.")
    s = np.sqrt(2.0) / distance
    T = np.array([[s, 0, -s * center[0]], [0, s, -s * center[1]], [0, 0, 1]])
    return (xy - center) * s, T


def dlt(src, dst):
    """정규화 DLT. 한 대응점당 두 식을 만들고 Ah = 0의 해를 SVD로 구한다."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 4 or src.shape != dst.shape or src.shape != (len(src), 2):
        raise ValueError("DLT에는 같은 크기의 (N, 2) 좌표가 각각 4개 이상 필요합니다.")

    p, T1 = normalize_points(src)
    q, T2 = normalize_points(dst)
    x, y = p.T
    u, v = q.T
    one = np.ones(len(p))
    zero = np.zeros(len(p))
    A = np.empty((2 * len(p), 9))
    A[0::2] = np.column_stack((-x, -y, -one, zero, zero, zero, u*x, u*y, u))
    A[1::2] = np.column_stack((zero, zero, zero, -x, -y, -one, v*x, v*y, v))

    # 4쌍이면 A가 8×9이므로 Vt의 아홉 번째 행까지 구해야 한다.
    _, singular, Vt = np.linalg.svd(A, full_matrices=(len(p) == 4))
    if singular[7] < 1e-10 * singular[0]:
        raise ValueError("중복 또는 일직선에 놓인 점으로는 H를 결정할 수 없습니다.")
    H_normalized = Vt[-1].reshape(3, 3)
    if np.linalg.matrix_rank(H_normalized) < 3:
        raise ValueError("역행렬을 구할 수 없는 변환입니다.")
    H = np.linalg.inv(T2) @ H_normalized @ T1
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else np.linalg.norm(H))


def reprojection_errors(H, src, dst):
    """뒤 사진의 픽셀 단위로 두 위치 사이의 거리를 계산한다."""
    return np.linalg.norm(project(H, src) - dst, axis=1)


def ransac(src, dst, iterations=1000, threshold=3.0, seed=42):
    """4쌍씩 뽑아 최대 합의 집합을 찾고, 그 집합 전체로 H를 다시 맞춘다."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or len(src) < 4:
        raise ValueError("RANSAC에 필요한 매칭이 4쌍 미만이거나 좌표 개수가 다릅니다.")
    rng = np.random.default_rng(seed)
    best_mask = None
    best_score = (3, -np.inf)

    for _ in range(iterations):
        ids = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt(src[ids], dst[ids])
        except (ValueError, np.linalg.LinAlgError):
            continue
        error = reprojection_errors(H, src, dst)
        mask = error < threshold
        count = int(mask.sum())
        if count < 4:
            continue
        score = (count, -np.median(error[mask]))
        if score > best_score:
            best_mask, best_score = mask, score

    if best_mask is None:
        raise ValueError("유효한 4점 변환을 찾지 못했습니다. 두 사진의 겹침을 확인하세요.")

    # 샘플 4개로 얻은 H를 그대로 쓰지 않는다. 인라이어를 갱신하며 재추정한다.
    mask = best_mask
    for _ in range(8):
        H = dlt(src[mask], dst[mask])
        error = reprojection_errors(H, src, dst)
        updated = error < threshold
        if updated.sum() < 4:
            raise ValueError("재추정 후 인라이어가 4쌍 미만입니다.")
        if np.array_equal(mask, updated):
            break
        mask = updated
    return H, mask, error
