"""7. 유효한 픽셀 마스크와 선형 α 가중치로 겹치는 영역을 합성한다."""

import numpy as np


def alpha_map(left_mask, right_mask):
    """기존 사진의 가중치 α. 겹치는 구간을 행별로 찾고 왼쪽 1 → 오른쪽 0으로 줄인다."""
    overlap = left_mask & right_mask
    alpha = left_mask.astype(np.float32)
    rows = np.flatnonzero(overlap.any(axis=1))
    for y in rows:
        xs = np.flatnonzero(overlap[y])
        if len(xs) == 1:
            alpha[y, xs] = 0.5
        else:
            alpha[y, xs] = (xs[-1] - xs) / (xs[-1] - xs[0])
    return alpha


def blend(left, left_mask, right, right_mask):
    """α·left + (1−α)·right. 검은 물체도 유효한 픽셀일 수 있으므로 색으로 판별하지 않는다."""
    alpha = alpha_map(left_mask, right_mask)
    result = left.copy()
    only_right = right_mask & ~left_mask
    result[only_right] = right[only_right]

    overlap = left_mask & right_mask
    weight = alpha[overlap]
    if left.ndim == 3:
        weight = weight[:, None]
    result[overlap] = weight * left[overlap] + (1 - weight) * right[overlap]
    return result, left_mask | right_mask


def crop_valid_rows(image, mask):
    """가로 전체가 유효한 행 중 가장 길게 이어지는 구간을 선택한다."""
    valid = mask.all(axis=1)
    changes = np.diff(np.r_[0, valid.astype(int), 0])
    starts, ends = np.where(changes == 1)[0], np.where(changes == -1)[0]
    if not len(starts):
        return image, (0, len(image))
    i = np.argmax(ends - starts)
    top, bottom = int(starts[i]), int(ends[i])
    return image[top:bottom], (top, bottom)
