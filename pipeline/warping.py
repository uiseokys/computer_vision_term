"""6. 워핑. 모든 H는 원본 프레임에서 출력 캔버스로 가는 행렬이다."""

import numpy as np


def map_pixels(H, x, y):
    """동차 좌표의 마지막 성분으로 나누어 2차원 좌표로 되돌린다."""
    z = H[2, 0]*x + H[2, 1]*y + H[2, 2]
    z = np.where(np.abs(z) > 1e-12, z, np.nan)
    u = (H[0, 0]*x + H[0, 1]*y + H[0, 2]) / z
    v = (H[1, 0]*x + H[1, 1]*y + H[1, 2]) / z
    return u, v


def bilinear(image, x, y):
    """좌우 두 픽셀을 가로 보간한 다음 두 행을 세로 보간한다."""
    h, w = image.shape[:2]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = x - x0, y - y0
    if image.ndim == 3:  # RGB 세 채널에 동일한 가중치
        dx, dy = dx[:, None], dy[:, None]
    top = (1 - dx) * image[y0, x0] + dx * image[y0, x1]
    bottom = (1 - dx) * image[y1, x0] + dx * image[y1, x1]
    return (1 - dy) * top + dy * bottom


def write_samples(tile, valid, samples):
    """유효 위치에만 0~255 범위의 화소를 기록한다. 검산할 때 이 쓰기 경로를 사용한다."""
    tile[valid] = np.rint(samples).astype(np.int16)


def written_pixels(tile):
    """-1은 미기록 값이다. 검은색 0은 정상 화소이며 컬러는 모든 채널이 기록되어야 한다."""
    if tile.ndim == 2:
        return tile != -1
    return np.all(tile != -1, axis=2)


def inverse_warp(image, H, shape):
    """출력 픽셀을 역투영해 보간하고 실제로 기록한 위치를 별도로 반환한다."""
    out_h, out_w = shape
    h, w = image.shape[:2]
    result = np.zeros(shape + image.shape[2:], dtype=np.uint8)
    mask = np.zeros(shape, dtype=bool)
    H_inv = np.linalg.inv(H)
    # 96행씩 처리해 임시 int16 배열의 크기를 제한한다.
    for start in range(0, out_h, 96):
        stop = min(start + 96, out_h)
        rows, cols = np.ogrid[start:stop, :out_w]
        x, y = map_pixels(H_inv, cols, rows)
        valid = (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
        tile = np.full(result[start:stop].shape, -1, dtype=np.int16)
        write_samples(tile, valid, bilinear(image, x[valid], y[valid]))
        written = written_pixels(tile)
        mask[start:stop] = written
        tile[~written] = 0
        result[start:stop] = tile
    return result, mask


def forward_warp(image, H, shape):
    """원본 픽셀을 가장 가까운 출력 칸으로 보낸다. 충돌한 칸은 평균, 빈 칸은 그대로 둔다."""
    out_h, out_w = shape
    h, w = image.shape[:2]
    y, x = np.ogrid[:h, :w]
    u, v = map_pixels(H, x, y)
    u, v = np.rint(u), np.rint(v)
    valid = (u >= 0) & (u < out_w) & (v >= 0) & (v < out_h)
    target = (v[valid].astype(int), u[valid].astype(int))

    total = np.zeros(shape + image.shape[2:], dtype=np.float32)
    count = np.zeros(shape, dtype=np.int32)
    np.add.at(total, target, image[valid])
    np.add.at(count, target, 1)
    mask = count > 0
    divisor = count[mask]
    if image.ndim == 3:
        divisor = divisor[:, None]
    total[mask] /= divisor
    return np.rint(total).astype(np.uint8), mask
