"""E5. 원본 한 장의 투영 내부에서만 빈 픽셀을 센다. 다른 사진이 메우기 전이다."""
import numpy as np
import shared as s
import warping
from warping import forward_warp, inverse_warp, map_pixels


def forward_linear(image, H, shape):
    """정방향 bilinear splatting. 네 이웃에 가중 분배하고 누적 가중치로 나눈다."""
    y, x = np.ogrid[:image.shape[0], :image.shape[1]]
    u, v = map_pixels(H, x, y)
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u-x0, v-y0
    color = np.zeros(shape, float)
    weight = np.zeros(shape, float)
    for xx, wx in [(x0, 1-a), (x0+1, a)]:
        for yy, wy in [(y0, 1-b), (y0+1, b)]:
            valid = (xx >= 0) & (xx < shape[1]) & (yy >= 0) & (yy < shape[0])
            target = yy[valid], xx[valid]
            w = (wx*wy)[valid]
            np.add.at(weight, target, w)
            np.add.at(color, target, image[valid]*w)
    return np.divide(color, weight, out=color, where=weight > 0), weight > 0


def geometry(image, H):
    h, w = image.shape
    quad = s.project(H, [[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    left, top = np.floor(quad.min(0)).astype(int)
    right, bottom = np.ceil(quad.max(0)).astype(int)
    shape = (bottom-top+1, right-left+1)
    shift = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]])
    T = shift @ H
    y, x = np.ogrid[:shape[0], :shape[1]]
    u, v = map_pixels(np.linalg.inv(T), x, y)
    inside = (u >= 0) & (u <= w-1) & (v >= 0) & (v <= h-1)
    return T, shape, u, v, inside


def inverse_nearest(image, u, v, inside):
    nearest = np.full(inside.shape, -1, dtype=np.int16)
    samples = image[np.rint(v[inside]).astype(int), np.rint(u[inside]).astype(int)]
    warping.write_samples(nearest, inside, samples)
    written = warping.written_pixels(nearest)
    nearest[~written] = 0
    return nearest.astype(np.uint8), written


def compare(image, H, *, inverse_only=False):
    T, shape, u, v, inside = geometry(image, H)
    methods = [("F-nearest", forward_warp), ("F-bilinear", forward_linear),
               ("I-nearest", None), ("I-bilinear", inverse_warp)]
    for label, method in (methods[2:] if inverse_only else methods):
        if method is None:
            result, valid = inverse_nearest(image, u, v, inside)
        else:
            result, valid = method(image, T, shape)
        holes = inside & ~valid
        yield label, result, inside, holes


def run():
    rows = []
    plt = s.drawing()
    fig, axes = plt.subplots(3, 4, figsize=(13, 7), layout="constrained")
    for i, name in enumerate(s.PAIRS):
        H = s.model(i, s.DETECTOR)[0]
        for ax, (label, result, inside, holes) in zip(axes[i], compare(s.gray(s.image(i)), H)):
            count = int(holes.sum())
            rows.append(dict(pair=name, warp=label, inside=int(inside.sum()), holes=count,
                             fraction=count/inside.sum()))
            # 네 조건은 동일한 투영 영역을 사용한다. 빨강은 실제 빈칸이다.
            preview = np.repeat(np.rint(result).astype(np.uint8)[:, :, None], 3, axis=2)
            preview[~inside] = [225, 230, 235]
            preview[holes] = [255, 65, 45]
            ax.imshow(preview)
            ax.axis("off")
            ax.set_title(f"{name}   {label}   {count:,}", fontsize=10)
    fig.suptitle("Forward vs inverse mapping  /  red = holes, gray = outside")
    s.table("E5", rows)
    s.graph("E5", fig)


if __name__ == "__main__":
    run()
