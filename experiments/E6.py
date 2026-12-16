"""E6. 각 행의 실제 겹침 중심에서 폭만 바꿔 블렌딩한다."""
import numpy as np
import shared as s
from warping import inverse_warp
from blending import alpha_map

WIDTHS = (0, 10, 50, 200, "full")


def band(left, right, width):
    if width == "full":
        return alpha_map(left, right)
    a = left.astype(np.float32)
    overlap = left & right
    for y in np.flatnonzero(overlap.any(axis=1)):
        xs = np.flatnonzero(overlap[y])
        mid = (xs[0]+xs[-1])/2
        if width == 0:
            a[y, xs] = xs <= mid
        else:
            span = min(width, max(1, xs[-1]-xs[0]))
            a[y, xs] = np.clip(.5+(mid-xs)/span, 0, 1)
    return a


def blend_pair(a, left, right):
    return np.rint(a[..., None]*left + (1-a[..., None])*right).astype(np.uint8)


def metrics(left, right, overlap, a):
    # 밝기 차이 중 가중치의 변화가 유발한 경계 성분만 분리한다.
    residual = np.abs(s.gray(left).astype(float)-s.gray(right))
    adjacent = overlap[:, 1:] & overlap[:, :-1]
    jump = np.abs(np.diff(a, axis=1))*(residual[:, 1:]+residual[:, :-1])/2
    rows = adjacent.any(axis=1)
    seam = np.max(jump*adjacent, axis=1)[rows].mean()
    # 영상 차이가 크고 서로 비슷한 비율로 섞일 때 커지는 위험 지표. 지각 실험은 아니다.
    ghost = (4*a*(1-a)*residual)[overlap].mean()
    return seam, ghost


def run():
    plt = s.drawing()
    fig, axes = plt.subplots(3, 5, figsize=(14, 8), layout="constrained")
    rows = []
    for i, pair in enumerate(s.PAIRS):
        first, second = s.image(i), s.image(i+1)
        H = s.model(i, s.DETECTOR)[0]
        left, m1 = inverse_warp(first, H, second.shape[:2])
        right = second
        m2 = np.ones_like(m1)
        # Set1은 왼쪽에서 오른쪽으로 촬영했다. 출력은 두 번째 사진의 좌표계다.
        overlap = m1 & m2
        xs = np.flatnonzero(overlap[300])
        center = int((xs[0]+xs[-1])/2)
        for ax, width in zip(axes[i], WIDTHS):
            a = band(m1, m2, width)
            blended = blend_pair(a, left, right)
            seam, ghost = metrics(left, right, overlap, a)
            rows.append(dict(pair=pair, width=width, seam_proxy=seam, ghost_proxy=ghost,
                             mixed_pixels=int(((a > 0) & (a < 1) & overlap).sum())))
            # 같은 좌표의 확대 영역을 나란히 배치한다. 원본 비교용 무손실 결과도 보존한다.
            crop = blended[150:460, center-155:center+155, ::-1]
            ax.imshow(crop)
            ax.set_title(f"{pair}  /  {width}", fontsize=10)
            ax.axis("off")
            s.save_image(s.folder("E6")/f"{pair}_{width}.png", blended)
    s.table("E6", rows)
    fig.suptitle("Same seam location, varying blend width (px)")
    s.graph("E6", fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, field, title in zip(axes, ("seam_proxy", "ghost_proxy"),
                                 ("Change caused by alpha", "Double-exposure risk")):
        for name in s.PAIRS:
            ax.plot([str(w) for w in WIDTHS], [r[field] for r in rows if r["pair"] == name],
                    "o-", label=name)
        ax.set(title=title, xlabel="Width (px)", ylabel="Gray-level proxy")
    axes[1].legend()
    s.graph("E6", fig, "tradeoff.png")


if __name__ == "__main__":
    run()
