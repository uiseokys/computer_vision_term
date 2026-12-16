"""E8. 캔버스 축소나 잘라내기 전의 면적을 계산한다. 무한대 투영은 따로 표시한다."""
import numpy as np
import shared as s
from chaining import chain_homographies


def footprint(H, h, w):
    p = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=float)
    z = p @ H[2, :2]+H[2, 2]
    if z.min() <= 0 <= z.max():
        # 분모가 내부에서 0이면 모서리만 잇는 다각형으로 면적을 계산할 수 없다.
        return None, float("inf")
    xy = s.project(H, p)
    x, y = xy.T
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))/2
    return xy, area/((w-1)*(h-1))


def run():
    pairwise = [s.model(i, s.DETECTOR)[0] for i in range(3)]
    plt = s.drawing()
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    rows, details, comparison = [], [], []
    for reference, ax in enumerate(axes.flat):
        maps = chain_homographies(pairwise, reference)
        valid, areas, failed = [], [], []
        for i, H in enumerate(maps):
            xy, area = footprint(H, *s.image(i).shape[:2])
            areas.append(area)
            details.append(dict(reference=reference, frame=i, area_ratio=area))
            if xy is None:
                failed.append(i)
                continue
            valid.append(xy)
            ax.fill(xy[:, 0], xy[:, 1], alpha=.4, label=f"Frame {i}  ({area:.2f}x)")
        if not failed:
            pts = np.vstack(valid)
            w, h = (np.ceil(pts.max(0))-np.floor(pts.min(0))+1).astype(int)
            label = f"Raw canvas {w:,} x {h:,} px"
        else:
            w = h = float("inf")
            label = f"Unbounded projection for frame {failed} / finite footprints only"
        rows.append(dict(reference=reference, first_area_ratio=areas[0], last_area_ratio=areas[-1],
                         raw_width=w, raw_height=h, canvas_pixels=w*h, unbounded_frames=str(failed)))
        comparison.append(dict(reference=reference, **{f"area_{i}": a for i, a in enumerate(areas)},
                               raw_width=w, raw_height=h, unbounded_frames=str(failed)))
        ax.set_title(f"Reference {reference}   /   {label}", fontsize=10)
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_ylabel("y (px)")
        ax.set_xlabel("x (px)")
    # 기존 첫 장·가운데 한 장 통계는 유지하고 같은 모델로 네 기준을 추가 비교한다.
    s.table("E8", rows[:2])
    s.table("E8", [r for r in details if r["reference"] in (0, 1)], "areas.csv")
    s.table("E8", comparison, "all_references.csv")
    s.graph("E8", fig)


if __name__ == "__main__":
    run()
