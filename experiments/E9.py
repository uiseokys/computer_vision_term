"""E9. 같은 검출·매칭·RANSAC·워핑·블렌딩을 옆으로 걸은 Set2 두 장에 적용한다.

Set2_frames는 python provided/extract_frames.py data/Set2.MOV --set 2 --every 150 -o data/Set2_frames 으로 추출한다.
"""
import numpy as np
import shared as s
from chaining import chain_homographies, canvas_geometry
from warping import inverse_warp
from blending import blend
from matching import draw_matches


# Set2_frames의 번호. 원본 300번과 450번으로, 1 m 안의 인형이 두 장 모두에 보인다.
LEFT, RIGHT = 2, 3
# 먼 아파트, 중간 거리의 지붕, 1 m 안의 인형
GROUPS = (("background", "#2ff7c2"), ("roof", "#ff944d"), ("object", "#ff5c8a"))


def load_points():
    """직접 지정한 비교점. 다른 프레임 쌍에서 찍은 좌표는 쓰지 않는다."""
    path = s.POINTS/"parallax_points.json"
    hint = "python experiments/mark_points.py --target E9 로 지정하세요."
    if not path.exists():
        raise SystemExit("E9 비교점 파일이 없습니다. " + hint)
    points = s.read_json(path)
    if points.get("frames") != [LEFT, RIGHT]:
        raise SystemExit(f"E9 비교점이 frame_{LEFT:03d}, frame_{RIGHT:03d}에서 찍은 것이 아닙니다. " + hint)
    for group, _ in GROUPS:
        if np.asarray(points.get(group, []), float).shape != (5, 4):
            raise SystemExit(f"E9 비교점의 {group} 그룹에 5쌍이 필요합니다. " + hint)
    return points


def run():
    points = load_points()
    out = s.folder("E9")
    frames = [s.image(i, 2) for i in (LEFT, RIGHT)]
    x, y, nn = s.adjacent(LEFT, s.DETECTOR, dataset=2)
    a, b = s.select(nn).T
    H, mask, err = s.model(LEFT, s.DETECTOR, dataset=2)
    n = nn[1][a]
    ratio = n[:, 0]/n[:, 1]
    view = draw_matches(*frames, x[a][mask], y[b][mask], ratio[mask])
    s.save_image(out/"matches.jpg", view)
    transforms = chain_homographies([H], reference=1)
    shape, matrices, order = canvas_geometry(frames, transforms, 1, full=True)
    i, j = order
    left, ml = inverse_warp(frames[i], matrices[i], shape)
    right, mr = inverse_warp(frames[j], matrices[j], shape)
    pano, coverage = blend(left.astype(float), ml, right, mr)
    s.save_image(out/"panorama.png", np.rint(pano).astype(np.uint8))
    source = s.read_json(s.DATA/"Set2_frames"/"summary.json")["selection"]["chosen_src_frames"]
    s.save_json(out/"model.json", dict(frames=[LEFT, RIGHT], source_frames=[source[LEFT], source[RIGHT]],
                                      H=H.tolist(), matches=len(a), inliers=int(mask.sum()),
                                      mean_inlier_px=float(err[mask].mean())))
    plt = s.drawing()
    fig, axes = plt.subplots(2, 1, figsize=(11, 10), layout="constrained")
    axes[0].imshow(frames[1][..., ::-1])
    rows, landmarks = [], []
    for group, color in GROUPS:
        pts = np.asarray(points[group], float)
        actual = pts[:, 2:]
        pred = s.project(H, pts[:, :2])
        distances = np.linalg.norm(pred-actual, axis=1)
        rows.append(dict(group=group, points=len(pts), mean_px=distances.mean(),
                         median_px=np.median(distances), max_px=distances.max(),
                         matches=len(a), inliers=int(mask.sum())))
        for p, q, d in zip(actual, pred, distances):
            landmarks.append(dict(group=group, x=p[0], y=p[1], predicted_x=q[0],
                                  predicted_y=q[1], error_px=d))
            axes[0].annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="->", color=color, lw=2))
        axes[0].scatter(*actual.T, edgecolors=color, facecolors="none", s=68,
                        label=f"{group}  {distances.mean():.1f} px")
    s.table("E9", rows)
    s.table("E9", landmarks, "landmarks.csv")
    axes[0].legend(loc="lower left")
    axes[0].set_title("Observed position (circle) to prediction (arrow) / Set 2")
    axes[1].imshow(pano.astype(np.uint8)[:, :, ::-1])
    axes[1].set_title(f"One homography / {int(mask.sum())} inliers of {len(a)} matches")
    for ax in axes:
        ax.axis("off")
    s.graph("E9", fig)


if __name__ == "__main__":
    run()
