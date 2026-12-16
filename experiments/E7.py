"""E7. 5프레임 간격으로 추출한 실제 영상에서 정확히 5/15/30/60 간격을 뽑는다."""
import hashlib
import os
from pathlib import Path
import numpy as np
import shared as s
from interval_data import prepare, load_features
from chaining import chain_homographies

INTERVALS = (5, 15, 30, 60)
ANCHOR = 360
COMMON_END = 720


def terminal(Hs, ids, target, marks):
    """360번을 기준으로 놓고 마지막 사진의 5점을 기준 좌표로 보내 누적 오차를 잰다."""
    start = np.asarray(marks[str(ANCHOR)], float)
    end = np.asarray(marks[str(target)], float)
    return s.error(Hs[ids.index(target)], end, start)


def run():
    version = hashlib.sha256()
    for name in ("detection.py", "description.py"):
        version.update((s.PIPE/name).read_bytes())
    folder = s.CACHE / ("every5_"+version.hexdigest()[:12])
    info, features = prepare(Path(os.getenv("CV23_INTERVAL_CACHE", folder)), s.DETECTOR)
    checks = s.read_json(s.POINTS / "interval_points.json")
    rows, details, transforms, errors = [], [], {}, []
    for step in INTERVALS:
        ids = list(range(0, info["frames"], step))
        if not {ANCHOR, COMMON_END, ids[-1]} <= set(map(int, checks)):
            raise ValueError("새 영상에서는 interval_points.json의 끝점도 새로 표시해야 합니다.")
        x, a = load_features(features[ids[0]])
        pairwise, counts = [], []
        for i, j in zip(ids, ids[1:]):
            y, b = load_features(features[j])
            pairs = s.select(s.neighbors(a, b))
            src, dst = x[pairs[:, 0]], y[pairs[:, 1]]
            H, mask, err = s.ransac(src, dst, iterations=1000, threshold=3, seed=s.SEED+i)
            pairwise.append(H)
            counts.append(int(mask.sum()))
            details.append(dict(step=step, src=i, dst=j, matches=len(pairs), inliers=counts[-1],
                                mean_inlier_px=err[mask].mean()))
            x, a = y, b
        Hs = chain_homographies(pairwise, ids.index(ANCHOR))
        transforms[step] = dict(ids=ids, pair_H=np.asarray(pairwise).tolist(),
                                to360=np.asarray(Hs).tolist())
        for target in sorted({ids[-1], COMMON_END}):
            for k, distance in enumerate(terminal(Hs, ids, target, checks)):
                errors.append(dict(step=step, end=target, point=k+1, px=distance))
        rows.append(dict(step=step, frames=len(ids), pairs=len(counts), mean_inliers=np.mean(counts),
                         min_inliers=min(counts), reference=ANCHOR, last=ids[-1],
                         last_to_ref_px=terminal(Hs, ids, ids[-1], checks).mean(),
                         common720_to_ref_px=terminal(Hs, ids, COMMON_END, checks).mean()))
        print("E7", rows[-1], flush=True)
    s.table("E7", rows)
    s.table("E7", details, "pairs.csv")
    s.table("E7", errors, "landmark_errors.csv")
    s.save_json(s.folder("E7")/"transforms.json", transforms)
    plt = s.drawing()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for step in INTERVALS:
        r = [v for v in details if v["step"] == step]
        axes[0].plot([v["dst"] for v in r], [v["inliers"] for v in r], label=str(step))
    axes[0].set(xlabel="Destination frame in video", ylabel="Inliers", title="Every adjacent pair")
    axes[0].legend(title="Interval", fontsize=8)
    for i, (key, label) in enumerate([("last_to_ref_px", "Native end"), ("common720_to_ref_px", "Frame 720")]):
        axes[1].bar(np.arange(4)+.36*(i-.5), [r[key] for r in rows], .36, label=label)
    axes[1].set(xticks=range(4), xticklabels=INTERVALS, xlabel="Interval (frames)",
                ylabel="Mean error (px)", title="5 landmarks mapped back to frame 360")
    axes[1].margins(y=.20)
    axes[1].legend(loc="upper center", ncols=2, fontsize=9)
    s.graph("E7", fig)


if __name__ == "__main__":
    run()
