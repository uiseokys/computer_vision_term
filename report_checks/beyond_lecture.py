"""강의 5~7에 없는 세 요소를 뺐을 때 결과가 어떻게 달라지는지 잰다. 보고서 5절의 수치.

python report_checks/beyond_lecture.py
1. SIFT 대비 임계값(|DoG|/255 > 0.01)을 끈 0-1 쌍의 특징점, 매칭, 인라이어
2. RANSAC 동점 처리(인라이어 수가 같으면 오차 중앙값이 작은 모델)를 끈 세 쌍
3. 퇴화 표본 검사(DLT가 거부하는 4점 표본)의 횟수와, 검사 없이 계산했을 때의 최대 합의 수
"""
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DETECTOR = "harris" if "--harris" in sys.argv[1:] else "sift"
OUT = HERE / "harris" if DETECTOR == "harris" else HERE
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "experiments"))
import shared as s  # noqa: E402
import homography as hg  # noqa: E402


def features(i, threshold):
    gray = s.gray(s.image(i)).astype(np.float32)
    pyramid, keypoints = s.det.detect_sift(gray, threshold=threshold)
    return s.desc.describe(pyramid, keypoints)


def contrast_rows():
    rows = {}
    for label, threshold in (("with", s.det.CONTRAST), ("without", 0.0)):
        (x, a), (y, b) = features(0, threshold), features(1, threshold)
        pairs = s.select(s.neighbors(a, b))
        _, mask, _ = s.ransac(x[pairs[:, 0]], y[pairs[:, 1]], iterations=1000, threshold=3, seed=s.SEED)
        rows[label] = dict(keypoints_frame0=len(x), keypoints_frame1=len(y), matches=len(pairs),
                           inliers=int(mask.sum()), inlier_ratio=round(float(mask.mean()), 4))
    return [dict(item="contrast_threshold", pair="0-1", with_value=rows["with"][k],
                 without_value=rows["without"][k], note=k) for k in rows["with"]]


def dlt_without_check(src, dst):
    """homography.dlt에서 특이값과 랭크 검사만 뺀 것."""
    p, T1 = hg.normalize_points(src)
    q, T2 = hg.normalize_points(dst)
    x, y = p.T
    u, v = q.T
    one, zero = np.ones(len(p)), np.zeros(len(p))
    A = np.empty((2 * len(p), 9))
    A[0::2] = np.column_stack((-x, -y, -one, zero, zero, zero, u*x, u*y, u))
    A[1::2] = np.column_stack((zero, zero, zero, -x, -y, -one, v*x, v*y, v))
    _, _, Vt = np.linalg.svd(A, full_matrices=(len(p) == 4))
    H = np.linalg.inv(T2) @ Vt[-1].reshape(3, 3) @ T1
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else np.linalg.norm(H))


def consensus(x, y, seed, tie_break=True, check=True):
    """2.2의 RANSAC과 같은 난수열. (최대 합의 수, 재추정 후 인라이어 수, 거부된 표본 수, 거부 표본의 최대 합의 수)."""
    rng = np.random.default_rng(seed)
    best_mask, best_score, rejected, rejected_best = None, (3, -np.inf), 0, 0
    for _ in range(1000):
        ids = rng.choice(len(x), 4, replace=False)
        degenerate = False
        try:
            H = hg.dlt(x[ids], y[ids])
        except (ValueError, np.linalg.LinAlgError):
            degenerate = True
            rejected += 1
            if check:
                continue
            with np.errstate(all="ignore"):
                H = dlt_without_check(x[ids], y[ids])
        with np.errstate(all="ignore"):
            error = hg.reprojection_errors(H, x, y)
        mask = error < 3
        count = int(mask.sum())
        if degenerate:
            rejected_best = max(rejected_best, count)
        if count < 4:
            continue
        score = (count, -np.median(error[mask]) if tie_break else 0.0)
        if score > best_score:
            best_mask, best_score = mask, score
    mask = best_mask
    for _ in range(8):
        H = hg.dlt(x[mask], y[mask])
        updated = hg.reprojection_errors(H, x, y) < 3
        if np.array_equal(mask, updated):
            break
        mask = updated
    return int(best_mask.sum()), int(mask.sum()), rejected, rejected_best


def ransac_rows():
    rows = []
    for i, pair in enumerate(s.PAIRS):
        x, y = s.matched(i, DETECTOR)
        base = consensus(x, y, s.SEED + i)
        no_tie = consensus(x, y, s.SEED + i, tie_break=False)
        no_check = consensus(x, y, s.SEED + i, check=False)
        rows.append(dict(item="tie_break", pair=pair, with_value=base[1], without_value=no_tie[1],
                         note="inliers_after_refit"))
        rows.append(dict(item="degenerate_check", pair=pair, with_value=base[0], without_value=no_check[0],
                         note="best_consensus"))
        rows.append(dict(item="degenerate_check", pair=pair, with_value=base[2], without_value=no_check[3],
                         note="rejected_samples_per_1000 / their_best_consensus"))
    return rows


def main():
    rows = ([] if DETECTOR == "harris" else contrast_rows()) + ransac_rows()
    with (OUT / "beyond_lecture.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
