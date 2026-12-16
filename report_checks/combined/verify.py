"""Harris는 BC, SIFT는 ABC를 사용한다. 기본 합성본을 보존하고 500회·3 px·재추정 1회·50 px 조합을 별도로 확인한다.
Set 1 기본 네 장과 30프레임 간격 26장의 평가점이 다르므로 두 행의 오차를 직접 비교하지 않는다.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
sys.path.insert(0, str(EXP))
import shared as s
from E1b import modified_descriptor
from E6 import band
from chaining import chain_homographies, canvas_geometry
from warping import inverse_warp
from blending import crop_valid_rows
from trials import models


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def features(image, detector="sift", flags="ABC"):
    """강의식은 원래 함수를, B+C와 A+B+C는 E1b의 함수를 쓴다."""
    if flags not in ("lecture", "BC", "ABC"):
        raise ValueError("기술자는 lecture, BC, ABC 중에서 고르세요.")
    if detector == "harris" and flags == "ABC":
        # Harris의 level=0은 단일 층 표시다. K**(-1)은 검출 스케일이 아니다.
        raise ValueError("고정 스케일 Harris에는 표본 간격 1인 BC를 사용하세요.")
    pyramid, keypoints = s.det.detect(s.gray(image).astype(np.float32), detector)
    if flags == "lecture":
        return s.desc.describe(pyramid, keypoints)
    oriented = s.desc.assign_orientation(pyramid, keypoints)
    oriented.sort(key=lambda p: abs(p[4]), reverse=True)
    xy, desc = [], []
    for p in oriented:
        x, y, o, level = p[:4]
        v = modified_descriptor(pyramid[o][level], p, flags)
        if v is not None:
            xy.append((x*2**o, y*2**o))
            desc.append(v)
    return np.asarray(xy, float).reshape(-1, 2), np.asarray(desc, np.float32).reshape(-1, 128)


def correspondences(previous, current):
    a, b = s.select(s.neighbors(previous[1], current[1])).T
    return previous[0][a], current[0][b]


def align(images, seeds, detector, flags):
    previous = features(images[0], detector, flags)
    maps, stats = [], []
    for j, image in enumerate(images[1:]):
        current = features(image, detector, flags)
        x, y = correspondences(previous, current)
        _, _, _, mask, _ = next(models(x, y, seeds[j], (500,), (3,)))
        H = s.dlt(x[mask], y[mask])
        maps.append(H)
        stats.append(dict(pair=j, seed=seeds[j], matches=len(x), sample_inliers=int(mask.sum()),
                          refit_inliers=int((s.error(H, x, y) < 3).sum())))
        previous = current
        print("정렬", j+1, "/", len(images)-1, flush=True)
    return maps, stats


def render(images, transforms, ref, width=50):
    shape, matrices, order = canvas_geometry(images, transforms, ref)
    pano = np.zeros((*shape, 3), np.float32)
    coverage = np.zeros(shape, bool)
    for i in order:
        warped, valid = inverse_warp(images[i], matrices[i], shape)
        alpha = band(coverage, valid, width)[..., None]
        pano = alpha*pano + (1-alpha)*warped
        coverage |= valid
    cropped, _ = crop_valid_rows(pano, coverage)
    return np.rint(cropped).astype(np.uint8)


def run(detector="harris"):
    flags = "BC" if detector == "harris" else "ABC"
    dest = HERE / detector
    dest.mkdir(exist_ok=True)
    summary = []
    for label in ("four", "step30"):
        if label == "four":
            images = [s.image(i) for i in range(4)]
            ids = s.read_json(ROOT/"data/Set1_frames/summary.json")["selection"]["chosen_src_frames"]
            seeds = [s.SEED+i for i in range(3)]
            ref = 1
        else:
            from interval_data import frame_data
            frames, metadata = frame_data()
            ids5 = metadata["selection"]["chosen_src_frames"]
            ids = [k for k in ids5 if k % 30 == 0]
            images = [cv2.imread(str(frames/f"frame_{ids5.index(k):03d}.jpg")) for k in ids]
            if any(img is None for img in images):
                raise FileNotFoundError("E7 추출본 확인 필요")
            seeds = [s.SEED+i for i in ids[:-1]]
            ref = ids.index(360)
        pairwise, stats = align(images, seeds, detector, flags)
        transforms = chain_homographies(pairwise, ref)
        if label == "four":
            points, _ = s.marks()
            errors = []
            for H, pair in zip(pairwise, s.PAIRS):
                m = np.asarray(points[pair])
                errors.extend(s.error(H, m[:, :2], m[:, 2:]))
            evaluation = "E3: 15 adjacent points"
        else:
            m = s.read_json(ROOT/"data/points/interval_points.json")
            errors = s.error(transforms[ids.index(720)], np.asarray(m["720"]), np.asarray(m["360"]))
            evaluation = "E7: 5 points, 720 to 360"
        pano = render(images, transforms, ref)
        s.save_image(dest/(label+".png"), pano)
        save_rows(dest/(label+"_pairs.csv"), stats)
        s.save_json(dest/(label+".json"), dict(ids=ids, reference=ids[ref], detector=detector,
                    descriptor=flags, ratio=.75, iterations=500, threshold=3, refit=1, band=50,
                    pair_H=[h.tolist() for h in pairwise], errors_px=list(map(float, errors))))
        summary.append(dict(inputs=label, frames=len(ids), reference=ids[ref], evaluation=evaluation,
                            mean_px=np.mean(errors), median_px=np.median(errors),
                            matches=sum(p["matches"] for p in stats),
                            inliers=sum(p["refit_inliers"] for p in stats),
                            width=pano.shape[1], height=pano.shape[0]))
        print(summary[-1], flush=True)
    save_rows(dest/"comparison.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=("harris", "sift"), default="harris")
    run(parser.parse_args().detector)
