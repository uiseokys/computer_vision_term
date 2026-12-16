"""5절 재추정 비교. python3 report_checks/refit_comparison.py

각 쌍에서 E3가 저장한 4점으로 시작한다. 자동 매칭은 모델 추정과
인라이어 판정에 쓰고, 수동 검증점 15쌍은 오차 계산에만 쓴다.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
HARRIS = "--harris" in sys.argv[1:]
PIPELINE = ROOT / "results/panorama" / ("harris" if HARRIS else "sift")
EXP = ROOT / "experiments"
sys.path.insert(0, str(ROOT / "pipeline"))
from homography import dlt, reprojection_errors  # noqa: E402


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(x, y, sample, threshold):
    H = dlt(x[sample], y[sample])
    mask = reprojection_errors(H, x, y) < threshold
    yield H, mask, 0
    for step in range(1, 9):
        H = dlt(x[mask], y[mask])
        updated = reprojection_errors(H, x, y) < threshold
        if step == 1:
            yield H, updated, step
        if np.array_equal(updated, mask):
            break
        mask = updated
    yield H, updated, step


def main():
    summary = read_json(PIPELINE / "summary.json")
    models = read_json(ROOT / "results" / ("harris" if HARRIS else "sift") / "E3/models.json")
    marks = read_json(ROOT / "data/points/checkpoints.json")
    threshold = summary["ransac_threshold_px"]
    labels = ["4점 추정", "1회 재추정", "반복 재추정"]
    counts = [[], [], []]
    errors = [[], [], []]
    steps = []
    for item in summary["pairs"]:
        i, j = item["pair"]
        pair = f"{i}-{j}"
        points = np.asarray(marks[pair], dtype=float)
        model = models[pair]
        path = PIPELINE / f"pairs_{i:03d}_{j:03d}.csv"
        xy = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3))
        if len(xy) != item["matches"] or points.shape != (5, 4):
            raise ValueError(f"{pair} 매칭 수 또는 검증점 수를 확인하세요.")
        stored = [model["sample_normalized"], model["refit_normalized"], item["H_to_next"]]
        fits = compare(xy[:, :2], xy[:, 2:], model["sample"], threshold)
        for k, (H, mask, step) in enumerate(fits):
            np.testing.assert_allclose(H, stored[k], rtol=1e-6, atol=1e-7, err_msg=pair)
            counts[k].append(int(mask.sum()))
            errors[k].extend(reprojection_errors(H, points[:, :2], points[:, 2:]))
            if k == 2:
                steps.append(step)
        if counts[0][-1] != model["consensus_size"] or counts[2][-1] != item["inliers"]:
            raise ValueError(f"{pair} 인라이어 수가 저장된 결과와 다릅니다.")
    print(f"인라이어 기준 < {threshold:g} px, 각 쌍의 반복 재추정 횟수 {steps}")
    print("조건          쌍별 인라이어 수     합계   검증점 평균 오차")
    for label, count, err in zip(labels, counts, errors):
        print(f"{label:<9} {str(count):<19} {sum(count):>4}   {np.mean(err):.6f} px")
    if HARRIS:
        import csv
        with (ROOT/"report_checks/harris/refit.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["fit", "inliers", "mean_px", "median_px"])
            for name, count, err in zip(("sample", "once", "repeated"),counts,errors):
                writer.writerow([name, sum(count), np.mean(err), np.median(err)])
    print("세 조건의 변환 행렬이 E3와 기본 파이프라인의 저장값과 일치합니다.")


if __name__ == "__main__":
    main()
