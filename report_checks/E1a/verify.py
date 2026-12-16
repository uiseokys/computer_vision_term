"""두 검출기의 기본 반복 재추정 H를 동일한 E3 수동 대응점 15쌍으로 평가한다."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
sys.path.insert(0, str(EXP))
import shared as s


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    marks, _ = s.marks()
    clicks = read_rows(HERE.parent/"E3/E3_clicks.csv")
    replacements = np.asarray([[int(row[k]) for k in ("x0", "y0", "x1", "y1")]
                               for row in clicks])
    if replacements.shape != (3, 4):
        raise ValueError("재측정 세 회차가 필요합니다.")
    first = np.asarray(marks["0-1"][0])
    print("최초 대비 최대 좌표 성분 차이", np.abs(replacements-first).max(), "px")
    print("재측정 내 최대 좌표 성분 차이", np.ptp(replacements, axis=0).max(), "px")
    rows, details, sensitivity = [], [], []
    stats = read_rows(ROOT/"results/harris/E1a/table.csv")
    for detector in ("harris", "sift"):
        meta = s.read_json(ROOT/"results"/"panorama"/detector/"summary.json")
        if (meta["detector"], meta["iterations"], meta["ransac_threshold_px"], meta["ratio"],
                meta["seed"]) != (detector, 1000, 3, .75, 42):
            raise ValueError("두 검출기의 기본 파이프라인을 먼저 실행하세요.")
        distances, inliers = [], 0
        for i, pair in enumerate(s.PAIRS):
            info = meta["pairs"][i]
            ref = next(r for r in stats if r["pair"] == pair and r["detector"] == detector)
            if info["pair"] != [i, i+1] or int(ref["correct"]) != info["inliers"]:
                raise ValueError(f"{detector}, {pair} 모델과 표 3a의 인라이어 수 불일치")
            H = np.array(info["H_to_next"])
            np.testing.assert_allclose(s.model(i, detector)[0], H, rtol=1e-6, atol=1e-7)
            points = np.asarray(marks[pair], float)
            err = s.error(H, points[:, :2], points[:, 2:])
            distances.extend(err)
            inliers += info["inliers"]
            details.extend(dict(detector=detector, pair=pair, point=j, px=d)
                           for j, d in enumerate(err, 1))
        rows.append(dict(detector=detector, inliers=inliers, n=len(distances),
                         mean_px=np.mean(distances), median_px=np.median(distances)))
        print(rows[-1])
        # E3의 한 모서리만 교체한다. 검출기별 반복 재추정 H와 다른 14점은 고정한다.
        H01 = np.asarray(meta["pairs"][0]["H_to_next"])
        new_errors = s.error(H01, replacements[:, :2], replacements[:, 2:])
        for trial, value in enumerate(new_errors, 1):
            sensitivity.append(dict(detector=detector, trial=trial, n=len(distances),
                                    mean_px=np.mean([value, *distances[1:]])))
    save_rows("remeasurements.csv", sensitivity)
    save_rows("errors.csv", details)
    save_rows("comparison.csv", rows)


if __name__ == "__main__":
    run()
