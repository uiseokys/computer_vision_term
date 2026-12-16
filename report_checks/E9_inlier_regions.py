"""E9의 매칭과 인라이어가 왼쪽 사진(frame_002)의 어느 영역에 있는지 센다.

python report_checks/E9_inlier_regions.py
지붕선 위(y < 415)는 먼 건물과 하늘, 오른쪽 아래(x >= 850, y >= 600)는 인형이 차지하는 구석이다.
"""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DETECTOR = "harris" if "--harris" in sys.argv[1:] else "sift"
OUT = HERE / "harris" if DETECTOR == "harris" else HERE
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "experiments"))
import E9  # noqa: E402
import shared as s  # noqa: E402

ROOFLINE_Y = 415
TOY_X, TOY_Y = 850, 600


def main():
    x, _, nn = s.adjacent(E9.LEFT, DETECTOR, dataset=2)
    a, _ = s.select(nn).T
    _, mask, _ = s.model(E9.LEFT, DETECTOR, dataset=2)
    p = x[a]
    above = p[:, 1] < ROOFLINE_Y
    toy = (p[:, 0] >= TOY_X) & (p[:, 1] >= TOY_Y)
    regions = [("all", above | ~above), ("above_roofline", above), ("toy_corner", toy),
               ("building_below_roofline", ~above & ~toy)]
    rows = [dict(region=name, matches=int(r.sum()), inliers=int((r & mask).sum())) for name, r in regions]
    with (OUT / "E9_inlier_regions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
