"""표 13 검산. python3 report_checks/E8/verify.py

기본 E8의 0·1번 비교를 유지하고 같은 인접 변환으로 2·3번까지 검사한다.
캔버스의 크기만 구하므로 수십억 픽셀의 이미지를 생성하지 않는다.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
HARRIS = "--harris" in sys.argv[1:]
DETECTOR = "harris" if HARRIS else "sift"
RESULTS = ROOT / "results" / ("harris" if HARRIS else "sift")
OUT = HERE.parent / "harris" if HARRIS else HERE
sys.path.insert(0, str(EXP))
import E8  # noqa: E402


def measure(pairwise, shapes, ref):
    """분모가 한 프레임 안에서 0을 지나면 전체 캔버스의 크기도 유한하지 않다."""
    transforms = E8.chain_homographies(pairwise, ref)
    corners, failed, ratios = [], [], []
    for i, (H, shape) in enumerate(zip(transforms, shapes)):
        xy, ratio = E8.footprint(H, *shape)
        ratios.append(float(ratio))
        if xy is None:
            failed.append(i)
        else:
            corners.append(xy)

    if failed:
        width = height = math.inf
    else:
        pts = np.vstack(corners)
        extent = np.ceil(pts.max(axis=0)) - np.floor(pts.min(axis=0)) + 1
        width, height = map(int, extent)

    return {"reference": ref, **{f"area_{i}": r for i, r in enumerate(ratios)},
            "raw_width": width, "raw_height": height, "unbounded_frames": str(failed)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_original(rows):
    # 최초 두 기준의 8개 면적 배율과 캔버스가 기존 실험과 일치하는지 확인한다.
    base = RESULTS / "E8"
    areas = read_csv(base / "areas.csv")
    sizes = read_csv(base / "table.csv")
    if len(areas) != 8 or len(sizes) != 2:
        raise ValueError("기본 E8 실험의 0·1번 결과를 확인하세요.")
    for a in areas:
        value = rows[int(a["reference"])]["area_" + a["frame"]]
        np.testing.assert_allclose(value, float(a["area_ratio"]), rtol=1e-7)
    for s in sizes:
        row = rows[int(s["reference"])]
        for name in ("raw_width", "raw_height"):
            if row[name] != float(s[name]):
                raise ValueError(f"기준 {s['reference']}의 {name}이 기본 E8과 다릅니다.")
        if row["unbounded_frames"] != s["unbounded_frames"]:
            raise ValueError("기본 E8과 발산 프레임이 다릅니다.")


def main():
    path = ROOT / "results/panorama"/DETECTOR/"summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if [p["pair"] for p in data["pairs"]] != [[0, 1], [1, 2], [2, 3]]:
        raise ValueError("Set 1의 인접 프레임 세 쌍이 필요합니다.")
    pairwise = [np.asarray(p["H_to_next"], dtype=float) for p in data["pairs"]]
    shapes = [E8.s.image(i).shape[:2] for i in range(4)]
    rows = [measure(pairwise, shapes, ref) for ref in range(4)]
    check_original(rows)
    if "--csv" in sys.argv[1:]:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    if set(sys.argv[1:]) - {"--harris"}:
        raise SystemExit("python3 report_checks/E8/verify.py [--csv]")
    actual = read_csv(RESULTS / "E8/all_references.csv")
    if len(actual) != len(rows):
        raise ValueError("E8 실험에 기준이 4개 있어야 합니다.")
    for row, recorded in zip(rows, actual):
        for key, value in row.items():
            if key == "unbounded_frames":
                if value != recorded[key]:
                    raise ValueError("기본 E8의 발산 여부 불일치")
            else:
                np.testing.assert_allclose(value, float(recorded[key]), rtol=1e-8)
    if HARRIS:
        with (OUT/"E8_reference_comparison.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    saved = read_csv(OUT/"E8_reference_comparison.csv" if HARRIS else HERE/"reference_comparison.csv")
    if len(saved) != len(rows):
        raise ValueError("비교표에 기준 4개가 모두 있어야 합니다.")
    print("기준         0번         1번         2번         3번      전체 캔버스(px)")
    for row, recorded in zip(rows, saved):
        for key, value in row.items():
            if key == "unbounded_frames":
                if value != recorded[key]:
                    raise ValueError(f"기준 {row['reference']}의 발산 여부가 다릅니다.")
            else:
                np.testing.assert_allclose(value, float(recorded[key]), rtol=1e-8, err_msg=key)
        ratios = [row[f"area_{i}"] for i in range(4)]
        labels = ["발산" if math.isinf(v) else f"{v:,.2f}배" for v in ratios]
        w, h = row["raw_width"], row["raw_height"]
        canvas = "유한 크기 없음" if math.isinf(w) else f"{w:,} × {h:,}"
        print(f" {row['reference']}   " + " ".join(f"{v:>10}" for v in labels) + "    " + canvas)
    print("기본 E8의 두 조건과 표 13의 네 조건이 모두 저장된 통계와 일치합니다.")


if __name__ == "__main__":
    main()
