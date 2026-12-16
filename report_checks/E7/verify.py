"""동일한 원본 720번을 기준으로 비교한 프레임 수 감소율과 오차 변화량."""
import csv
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
import shared as s


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(name, rows):
    with (OUT / (("E7_" if HARRIS else "") + name)).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    data = read_rows(RESULTS/"E7/table.csv")
    points = read_rows(RESULTS/"E7/landmark_errors.csv")
    base = next(v for v in data if int(v["step"]) == 5)
    rows = []
    for v in data:
        errors = [float(p["px"]) for p in points if p["step"] == v["step"] and p["end"] == "720"]
        if len(errors) != 5 or v["reference"] != "360":
            raise ValueError("공통 720번의 5점 확인 필요")
        np.testing.assert_allclose(np.mean(errors), float(v["common720_to_ref_px"]))
        rows.append(dict(step=v["step"], frames=v["frames"],
                         reduction_pct=100*(1-int(v["frames"])/int(base["frames"])),
                         mean_px=np.mean(errors), delta_px=np.mean(errors)-float(base["common720_to_ref_px"])))
        print(rows[-1])
    save_rows("comparison.csv", rows)


if __name__ == "__main__":
    run()
