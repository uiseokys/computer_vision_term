"""같은 270개 4점 모델의 인라이어 수를 대조한 뒤 고정 검증점 오차를 비교한다."""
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
    with (OUT / (("E4_" if HARRIS else "") + name)).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

from trials import models
from E4 import BUDGETS, TAUS


def run():
    marks, _ = s.marks()
    original = read_rows(RESULTS/"E4/runs.csv")
    saved = {(v["pair"], int(v["seed"]), int(v["iterations"]), int(v["tau_px"])): v
             for v in original}
    groups = {(n, t): [] for n in BUDGETS for t in TAUS}
    details = []
    for i, pair in enumerate(s.PAIRS):
        x, y = s.matched(i, DETECTOR)
        points = np.asarray(marks[pair], float)
        for seed in range(42, 52):
            for n, t, ids, mask, _ in models(x, y, seed, BUDGETS, TAUS):
                H = s.dlt(x[ids], y[ids])
                record = saved[pair, seed, n, t]
                if int(mask.sum()) != int(record["inliers"]):
                    raise ValueError(f"{pair} 시드 {seed}의 합의 수 불일치")
                np.testing.assert_allclose(s.error(H, x[mask], y[mask]).mean(),
                                           float(record["mean_px"]), rtol=1e-6)
                errors = s.error(H, points[:, :2], points[:, 2:])
                groups[n, t].extend(errors)
                details.append(dict(pair=pair, seed=seed, iterations=n, tau_px=t,
                                    inliers=mask.sum(), mean_check_px=errors.mean(),
                                    **{f"p{k}_px": v for k, v in enumerate(errors, 1)}))
    if len(original) != 270 or len(details) != 270:
        raise ValueError("270개 모델이 필요합니다.")
    rows = [dict(iterations=n, tau_px=t, observations=len(e), mean_check_px=np.mean(e))
            for (n, t), e in groups.items()]
    save_rows("models.csv", details)
    save_rows("comparison.csv", rows)
    print("270개 합의 수와 평균 인라이어 오차 대조 완료")
    for row in rows:
        print(row)


if __name__ == "__main__":
    run()
