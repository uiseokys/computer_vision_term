"""보고서의 Harris 주 실험 검산: python3 report_checks/harris/verify.py
기존 SIFT 실험 및 E3 재측정 원본은 읽기만 한다.
"""
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CHECKS = HERE.parent
ROOT = CHECKS.parent
EXP = ROOT / "experiments"
R = ROOT / "results" / "harris"
sys.path.insert(0, str(EXP))
import shared as s
from trials import required


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, data):
    with (HERE/name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def check_detectors():
    base = rows(R/"E1a/table.csv")
    seeds = rows(CHECKS/"combined/detectors/seeds.csv")
    details = rows(CHECKS/"combined/detectors/comparison.csv")
    output = []
    for r in details:
        chosen = [v for v in seeds if v["model"] == r["model"]]
        if [int(v["seed"]) for v in chosen] != list(range(42, 52)):
            raise ValueError(r["model"])
        d = np.array([float(v["mean_px"]) for v in chosen])
        np.testing.assert_allclose([d[0], d.mean(), d.std(ddof=1)],
                                   [float(r[k]) for k in ("mean_px","seed_mean_px","seed_sd_px")])
        if r["model"].endswith("_base"):
            ref = [v for v in base if v["detector"] == r["detector"] and v["pair"] in s.PAIRS]
            assert sum(int(v["correct"]) for v in ref) == int(r["inliers"])
    for key in ("base", "lecture", "BC"):
        h, t = [np.asarray([float(r["mean_px"]) for r in seeds if r["model"] == det+"_"+key])
                for det in ("harris","sift")]
        output.append(dict(setting=key, runs=len(h), harris_lower=int((h<t).sum()),
                           mean_harris=h.mean(), mean_sift=t.mean(), mean_delta_px=(h-t).mean()))
    save("E1_seeds.csv", output)
    combo = CHECKS/"combined"
    a = s.read_json(combo/"detectors/models.json")["pair_H"]["harris_BC"]
    np.testing.assert_allclose(a, s.read_json(combo/"harris/four.json")["pair_H"])
    first = cv2.imread(str(combo/"harris/four.png"))
    second = cv2.imread(str(combo/"detectors/harris_BC.png"))
    if first is None or second is None:
        raise FileNotFoundError("먼저 검출기와 조합 비교를 실행하세요.")
    np.testing.assert_array_equal(first, second)
    print("표 3b의 7조건·10시드와 4장 합성 대조 완료")


def check_ratio():
    data = rows(R/"E2/table.csv")
    output = []
    for label in ("off", "0.6", "0.75", "0.9"):
        vals = [r for r in data if r["ratio"] == label]
        assert [r["pair"] for r in vals] == list(s.PAIRS)
        for v in vals:
            assert required(int(v["inliers"])/int(v["matches"])) == int(v["estimated_iterations_99"])
        n = sum(int(v["matches"]) for v in vals)
        k = sum(int(v["inliers"]) for v in vals)
        output.append(dict(ratio=label, matches=n, inliers=k, fraction=k/n,
                           median_iterations=int(np.median([int(v["estimated_iterations_99"]) for v in vals]))))
    save("E2_summary.csv", output)


def check_clicks():
    marks, _ = s.marks()
    assert s.read_json(R/"E3/checkpoints.json") == marks
    models = s.read_json(R/"E3/models.json")
    data = rows(R/"E3/errors.csv")
    samples = rows(CHECKS/"E3/E3_clicks.csv")
    assert len(samples) == 3
    distances = []
    for fit in ("sample", "refit"):
        errors = []
        for pair in s.PAIRS:
            p = np.asarray(marks[pair], float)
            H = np.asarray(models[pair][fit+"_normalized"])
            e = s.error(H, p[:, :2], p[:, 2:])
            np.testing.assert_allclose(e, [float(r["px"]) for r in data if
                 r["pair"]==pair and r["coordinates"]=="normalized" and r["fit"]==fit])
            errors.extend(e)
        distances.append(errors)
    errors = np.asarray(distances)
    output = []
    def add(name, scores):
        a, b = scores.mean(axis=1)
        output.append(dict(variant=name, n=scores.shape[1], sample_px=a,
                           refit_px=b, delta_px=b-a))
    add("original", errors)
    for j in range(15):
        add(f"omit_{s.PAIRS[j//5]}_{j%5+1}", np.delete(errors, j, axis=1))
    for item in samples:
        coords = np.asarray([int(item[k]) for k in ("x0", "y0", "x1", "y1")]).reshape(1, 4)
        measured = errors.copy()
        for j, fit in enumerate(("sample","refit")):
            H = np.asarray(models["0-1"][fit+"_normalized"])
            measured[j, 0] = s.error(H, coords[:, :2], coords[:, 2:])[0]
        add("click_"+item["trial"], measured)
    save("E3_sensitivity.csv", output)
    print("최초 15점과 15개 제외 조건, 같은 재측정 좌표 세 회차의 Harris 검산 완료")


def check_outputs():
    warps = rows(R/"E5/table.csv")
    output = []
    for method in dict.fromkeys(v["warp"] for v in warps):
        values = [r for r in warps if r["warp"] == method]
        inside, holes = [sum(int(r[k]) for r in values) for k in ("inside", "holes")]
        output.append(dict(method=method, inside=inside, holes=holes, fraction=holes/inside))
    save("E5_summary.csv", output)
    blend = rows(R/"E6/table.csv")
    output = []
    for w in dict.fromkeys(r["width"] for r in blend):
        values = [v for v in blend if v["width"] == w]
        output.append(dict(width=w, **{k:np.mean([float(v[k]) for v in values])
                                      for k in ("seam_proxy","ghost_proxy")}))
    save("E6_summary.csv", output)
    meta = s.read_json(R/"E9/model.json")
    np.testing.assert_allclose(s.model(2, "harris", 2)[0], meta["H"])
    points = s.read_json(ROOT/"data/points/parallax_points.json")
    for r in rows(R/"E9/table.csv"):
        p = np.asarray(points[r["group"]], float)
        e = s.error(np.asarray(meta["H"]), p[:, :2], p[:, 2:])
        np.testing.assert_allclose([e.mean(), np.median(e)], [float(r["mean_px"]), float(r["median_px"])])
    print("E5 빈칸, E6 혼합 폭, E9 세 깊이의 오차 대조 완료")


if __name__ == "__main__":
    check_detectors()
    check_ratio()
    check_clicks()
    check_outputs()
    for script in ("refit_comparison", "E4/verify", "E5/verify", "E7/verify", "E8/verify",
                   "E9_inlier_regions", "beyond_lecture", "projection_check"):
        subprocess.run([sys.executable, "-B", str(CHECKS/(script+".py")), "--harris"],
                       cwd=ROOT, check=True)
    print("Harris 검산 완료. 결과 폴더:", HERE)
