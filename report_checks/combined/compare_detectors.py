"""Set 1의 같은 네 장에서 검출기를 바꾸고 같은 수동 15쌍으로 평가한다.

기본 설정(강의식·1,000회·반복)과 추가 설정(500회·1회)을 분리한다.
고정 스케일 Harris에는 B+C를 적용한다. SIFT에도 B+C를 적용해 비교하고
기존 SIFT A+B+C 결과로 표본 간격 A의 효과를 따로 확인한다.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
from verify import (HERE, ROOT, chain_homographies, correspondences, features,
                    models, read_rows, render, s, save_rows)
from trials import refit

OUT = HERE / "detectors"
SEEDS = range(42, 52)


def fit(matches, seed, flags):
    """4점 표본 선택과 재추정에는 자동 매칭만 제공한다."""
    budgets = (500, 1000) if flags == "lecture" else (500,)
    fits = {it: [] for it in budgets}
    for i, (x, y) in enumerate(matches):
        for it, tau, _, mask, _ in models(x, y, seed+i, budgets, (3,)):
            if it == 1000:
                H, _ = refit(x, y, mask, tau)
            else:
                H = s.dlt(x[mask], y[mask])
            n = int((s.error(H, x, y) < tau).sum())
            if n < 4 or not np.isfinite(H).all():
                raise ValueError(f"유효하지 않은 모델: {flags}, {seed+i}, {it}")
            fits[it].append((H, len(x), int(mask.sum()), n))
    return fits


def evaluate(fits, marks):
    errors = []
    for pair, (H, *_) in zip(s.PAIRS, fits):
        pts = np.asarray(marks[pair], float)
        errors.append(s.error(H, pts[:, :2], pts[:, 2:]))
    errors = np.asarray(errors)
    if errors.shape != (3, 5) or not np.isfinite(errors).all():
        raise ValueError("각 인접 쌍의 5점 오차를 확인하세요.")
    return errors


def compare_saved(name, matrices, errors):
    """기본 두 모델과 종전 SIFT ABC의 행렬 및 점별 오차를 다시 대조한다."""
    if name.endswith("_base"):
        detector = name.split("_")[0]
        meta = s.read_json(ROOT/"results"/"panorama"/detector/"summary.json")
        expected = [r["H_to_next"] for r in meta["pairs"]]
        points = read_rows(HERE.parent/"E1a"/"errors.csv")
        distances = [float(r["px"]) for r in points if r["detector"] == detector]
    elif name == "sift_ABC":
        meta = s.read_json(HERE/"sift/four.json")
        expected, distances = meta["pair_H"], meta["errors_px"]
    else:
        return
    np.testing.assert_allclose(matrices, expected, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(errors.ravel(), distances, atol=1e-6, rtol=1e-6)


def run():
    images = [s.image(i) for i in range(4)]
    ids = s.read_json(ROOT/"data/Set1_frames/summary.json")["selection"]["chosen_src_frames"]
    marks, _ = s.marks()
    OUT.mkdir(exist_ok=True)
    summary, repeats, pairs, details, maps = [], [], [], [], {}
    for detector in ("harris", "sift"):
        variants = ("lecture", "BC") if detector == "harris" else ("lecture", "BC", "ABC")
        for flags in variants:
            data = [features(img, detector, flags) for img in images]
            matches = [correspondences(a, b) for a, b in zip(data, data[1:])]
            for seed in SEEDS:
                for it, fits in fit(matches, seed, flags).items():
                    suffix = "base" if it == 1000 else flags
                    name = f"{detector}_{suffix}"
                    errors = evaluate(fits, marks)
                    row = dict(model=name, detector=detector, descriptor=flags,
                               iterations=it, refit="repeat" if it == 1000 else "once",
                               seed=seed, matches=sum(r[1] for r in fits),
                               inliers=sum(r[3] for r in fits), n=errors.size,
                               mean_px=errors.mean(), median_px=np.median(errors))
                    repeats.append(row)
                    if seed != s.SEED:
                        continue
                    matrices = [r[0] for r in fits]
                    compare_saved(name, matrices, errors)
                    maps[name] = [H.tolist() for H in matrices]
                    for i, (_, count, initial, final) in enumerate(fits):
                        pairs.append(dict(model=name, pair=s.PAIRS[i], seed=seed+i,
                                          matches=count, sample_inliers=initial,
                                          inliers=final, mean_px=errors[i].mean()))
                        details.extend(dict(model=name, pair=s.PAIRS[i], point=j, px=e)
                                       for j, e in enumerate(errors[i], 1))
                    if flags == "BC":
                        transforms = chain_homographies(matrices, 1)
                        pano = render(images, transforms, 1, width=50)
                        s.save_image(OUT/(name+".png"), pano)
                    summary.append(row.copy())
                    print(name, row["matches"], row["inliers"], f"{row['mean_px']:.6f} px",
                          errors.mean(axis=1).round(5), flush=True)
    for row in summary:
        subset = [r for r in repeats if r["model"] == row["model"]]
        if [r["seed"] for r in subset] != list(SEEDS):
            raise ValueError("시드가 누락되거나 중복되었습니다.")
        values = np.array([r["mean_px"] for r in subset])
        row.update(seed_mean_px=values.mean(), seed_sd_px=values.std(ddof=1))
    s.save_json(OUT/"models.json", dict(ids=ids, reference=ids[1], ratio=s.RATIO,
                threshold_px=3, seed=s.SEED, bc_band_px=50, pair_H=maps))
    for key, records in (("comparison", summary), ("seeds", repeats),
                         ("pairs", pairs), ("errors", details)):
        save_rows(OUT/(key+".csv"), records)
    print("기본 모델 2개와 기존 SIFT ABC의 행렬·오차 일치. 7조건, 조건별 시드 10개.")


if __name__ == "__main__":
    run()
