"""90°에서 사라진 매칭을 옥타브와 검출 층까지 추적하고 공통 후보에서 다시 채점한다."""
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

from E1b import modified_descriptor


def variants(image):
    pyramid, keypoints = s.det.detect(image.astype(np.float32))
    oriented = s.desc.assign_orientation(pyramid, keypoints)
    oriented.sort(key=lambda p: abs(p[4]), reverse=True)
    base, scaled, border = {}, {}, set()
    for p in oriented:
        x, y, octave, level, _, angle = p
        key = p[:4]
        img = pyramid[octave][level]
        original = s.desc.make_descriptor(img, x, y, angle)
        variant = modified_descriptor(img, p, "A")
        if original is not None:
            base[key] = original
        if variant is not None:
            scaled[key] = variant
        elif original is not None:
            X, Y = s.desc.rotated_grid(x, y, angle)
            scale = s.det.K**(level-1)
            X, Y = x+scale*(X-x), y+scale*(Y-y)
            h, w = img.shape
            if X.min() < 1 or X.max() >= w-2 or Y.min() < 1 or Y.max() >= h-2:
                border.add(key)
    common = {k: v for k, v in base.items() if k in scaled}
    if set(scaled) != set(common) or set(base)-set(common) != border:
        raise ValueError("경계 외 다른 요인에 의한 후보 차이가 있습니다.")
    return [base, common, scaled], border


def arrays(d):
    xy = [(x*2**o, y*2**o) for x, y, o, level in d]
    return np.asarray(xy, float), np.asarray(list(d.values()), np.float32)


def run():
    img = s.gray(s.image(0))
    rotated, transform = s.test_pairs.rotated_copy(img, 90)
    left, lb = variants(img)
    right, rb = variants(rotated)
    rows, correct_sets = [], []
    official = {r["active"]: r for r in read_rows(ROOT/"results/harris/E1b/table.csv")
                if r["pair"] == "90deg"}
    for method, L, R in zip(("base", "base_common", "A"), left, right):
        x, a = arrays(L)
        y, b = arrays(R)
        pairs = s.select(s.neighbors(a, b))
        ok = s.test_pairs.correct_matches(x, y, pairs, transform)
        p, q = list(L), list(R)
        correct_sets.append({(p[i], q[j]) for i, j in pairs[ok]})
        if method in official:
            expected = official[method]
            if (len(pairs), int(ok.sum())) != (int(expected["matches"]), int(expected["correct"])):
                raise ValueError(f"{method} 결과가 표 5와 다릅니다.")
        rows.append(dict(method=method, source=len(L), target=len(R), matches=len(pairs),
                         correct=int(ok.sum()), precision=ok.mean()))
        print(rows[-1])
    base, common, scaled = correct_sets
    removed = []
    for p, q in sorted(base-scaled):
        removed.append(dict(x=p[0], y=p[1], octave=p[2], level=p[3], target_x=q[0],
                            target_y=q[1], target_octave=q[2], target_level=q[3],
                            source_border=int(p in lb), target_border=int(q in rb)))
    if not removed or not all(r["source_border"] or r["target_border"] for r in removed):
        raise ValueError("경계 이외의 감소 원인을 점검하세요.")
    if common != scaled or scaled-base:
        raise ValueError("같은 후보의 정답 매칭이 달라졌습니다.")
    print("경계에서 제외된 정답", len(removed), "쌍, 공통 후보 정답 집합 일치")
    save_rows("comparison.csv", rows)
    save_rows("removed.csv", removed)


if __name__ == "__main__":
    run()
