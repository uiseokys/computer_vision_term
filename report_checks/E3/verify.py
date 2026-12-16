"""E3 검산. 정규화 조건의 전체 15점, 한 점씩 제외한 14점, 모서리 재측정 3회를 확인한다."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
RESULT = HERE / "inputs"
FITS = ("sample", "refit")
TARGET = ("0-1", 1)  # 파일의 점 번호는 1부터 시작한다.


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def point_error(H, point):
    """앞 프레임의 (x, y)를 뒤 프레임으로 투영하고, 클릭한 (u, v)까지의 거리를 구한다."""
    x, y, u, v = point
    a, b, w = (row[0]*x + row[1]*y + row[2] for row in H)
    if abs(w) <= 1e-12:
        raise ValueError("이 점을 뒤 프레임으로 투영할 수 없습니다.")
    return math.hypot(a/w - u, b/w - v)


def two_errors(models, pair, point):
    # E3에서 저장한 두 H를 고정한다. 검증점을 이용해 모델을 다시 맞추지 않는다.
    return tuple(point_error(models[pair][fit + "_normalized"], point) for fit in FITS)


def load_original():
    points = read_json(RESULT / "checkpoints.json")
    models = read_json(RESULT / "models.json")
    with (RESULT / "errors.csv").open(encoding="utf-8-sig", newline="") as f:
        saved = {(r["pair"], int(r["point"]), r["fit"]): float(r["px"])
                 for r in csv.DictReader(f) if r["coordinates"] == "normalized"}
    errors = {}
    for pair in ("0-1", "1-2", "2-3"):
        if len(points[pair]) != 5:
            raise ValueError(f"{pair} 쌍에는 검증점 5개가 필요합니다.")
        for i, xyuv in enumerate(points[pair], start=1):
            errors[pair, i] = two_errors(models, pair, xyuv)
            for fit, e in zip(FITS, errors[pair, i]):
                if not math.isclose(e, saved[pair, i, fit], rel_tol=0, abs_tol=1e-8):
                    raise ValueError(f"{pair}의 {i}번, {fit} 오차가 errors.csv와 다릅니다.")
    return models, errors


def averages(errors):
    """15개 또는 14개 개별 오차를 똑같은 가중치로 평균한다."""
    return tuple(mean(column) for column in zip(*errors.values()))


def display(label, values):
    sample, refit = values
    print(f"{label}    {sample:.6f}    {refit:.6f}    {refit-sample:+.6f}")


def check_exclusions(errors):
    base = averages(errors)
    print("단위 px             4점 추정      재추정       차이(재추정 − 4점)")
    display("전체 15점    ", base)
    for (pair, i) in errors:
        rest = errors.copy()
        del rest[pair, i]  # 메모리의 복사본에서만 한 점을 제외한다.
        result = averages(rest)
        flip = (result[1] - result[0]) * (base[1] - base[0]) < 0
        display(f"{pair} #{i} 제외" + (" * " if flip else "   "), result)
    print("* 전체 15점과 비교해 평균 오차의 순위가 바뀐 경우입니다.")


def check_clicks(path, models, errors):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [row["trial"] for row in rows] != ["1", "2", "3"]:
        raise ValueError("start.html에서 3회 측정 후 내려받은 CSV를 지정하세요.")
    print("\n각 회차에서 0-1 쌍의 1번만 교체하고 나머지 14점은 고정합니다.")
    for row in rows:
        point = tuple(int(row[k]) for k in ("x0", "y0", "x1", "y1"))
        if any(v < 0 or v >= limit for v, limit in zip(point, (1280, 720, 1280, 720))):
            raise ValueError("사진 범위를 벗어나는 좌표입니다.")
        replaced = errors.copy()
        replaced[TARGET] = two_errors(models, TARGET[0], point)
        sample, refit = averages(replaced)
        expected = (*replaced[TARGET], sample, refit, refit-sample)
        keys = ("point_sample", "point_refit", "mean_sample", "mean_refit", "delta")
        if any(not math.isclose(value, float(row[k]), rel_tol=0, abs_tol=1e-8)
               for k, value in zip(keys, expected)):
            raise ValueError(f"{row['trial']}회 수치가 CSV와 다릅니다. 원본 파일과 좌표를 확인하세요.")
        print(f"\n{row['trial']}회  {point[:2]} → {point[2:]}")
        display("1번 점 오차  ", replaced[TARGET])
        display("15점 평균    ", (sample, refit))
    print("\n3회 모두 CSV와 일치합니다. 원본은 변경하지 않았습니다.")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("사용법  python3 verify.py [측정한 CSV 파일 경로]")
    try:
        matrices, original = load_original()
        print("정규화 조건의 15점 × 두 모델이 기존 errors.csv와 일치합니다.")
        check_exclusions(original)
        clicks = Path(sys.argv[1]).expanduser() if len(sys.argv) == 2 else HERE / "E3_clicks.csv"
        check_clicks(clicks, matrices, original)
    except (OSError, KeyError, TypeError, ValueError, IndexError, csv.Error) as exc:
        sys.exit(f"검산 중단 — {exc}")
