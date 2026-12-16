"""E1b. Lowe (2004) §§5–6.1을 바탕으로 설계한 세 변경의 누적 비교와 제거 실험."""
import numpy as np
import shared as s

# A: 스케일별 표본 간격, B: 방향 분할 투표, C: 성분 상한.
# ABC에서 C를 제거한 경우는 누적 실험 AB와 같으므로 같은 측정값을 다시 사용한다.
STEPS = [("lecture", ""), ("+A", "A"), ("+B", "AB"), ("+C", "ABC"),
         ("minus_A", "BC"), ("minus_B", "AC"), ("minus_C", "AB")]


def modified_descriptor(img, kp, flags):
    x, y, octave, level, response, angle = kp
    X, Y = s.desc.rotated_grid(x, y, angle)
    # A. 옥타브 안에서 첫 검출 층을 1로 놓고 그보다 큰 층의 표본 간격을 늘린다.
    if "A" in flags:
        step = s.det.K ** (level-1)
        X, Y = x + step*(X-x), y + step*(Y-y)
    h, w = img.shape
    if X.min() < 1 or X.max() >= w-2 or Y.min() < 1 or Y.max() >= h-2:
        return None
    sample = s.desc.bilinear
    gx = sample(img, X+1, Y) - sample(img, X-1, Y)
    gy = sample(img, X, Y+1) - sample(img, X, Y-1)
    mag = np.hypot(gx, gy)
    bins = ((np.degrees(np.arctan2(gy, gx))-angle) % 360)/45
    row, col = np.indices((16, 16))//4
    hist = np.zeros((4, 4, 8))
    if "B" in flags:
        # B. 방향 구간의 경계에서 표가 급변하는 것을 줄인다. 공간 분할은 고정한다.
        lo = np.floor(bins).astype(int)
        t = bins-lo
        np.add.at(hist, (row, col, lo % 8), mag*(1-t))
        np.add.at(hist, (row, col, (lo+1) % 8), mag*t)
    else:
        np.add.at(hist, (row, col, np.floor(bins+.5).astype(int) % 8), mag)
    d = hist.ravel()
    length = np.linalg.norm(d)
    if length == 0:
        return None
    d /= length
    if "C" in flags:
        # C. 밝은 윤곽 한두 개가 전체 벡터를 지배하지 않게 하고 다시 정규화한다.
        d = np.minimum(d, .2)
        d /= np.linalg.norm(d)
    return d


def versions(g, detector="sift"):
    pyramid, kp = s.det.detect(g.astype(np.float32), detector)
    oriented = s.desc.assign_orientation(pyramid, kp)
    oriented.sort(key=lambda p: abs(p[4]), reverse=True)
    result = {}
    # Harris에는 옥타브 내부 검출 층이 없으므로 표본 간격을 1로 둔다.
    variants = ("", "B", "BC", "C") if detector == "harris" else dict.fromkeys(f for _, f in STEPS)
    for flags in variants:
        if not flags:
            # 강의 버전은 2.2의 원래 함수를 그대로 사용한다.
            points, d = s.desc.describe_keypoints(pyramid, oriented)
        else:
            points, d = [], []
            for p in oriented:
                v = modified_descriptor(pyramid[p[2]][p[3]], p, flags)
                if v is not None:
                    points.append(p)
                    d.append(v)
        xy = [(p[0]*2**p[2], p[1]*2**p[2]) for p in points]
        result[flags] = np.array(xy, float), np.asarray(d, np.float32).reshape(-1, 128)
    return result


def harris_control():
    """같은 여섯 변환에서 Harris의 B, B+C, C를 강의식과 대조한다."""
    base = versions(s.gray(s.image(0)), "harris")
    rows = []
    for name, g, T in s.copies():
        other = versions(g, "harris")
        for flags, features in base.items():
            score = s.evaluate(features, other[flags], T)
            rows.append(dict(pair=name, active=flags or "base", **score))
    s.table("E1b", rows, "harris.csv")


def run():
    original = versions(s.gray(s.image(0)))
    rows = []
    for name, g, T in s.copies():
        transformed = versions(g)
        scores = {f: s.evaluate(original[f], transformed[f], T) for f in original}
        for idx, (label, f) in enumerate(STEPS):
            ref = "ABC" if idx >= 4 else STEPS[max(0, idx-1)][1]
            score, base = scores[f], scores[ref]
            rows.append(dict(pair=name, step=label, active=f or "base", **score,
                             reference=ref or "base", delta_correct=score["correct"]-base["correct"],
                             delta_precision_pp=100*(score["precision"]-base["precision"])))
        print("E1b", name, flush=True)
    s.table("E1b", rows)
    plt = s.drawing()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, field, title in zip(axes, ("correct", "precision"), ("Correct matches", "Precision (%)")):
        matrix = np.array([r[field] for r in rows]).reshape(6, 7)
        if field == "precision":
            matrix *= 100
        ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=matrix.max())
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.0f}" if field == "correct" else f"{value:.1f}",
                    ha="center", va="center", color="white" if value > matrix.max()*.58 else "#163249")
        ax.set(xticks=range(7), xticklabels=["Base", "A", "AB", "ABC", "w/o A", "w/o B", "w/o C"],
               yticks=range(6), yticklabels=s.SIZES+s.ROTATIONS, title=title)
        ax.axvline(3.5, color="#f1974a", lw=2)
    s.graph("E1b", fig)
    if s.DETECTOR == "harris":
        harris_control()


if __name__ == "__main__":
    run()
