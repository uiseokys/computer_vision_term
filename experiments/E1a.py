"""E1a. 고정 크기 Harris와 2옥타브 SIFT 검출기 비교."""
import numpy as np
import shared as s


def run():
    rows = []
    for detector in ("harris", "sift"):
        for i, name in enumerate(s.PAIRS):
            # 실제 인접 사진은 참 변환이 없어 test_pairs.py로 채점할 수 없다.
            # 기본 RANSAC(1,000회, 3 px)의 인라이어 수와 그 비율을 정답 수와 정밀도 자리에 적는다.
            x, y = s.matched(i, detector)
            inliers = int(s.model(i, detector)[1].sum())
            rows.append(dict(detector=detector, pair=name, matches=len(x), correct=inliers,
                             precision=inliers/len(x), rule="ransac_inliers_3px"))
        fa = s.features(s.gray(s.image(0)), detector)
        for name, copy, T in s.copies():
            if name in s.SIZES:
                score = s.evaluate(fa, s.features(copy, detector), T)
                rows.append(dict(detector=detector, pair=name, **score, rule="known_T_2px"))
    s.table("E1a", rows)
    plt = s.drawing()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, names, title in zip(axes, [s.PAIRS, s.SIZES],
                                ["Adjacent / RANSAC inliers (<3 px)", "Downscaled / exact T (<2 px)"]):
        for j, detector in enumerate(("harris", "sift")):
            counts = [r["correct"] for r in rows if r["detector"] == detector and r["pair"] in names]
            ax.bar_label(ax.bar(np.arange(3)+(j-.5)*.38, counts, .38, label=detector.upper()))
        ax.set(xticks=np.arange(3), xticklabels=names, title=title, ylabel="Accepted correspondences")
        ax.margins(y=.24)
    axes[0].legend(ncols=2, fontsize=8)
    s.graph("E1a", fig)


if __name__ == "__main__":
    run()
