"""E2. 동일한 두 최근접 이웃으로 거리비만 바꾼다."""
import numpy as np
import shared as s
from trials import models, refit, required


def run():
    rows = []
    labels = ["off", "0.6", "0.75", "0.9"]
    for i, name in enumerate(s.PAIRS):
        for label in labels:
            ratio = None if label == "off" else float(label)
            x, y = s.matched(i, s.DETECTOR, ratio=ratio)
            stops = {}
            budget, tau, ids, mask, found = next(models(x, y, s.SEED+i, stops=stops))
            # 같은 예산으로 뽑은 최적 4점 모형을 기본 수치로 기록한다.
            # 재추정 실패는 버리지 않는다. 기준 H는 2.2 기본값으로 얻은 근사치다.
            try:
                _, final = refit(x, y, mask)
                after = int(final.sum())
            except (ValueError, np.linalg.LinAlgError):
                after = None
            reference = s.error(s.model(i, s.DETECTOR)[0], x, y) < tau
            rows.append(dict(pair=name, ratio=label, matches=len(x), inliers=int(mask.sum()),
                             inlier_ratio=mask.mean(), estimated_iterations_99=required(mask.mean()),
                             best_sample_iteration=found, adaptive_stop=stops.get(tau, ">1000"),
                             actual_budget=budget, refit_inliers=after,
                             status="failed" if after is None else "ok",
                             baseline_fraction=reference.mean(),
                             baseline_iterations_99=required(reference.mean())))
    s.table("E2", rows)
    plt = s.drawing()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, field, title in zip(axes, ["matches", "inlier_ratio", "estimated_iterations_99"],
                                ["Matches", "Inlier fraction", "Required trials at 99% (estimate)"]):
        for name in s.PAIRS:
            ax.plot(labels, [r[field] for r in rows if r["pair"] == name], "o-", label=name)
        ax.set(xlabel="Ratio threshold", title=title)
        ax.grid(axis="y", alpha=.25)
    axes[-1].set_yscale("log")
    axes[0].legend()
    s.graph("E2", fig)


if __name__ == "__main__":
    run()
