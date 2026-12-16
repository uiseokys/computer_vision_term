"""E4. 세 쌍 × 반복 3조건 × 거리 3조건 × 시드 10개 = 270개 측정."""
import numpy as np
import shared as s
from trials import models, refit

BUDGETS = (20, 100, 500)
TAUS = (1, 3, 10)


def run():
    raw, rows = [], []
    for i, pair in enumerate(s.PAIRS):
        x, y = s.matched(i, s.DETECTOR)
        for seed in range(42, 52):
            for n, tau, ids, mask, found in models(x, y, seed, BUDGETS, TAUS):
                H = s.dlt(x[ids], y[ids])
                try:
                    _, final = refit(x, y, mask, tau)
                    after = int(final.sum())
                except (ValueError, np.linalg.LinAlgError):
                    after = None
                raw.append(dict(pair=pair, iterations=n, tau_px=tau, seed=seed,
                                inliers=int(mask.sum()), refit_inliers=after,
                                mean_px=s.error(H, x[mask], y[mask]).mean()))
        for n in BUDGETS:
            for tau in TAUS:
                group = [r for r in raw if r["pair"] == pair and r["iterations"] == n
                         and r["tau_px"] == tau]
                vals = [r["inliers"] for r in group]
                rows.append(dict(pair=pair, iterations=n, tau_px=tau, runs=len(group),
                                 refit_failures=sum(r["refit_inliers"] is None for r in group),
                                 mean_inliers=np.mean(vals), sample_variance=np.var(vals, ddof=1),
                                 min_inliers=min(vals), max_inliers=max(vals),
                                 mean_px=np.mean([r["mean_px"] for r in group])))
    s.table("E4", raw, "runs.csv")
    s.table("E4", rows)
    plt = s.drawing()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, layout="constrained")
    for pair, ax in zip(s.PAIRS, axes):
        for tau in TAUS:
            group = [r for r in rows if r["pair"] == pair and r["tau_px"] == tau]
            ax.errorbar(range(3), [r["mean_inliers"] for r in group],
                        yerr=[np.sqrt(r["sample_variance"]) for r in group],
                        label=f"{tau} px", marker="o", capsize=4)
        ax.set(xticks=range(3), xticklabels=BUDGETS, title=pair, xlabel="RANSAC trials")
    axes[0].set_ylabel("Inliers (mean ± sample SD, n=10)")
    axes[0].legend()
    s.graph("E4", fig)


if __name__ == "__main__":
    run()
