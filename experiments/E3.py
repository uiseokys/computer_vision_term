"""E3. 동일한 4점·합의 집합을 사용하고 좌표 정규화와 재추정 여부만 바꾼다."""
import numpy as np
import shared as s
from trials import models


def raw_dlt(p, q):
    """정규화하지 않은 픽셀 좌표로 Ah=0을 직접 푼다."""
    x, y = p.T
    u, v = q.T
    one, zero = np.ones(len(p)), np.zeros(len(p))
    A = np.empty((2*len(p), 9))
    A[::2] = np.column_stack([-x, -y, -one, zero, zero, zero, x*u, y*u, u])
    A[1::2] = np.column_stack([zero, zero, zero, -x, -y, -one, x*v, y*v, v])
    _, _, vt = np.linalg.svd(A, full_matrices=len(p) == 4)
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def run():
    marks, source = s.marks()
    rows, details, matrices = [], [], {}
    plt = s.drawing()
    fig, axes = plt.subplots(3, 2, figsize=(11, 9.6), layout="constrained")
    for i, pair in enumerate(s.PAIRS):
        pts = np.asarray(marks[pair], float)
        for k, ax in enumerate(axes[i]):
            ax.imshow(s.image(i+k)[:, :, ::-1])
            for n, (x, y) in enumerate(pts[:, 2*k:2*k+2]):
                ax.plot(x, y, "o", ms=8, mec="#ffdf42", mfc="none", mew=1.6)
                ax.text(x-18, y+28, str(n+1), color="black", bbox=dict(fc="#ffdf42", pad=1))
            ax.set_title(f"{pair}   /   frame {i+k}")
            ax.axis("off")
        x, y = s.matched(i, s.DETECTOR)
        _, _, ids, consensus, _ = next(models(x, y, s.SEED+i))
        matrices[pair] = {"sample": ids.tolist(), "consensus_size": int(consensus.sum())}
        for method, subset in [("sample", ids), ("refit", np.flatnonzero(consensus))]:
            for mode, fit in [("raw", raw_dlt), ("normalized", s.dlt)]:
                H = fit(x[subset], y[subset])
                matrices[pair][method+"_"+mode] = H.tolist()
                e = s.error(H, pts[:, :2], pts[:, 2:])
                rows.append(dict(pair=pair, fit=method, coordinates=mode, n=len(subset),
                                 mean_px=e.mean(), max_px=e.max(), checkpoints=source))
                for j, distance in enumerate(e):
                    details.append(dict(pair=pair, fit=method, coordinates=mode, point=j+1, px=distance))
    s.table("E3", rows)
    s.table("E3", details, "errors.csv")
    s.save_json(s.folder("E3")/"models.json", matrices)
    s.save_json(s.folder("E3")/source, marks)
    fig.suptitle(source + "   /   five independent landmarks per pair")
    s.graph("E3", fig, "landmarks.png")
    fig, ax = plt.subplots(figsize=(8.3, 4.2), layout="constrained")
    for k, r in enumerate(rows[:4]):
        vals = [v["mean_px"] for v in rows[k::4]]
        ax.bar(np.arange(3)+(k-1.5)*.2, vals, width=.19, label=r["fit"]+" / "+r["coordinates"])
    ax.set(xticks=range(3), xticklabels=s.PAIRS, ylabel="Mean reprojection error (px)", title=source)
    ax.legend(ncols=2, fontsize=8)
    ax.margins(y=.3)
    s.graph("E3", fig)


if __name__ == "__main__":
    run()
