"""같은 난수 표본으로 조건을 비교하고 최적 4점 표본을 보관하는 계측용 RANSAC."""
from math import ceil, log, log1p
import numpy as np
import shared as s


def models(x, y, seed, budgets=(1000,), taus=(3,), stops=None):
    """예산이 20/100/500이면 같은 난수열의 앞 20/100/500회를 비교한다."""
    rng = np.random.default_rng(seed)
    best = {}
    for it in range(1, max(budgets)+1):
        ids = rng.choice(len(x), 4, replace=False)
        try:
            H = s.dlt(x[ids], y[ids])
            e = s.error(H, x, y)
        except (ValueError, np.linalg.LinAlgError):
            e = None
        if e is not None:
            for tau in taus:
                mask = e < tau
                n = int(mask.sum())
                if n < 4:
                    continue
                score = (n, -np.median(e[mask]))
                if tau not in best or score > best[tau][0]:
                    best[tau] = (score, ids.copy(), mask, it)
        # E2에서는 99% 적응형 종료 조건을 처음 만족한 시점도 기록한다.
        # 공정한 고정 예산 비교를 위해 계산 자체는 끝까지 계속한다.
        if stops is not None:
            for tau, (score, _, _, _) in best.items():
                if it >= required(score[0]/len(x)):
                    stops.setdefault(tau, it)
        if it in budgets:
            for tau in taus:
                if tau not in best:
                    raise ValueError(f"유효한 모형이 없음. seed={seed}, 반복={it}, 기준={tau}")
                _, sample, mask, found = best[tau]
                yield it, tau, sample, mask, found


def refit(x, y, mask, tau=3):
    """2.2와 같은 방법으로 합의 집합 전체를 이용해 반복 재추정한다."""
    for _ in range(8):
        H = s.dlt(x[mask], y[mask])
        updated = s.error(H, x, y) < tau
        if np.array_equal(updated, mask):
            break
        mask = updated
    return H, mask


def required(inlier_ratio, confidence=.99):
    """각 시도에서 네 점이 모두 인라이어일 확률을 w^4로 근사."""
    return 1 if inlier_ratio >= 1 else ceil(log(1-confidence)/log1p(-inlier_ratio**4))
