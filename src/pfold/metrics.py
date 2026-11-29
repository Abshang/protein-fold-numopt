import numpy as np

from .data.pdb import dist_map
from .geometry.chirality import fix_hand
from .geometry.kabsch import apply, fit, rmsd

GDT = (1.0, 2.0, 4.0, 8.0)


def d0(L):
    return max(1.24 * (L - 15) ** (1.0 / 3.0) - 1.8, 0.5) if L > 15 else 0.5


def cands(P, Q, cuts, lmin=4, iters=20):
    n = len(P)
    ls, ln = [], n
    while ln >= lmin:
        ls.append(ln)
        ln //= 2
    for ln in ls:
        for s in range(0, n - ln + 1, max(1, ln // 2)):
            for c in cuts:
                idx = np.arange(s, s + ln)
                for _ in range(iters):
                    R, pc, qc = fit(P[idx], Q[idx])
                    d = np.linalg.norm(apply(P, R, pc, qc) - Q, axis=1)
                    yield d
                    cc = c
                    new = np.nonzero(d < cc)[0]
                    while len(new) < 3:
                        cc += 0.5
                        new = np.nonzero(d < cc)[0]
                    if np.array_equal(new, idx):
                        break
                    idx = new


def superpose_scores(P, Q):
    z = d0(len(Q))
    cuts = GDT + (float(np.clip(z, 4.5, 8.0)),)
    tm, g = 0.0, np.zeros(len(GDT))
    for d in cands(P, Q, cuts):
        tm = max(tm, float(np.mean(1.0 / (1.0 + (d / z) ** 2))))
        g = np.maximum(g, [(d < c).mean() for c in GDT])
    return tm, float(g.mean())


def lddt(P, Q, r0=15.0, thr=(0.5, 1.0, 2.0, 4.0), per_res=False):
    dP, dQ = dist_map(P), dist_map(Q)
    m = (dQ < r0) & ~np.eye(len(Q), dtype=bool)
    s = np.mean([np.abs(dP - dQ) < t for t in thr], axis=0) * m
    if per_res:
        return s.sum(axis=1) / np.maximum(m.sum(axis=1), 1)
    return float(s.sum() / m.sum())


def evaluate(P, Q):
    P = fix_hand(P)
    tm, g = superpose_scores(P, Q)
    return {"rmsd": rmsd(P, Q), "tm": tm, "gdt": g, "lddt": lddt(P, Q)}
