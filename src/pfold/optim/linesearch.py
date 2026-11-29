def backtrack(fun, x, f, g, p, a0=1.0, c=1e-4, rho=0.5, maxit=50):
    gp = g @ p
    a = a0
    for k in range(maxit):
        fn, gn = fun(x + a * p)
        if fn <= f + c * a * gp:
            return a, fn, gn, k + 1
        a *= rho
    return a, fn, gn, maxit


def wolfe(fun, x, f0, g0, p, a1=1.0, c1=1e-4, c2=0.9, amax=1e3, maxit=25):
    d0 = g0 @ p
    cnt = [0]

    def ev(a):
        cnt[0] += 1
        f, g = fun(x + a * p)
        return a, f, g, g @ p

    def zoom(lo, hi):
        for _ in range(maxit):
            pt = ev(0.5 * (lo[0] + hi[0]))
            a, f, _, d = pt
            if f > f0 + c1 * a * d0 or f >= lo[1]:
                hi = pt
            else:
                if abs(d) <= -c2 * d0:
                    return pt
                if d * (hi[0] - lo[0]) >= 0:
                    hi = lo
                lo = pt
        return lo

    prev = (0.0, f0, g0, d0)
    a = min(a1, amax)
    res = prev
    for i in range(maxit):
        pt = ev(a)
        _, f, _, d = pt
        if f > f0 + c1 * a * d0 or (i > 0 and f >= prev[1]):
            res = zoom(prev, pt)
            break
        if abs(d) <= -c2 * d0:
            res = pt
            break
        if d >= 0:
            res = zoom(pt, prev)
            break
        res = prev = pt
        if a >= amax:
            break
        a = min(2.0 * a, amax)
    return res[0], res[1], res[2], cnt[0]
