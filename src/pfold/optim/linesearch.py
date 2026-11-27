def backtrack(fun, x, f, g, p, a0=1.0, c=1e-4, rho=0.5, maxit=50):
    gp = g @ p
    a = a0
    for k in range(maxit):
        fn, gn = fun(x + a * p)
        if fn <= f + c * a * gp:
            return a, fn, gn, k + 1
        a *= rho
    return a, fn, gn, maxit
