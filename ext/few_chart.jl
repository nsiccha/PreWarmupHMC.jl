# The few-directions chart as ReactiveKernelMethods methods: the
# effects' likelihood curvature is a diagonal plus K directions,
#
#     R = diag(dl) + UF UF',      dl (J), UF (J, K),
#
# so that nothing stored or computed grows with the square of the number of effects J; every solve is K by K.
#
# Written once, here, for every target: natively through ReactiveKernelMethods, and emitted to JAX and portable C++.
# The arithmetic is on a generic `Target`: effect j has the prior location mu[j] and log scale ls[j]
# at the shared values theta (`t.prior`), s = exp(ls); the chart works in the standardized effect z = (b - mu) / s,
# which the model holds as x = form mu + f z with f = exp(form ls) (form 1: the effect itself; 0: z). The prior's
# third value (a noise log scale) is not used by this chart.
#
# The map, with dg = 1 + s^2 dl, h = dg^-1/2, A = diag(s h) UF (J, K), Lg Lg' = I + A'A:
#
#     theta = m + Lp r[shared]                       (the shared values' Gaussian)
#     a = h (w - A (I + A'A)^-1 A'w),  w = s h (e + B theta)
#     z = a + h (q - A Lg^-T (I + Lg)^-1 A'q),  q = r[effects]
#     log volume = sum log diag Lp + sum form ls - 1/2 sum log dg - sum log diag Lg
#
# and its gradient is written out by hand (reverse order, the Cholesky factor's adjoint included), so that the frame
# density's gradient needs one call of the model's gradient and one of the prior's pullback, as in piece B's chart.
# The model enters through ext/online_methods.jl's bindings (`online_bindings`), each taking the runtime `data`
# (`NamedTuple()` for a data-free target) as its last argument, so one compiled method serves several data sets.
#
# Like ext/online_methods.jl, the helpers read and write single elements, for the portable C++ emission.

# ---------------------------------------------------------------- small pieces

# I + A'A.
@traceable function few_gram(A)
    J = size(A, 1)
    K = size(A, 2)
    G = zeros(K, K)
    for k in 1:K
        for l in 1:K
            s = k == l ? 1.0 : 0.0
            for j in 1:J
                s = s + A[j, k] * A[j, l]
            end
            G[k, l] = s
        end
    end
    G
end

# A'v.
@traceable function few_tmul(A, v)
    J = size(A, 1)
    K = size(A, 2)
    out = zeros(K)
    for k in 1:K
        s = 0.0
        for j in 1:J
            s = s + A[j, k] * v[j]
        end
        out[k] = s
    end
    out
end

# A u.
@traceable function few_mul(A, u)
    J = size(A, 1)
    K = size(A, 2)
    out = zeros(J)
    for j in 1:J
        s = 0.0
        for k in 1:K
            s = s + A[j, k] * u[k]
        end
        out[j] = s
    end
    out
end

# I + L.
@traceable function few_plus_identity(L)
    K = size(L, 1)
    N = zeros(K, K)
    for k in 1:K
        for l in 1:K
            N[k, l] = L[k, l] + (k == l ? 1.0 : 0.0)
        end
    end
    N
end

# The effects' prior scales at the shared values, and f = exp(form ls).
@traceable function few_scales(ls, form)
    J = length(ls)
    s, f = zeros(J), zeros(J)
    for j in 1:J
        s[j] = exp(ls[j])
        f[j] = exp(form[j] * ls[j])
    end
    (s, f)
end

# ---------------------------------------------------------------- the map

# The chart's pieces, keeping what the gradient needs: the effects' location in the chart `c = e + B theta`, `dg`,
# `h`, `A`, the Cholesky factor `Lg` of I + A'A, `w`, `beta = (I + A'A)^-1 A'w` and the mean `a`.
@traceable function few_parts(s, theta, dl, UF, e, B)
    J = length(s)
    K = size(UF, 2)
    predictors = few_predict(theta, B, J)
    c, dg, h, w = zeros(J), zeros(J), zeros(J), zeros(J)
    A = zeros(J, K)
    for j in 1:J
        dg[j] = 1.0 + s[j] * s[j] * dl[j]
        h[j] = 1.0 / sqrt(dg[j])
        sigma = s[j] * h[j]
        for k in 1:K
            A[j, k] = sigma * UF[j, k]
        end
        t = e[j]
        for k in 1:length(predictors)
            t = t + B[j, k] * predictors[k]
        end
        c[j] = t
        w[j] = sigma * t
    end
    Lg = online_cholesky(few_gram(A))
    beta = online_backward(Lg, online_forward(Lg, few_tmul(A, w)))
    Ab = few_mul(A, beta)
    a = zeros(J)
    for j in 1:J
        a[j] = h[j] * (w[j] - Ab[j])
    end
    (c, dg, h, A, Lg, w, beta, a)
end

# The model point of chart position `q`, with the pieces of the way there that the gradient needs: `u = A'q[effects]`,
# `v1 = (I + Lg)^-1 u`, `zc = Lg^-T v1`, `y0 = q[effects] - A zc` and the standardized effects `z = a + h y0`.
@traceable function few_to_model(q, mu, f, form, a, h, A, Lg, effects)
    J = length(effects)
    qe = zeros(J)
    for j in 1:J
        qe[j] = q[effects[j]]
    end
    u = few_tmul(A, qe)
    v1 = online_forward(few_plus_identity(Lg), u)
    zc = online_backward(Lg, v1)
    Az = few_mul(A, zc)
    y0, z = zeros(J), zeros(J)
    x = copy(q)
    for j in 1:J
        y0[j] = qe[j] - Az[j]
        z[j] = a[j] + h[j] * y0[j]
        x[effects[j]] = form[j] * mu[j] + f[j] * z[j]
    end
    (x, qe, u, v1, zc, y0, z)
end

# log |det| of the map from the frame to the model.
@traceable function few_log_volume(ls, form, dg, Lg, cL)
    total = 0.0
    for j in 1:length(ls)
        total = total + form[j] * ls[j] - 0.5 * log(dg[j])
    end
    for k in 1:size(Lg, 1)
        total = total - log(Lg[k, k])
    end
    if size(cL, 1) == size(cL, 2)
        for k in 1:size(cL, 1)
            total = total + log(abs(cL[k, k]))
        end
    else
        for k in 1:size(cL, 1)
            total = total + log(cL[k, 1])
        end
        for l in 1:size(cL, 2)-2
            total = total + log(cL[l, size(cL, 2)])
        end
    end
    total
end

# The chart position of model point `x` (before whitening the shared values).
@traceable function few_from_model(x, mu, f, form, a, dg, A, Lg, effects)
    J = length(effects)
    v = zeros(J)
    for j in 1:J
        i = effects[j]
        v[j] = sqrt(dg[j]) * ((x[i] - form[j] * mu[j]) / f[j] - a[j])
    end
    back = few_mul(A, online_backward(few_plus_identity(Lg), few_tmul(A, v)))
    q = copy(x)
    for j in 1:J
        q[effects[j]] = v[j] + back[j]
    end
    q
end

# The frame position of chart position `q`: the shared values whitened by N(cm, cL cL').
@traceable function few_whiten(q, cm, cL, shared)
    p = length(shared)
    t = zeros(p)
    for k in 1:p
        t[k] = q[shared[k]] - cm[k]
    end
    u = size(cL, 2) == p ? online_forward(cL, t) : few_factor_apply(t, cL, true, true)
    r = copy(q)
    for k in 1:p
        r[shared[k]] = u[k]
    end
    r
end

# ---------------------------------------------------------------- the gradient, by hand

# The adjoint of the lower Cholesky factor: from `Lbar` (the lower triangle of the gradient in Lg) to the symmetric
# gradient in the factored matrix, L^-T Phi(L' Lbar) L^-1 symmetrized (Phi: the lower triangle, its diagonal halved).
@traceable function few_cholesky_adjoint(L, Lbar)
    K = size(L, 1)
    P = zeros(K, K)
    for i in 1:K
        for j in 1:i
            s = 0.0
            for k in i:K
                s = s + L[k, i] * Lbar[k, j]
            end
            P[i, j] = i == j ? 0.5 * s : s
        end
    end
    # L^-T P L^-1: columns of P through L^-T, then rows through L^-1
    Y = zeros(K, K)
    for j in 1:K
        col = zeros(K)
        for i in 1:K
            col[i] = P[i, j]
        end
        y = online_backward(L, col)
        for i in 1:K
            Y[i, j] = y[i]
        end
    end
    S = zeros(K, K)
    for i in 1:K
        row = zeros(K)
        for j in 1:K
            row[j] = Y[i, j]
        end
        y = online_backward(L, row)
        for j in 1:K
            S[i, j] = y[j]
        end
    end
    G = zeros(K, K)
    for i in 1:K
        for j in 1:K
            G[i, j] = 0.5 * (S[i, j] + S[j, i])
        end
    end
    G
end

# The cotangents of the chart's pieces from the model's gradient `gx` at the model point: the gradient in the chart's
# effect coordinates `gqe`, in the prior's location `cmu` and log scale `cls` (for its pullback), and in the shared
# values through the effects' location in the chart (`ctheta = B'cbar`). The log volume's terms are included.
@traceable function few_cotangents(gx, mu, s, f, form, dl, UF, B, c, dg, h, A, Lg, w, beta, a, qe, u, v1, zc, y0, z, effects)
    J = length(effects)
    K = size(A, 2)
    p = size(B, 2)
    zbar, cmu, cls, hbar, ybar = zeros(J), zeros(J), zeros(J), zeros(J), zeros(J)
    for j in 1:J
        g = gx[effects[j]]
        zbar[j] = f[j] * g
        cmu[j] = form[j] * g
        cls[j] = form[j] * (g * f[j] * z[j] + 1.0)
        hbar[j] = zbar[j] * y0[j]
        ybar[j] = h[j] * zbar[j]
    end
    Abar = zeros(J, K)
    for j in 1:J
        for k in 1:K
            Abar[j, k] = -ybar[j] * zc[k]
        end
    end
    zcbar = few_tmul(A, ybar)
    for k in 1:K
        zcbar[k] = -zcbar[k]
    end
    gqe = copy(ybar)
    # zc = Lg^-T v1, v1 = (I + Lg)^-1 u, u = A'q
    v1bar = online_forward(Lg, zcbar)
    ubar = online_backward(few_plus_identity(Lg), v1bar)
    Lbar = zeros(K, K)
    for i in 1:K
        for k in 1:i
            Lbar[i, k] = -zc[i] * v1bar[k] - ubar[i] * v1[k]
        end
        Lbar[i, i] = Lbar[i, i] - 1.0 / Lg[i, i]
    end
    Au = few_mul(A, ubar)
    for j in 1:J
        gqe[j] = gqe[j] + Au[j]
        for k in 1:K
            Abar[j, k] = Abar[j, k] + qe[j] * ubar[k]
        end
    end
    # a = h (w - A beta), beta = M^-1 A'w
    Ab = few_mul(A, beta)
    tt, wbar = zeros(J), zeros(J)
    for j in 1:J
        hbar[j] = hbar[j] + zbar[j] * (w[j] - Ab[j])
        tt[j] = h[j] * zbar[j]
        wbar[j] = tt[j]
        for k in 1:K
            Abar[j, k] = Abar[j, k] - tt[j] * beta[k]
        end
    end
    betabar = few_tmul(A, tt)
    for k in 1:K
        betabar[k] = -betabar[k]
    end
    bbar = online_backward(Lg, online_forward(Lg, betabar))
    Ab2 = few_mul(A, bbar)
    for j in 1:J
        wbar[j] = wbar[j] + Ab2[j]
        for k in 1:K
            Abar[j, k] = Abar[j, k] + w[j] * bbar[k]
        end
    end
    # M = I + A'A: its gradient from the solve (-bbar beta', symmetrized) and from the Cholesky factor
    Mbar = few_cholesky_adjoint(Lg, Lbar)
    for k in 1:K
        for l in 1:K
            Mbar[k, l] = Mbar[k, l] - 0.5 * (bbar[k] * beta[l] + bbar[l] * beta[k])
        end
    end
    for j in 1:J
        for k in 1:K
            t = 0.0
            for l in 1:K
                t = t + A[j, l] * Mbar[l, k]
            end
            Abar[j, k] = Abar[j, k] + 2.0 * t
        end
    end
    # A = diag(s h) UF, w = s h c; then h = dg^-1/2, dg = 1 + s^2 dl, s = exp(ls)
    cbar = zeros(J)
    for j in 1:J
        sigma = s[j] * h[j]
        sigmabar = wbar[j] * c[j]
        for k in 1:K
            sigmabar = sigmabar + Abar[j, k] * UF[j, k]
        end
        cbar[j] = sigma * wbar[j]
        sbar = sigmabar * h[j]
        hb = hbar[j] + sigmabar * s[j]
        dgbar = -0.5 * hb * h[j] * h[j] * h[j] - 0.5 / dg[j]
        sbar = sbar + 2.0 * s[j] * dl[j] * dgbar
        cls[j] = cls[j] + s[j] * sbar
    end
    ctheta = zeros(p)
    for k in 1:p
        t = 0.0
        for j in 1:J
            t = t + B[j, k] * cbar[j]
        end
        ctheta[k] = t
    end
    (gqe, cmu, cls, few_pull_slopes(B, J, ctheta), cbar)
end

@traceable function few_feature_location(e, D, F)
    out = copy(e)
    for k in 1:size(D, 2)
        for j in 1:length(e)
            out[j] = out[j] + online_feature_term(D[j, k], F[j, k])
        end
    end
    out
end

@traceable function few_feature_cotangents(cbar, D)
    out = zeros(size(D, 1), size(D, 2))
    for k in 1:size(D, 2)
        for j in 1:size(D, 1)
            out[j, k] = cbar[j] * D[j, k]
        end
    end
    out
end

# A row of feature values/cotangents, stored with the effect index fastest.
@traceable function few_feature_row(F, b, J)
    n = div(size(F, 2), max(J, 1))
    out = zeros(J, n)
    for k in 1:n
        for j in 1:J
            out[j, k] = F[b, (k - 1) * J + j]
        end
    end
    out
end

# Cell-local basis regression. A tiny ridge on standardized slopes makes
# redundant declared features harmless. Give constant columns (including padding)
# zero slope to avoid amplifying roundoff when undoing the scaling. Test constancy
# on the positive-weight rows directly. A varying column can matter even below
# the scale floor. QR includes ridge rows and leaves the intercept unpenalized.
# Shared slopes also take a ridge determined by the number of training rows.
@traceable function few_basis_fit(T, F, Y, w, ridge)
    N = size(T, 1)
    J = size(Y, 2)
    p = size(T, 2)
    nf = div(size(F, 2), max(J, 1))
    q = p + nf
    coef = zeros(q + 1, J)
    W = 0.0
    for b in 1:N
        W = W + w[b]
    end
    for j in 1:J
        centre, scale, varies = zeros(q), zeros(q), zeros(q)
        A, y = zeros(N + q, q + 1), zeros(N + q, 1)
        for k in 1:q
            c = 0.0
            seen = false
            previous = 0.0
            for b in 1:N
                v = k <= p ? T[b, k] : F[b, (k - p - 1) * J + j]
                c = c + w[b] * v
                if w[b] > 0.0
                    if seen & (v != previous)
                        varies[k] = 1.0
                    end
                    previous = v
                    seen = true
                end
            end
            centre[k] = ifelse(varies[k] > 0.0, c / W, previous)
            v2 = 0.0
            for b in 1:N
                v = k <= p ? T[b, k] : F[b, (k - p - 1) * J + j]
                v2 = v2 + w[b] * (v - centre[k]) * (v - centre[k])
            end
            scale[k] = sqrt(max(v2 / W, 1e-24))
            for b in 1:N
                v = k <= p ? T[b, k] : F[b, (k - p - 1) * J + j]
                A[b, k + 1] = sqrt(w[b]) * (v - centre[k]) / scale[k]
            end
            # the shared values' slopes also take a ridge of strength `ridge`, from the rows' support (`online_ridge`)
            A[N + k, k + 1] = sqrt((1e-10 + ifelse(k <= p, ridge, 0.0)) * W)
        end
        for b in 1:N
            A[b, 1] = sqrt(w[b])
            y[b, 1] = sqrt(w[b]) * Y[b, j]
        end
        fit = few_lstsq(A, y)
        intercept = fit[1, 1]
        for k in 1:q
            coef[k + 1, j] = ifelse(varies[k] > 0.0, fit[k + 1, 1] / scale[k], 0.0)
            intercept = intercept - coef[k + 1, j] * centre[k]
        end
        coef[1, j] = intercept
    end
    coef
end

@traceable function few_basis_residual(T, F, Y, w, factor, ridge)
    coef = few_basis_fit(T, F, Y, w, ridge)
    N, J, p = size(T, 1), size(Y, 2), size(T, 2)
    nf = div(size(F, 2), max(J, 1))
    out = zeros(N, J)
    for j in 1:J
        for b in 1:N
            mean = coef[1, j]
            for k in 1:p
                mean = mean + coef[k + 1, j] * T[b, k]
            end
            for k in 1:nf
                mean = mean + coef[p + k + 1, j] * F[b, (k - 1) * J + j]
            end
            out[b, j] = (Y[b, j] - mean) * factor[j]
        end
    end
    out
end

# ---------------------------------------------------------------- the fit

# The thin QR factorization of A (m x n, m >= n) by Householder reflections, with LAPACK's signs (R[k, k] has the sign
# opposite to the column's leading entry): Q (m x n) and R (n x n).
@traceable function few_qr(A)
    m = size(A, 1)
    n = size(A, 2)
    R = copy(A)
    V = zeros(m, n)
    for k in 1:n
        norm2 = 0.0
        for i in k:m
            norm2 = norm2 + R[i, k] * R[i, k]
        end
        alpha = sqrt(norm2)
        lead = R[k, k]
        beta = lead >= 0 ? -alpha : alpha
        vnorm2 = norm2 - lead * lead + (lead - beta) * (lead - beta)
        if vnorm2 > 0
            scale = 1.0 / sqrt(vnorm2)
            V[k, k] = (lead - beta) * scale
            for i in k+1:m
                V[i, k] = R[i, k] * scale
            end
            for l in k:n
                t = 0.0
                for i in k:m
                    t = t + V[i, k] * R[i, l]
                end
                for i in k:m
                    R[i, l] = R[i, l] - 2.0 * V[i, k] * t
                end
            end
        end
    end
    Q = zeros(m, n)
    for i in 1:n
        Q[i, i] = 1.0
    end
    for kk in 1:n
        k = n + 1 - kk
        for l in 1:n
            t = 0.0
            for i in k:m
                t = t + V[i, k] * Q[i, l]
            end
            for i in k:m
                Q[i, l] = Q[i, l] - 2.0 * V[i, k] * t
            end
        end
    end
    Rn = zeros(n, n)
    for i in 1:n
        for l in i:n
            Rn[i, l] = R[i, l]
        end
    end
    (Q, Rn)
end

# The least-squares solution of A X = Y (A: m x n of full column rank, Y: m x c) through A's thin QR factorization.
@traceable function few_lstsq(A, Y)
    QR = few_qr(A)
    Q = QR[1]
    R = QR[2]
    m = size(A, 1)
    n = size(A, 2)
    c = size(Y, 2)
    X = zeros(n, c)
    for l in 1:c
        b = zeros(n)
        for k in 1:n
            t = 0.0
            for i in 1:m
                t = t + Q[i, k] * Y[i, l]
            end
            b[k] = t
        end
        for kk in 1:n
            k = n + 1 - kk
            t = b[k]
            for j in k+1:n
                t = t - R[k, j] * X[j, l]
            end
            X[k, l] = t / R[k, k]
        end
    end
    X
end

# A * B for small matrices.
@traceable function few_matmul(A, B)
    m = size(A, 1)
    n = size(A, 2)
    c = size(B, 2)
    C = zeros(m, c)
    for i in 1:m
        for l in 1:c
            t = 0.0
            for k in 1:n
                t = t + A[i, k] * B[k, l]
            end
            C[i, l] = t
        end
    end
    C
end

# A' * B.
@traceable function few_tmatmul(A, B)
    m = size(A, 1)
    n = size(A, 2)
    c = size(B, 2)
    C = zeros(n, c)
    for i in 1:n
        for l in 1:c
            t = 0.0
            for k in 1:m
                t = t + A[k, i] * B[k, l]
            end
            C[i, l] = t
        end
    end
    C
end

# The columns of V belonging to the k largest of the values ev, largest first (no sort: k passes of a maximum).
@traceable function few_leading(ev, V, k)
    n = length(ev)
    taken = zeros(n)
    U = zeros(size(V, 1), k)
    for l in 1:k
        best = 0
        for i in 1:n
            if taken[i] == 0.0
                if best == 0
                    best = i
                elseif ev[i] > ev[best]
                    best = i
                end
            end
        end
        taken[best] = 1.0
        for r in 1:size(V, 1)
            U[r, l] = V[r, best]
        end
    end
    U
end

# The directions in a fixed order and sign, so that the chart does not depend on how an eigendecomposition orders and
# signs its vectors (the map's Cholesky factor of I + A'A does, though diag(dl) + UF UF' does not): ascending in `ec`,
# as numpy's eigh orders them, each column's entry of largest magnitude (the first such) positive.
@traceable function few_canonical(ec, UF)
    J = size(UF, 1)
    K = size(UF, 2)
    taken = zeros(K)
    eo = zeros(K)
    out = zeros(J, K)
    for l in 1:K
        best = 0
        for i in 1:K
            if taken[i] == 0.0
                if best == 0
                    best = i
                elseif ec[i] < ec[best]
                    best = i
                end
            end
        end
        taken[best] = 1.0
        eo[l] = ec[best]
        top = 1
        for j in 2:J
            if abs(UF[j, best]) > abs(UF[top, best])
                top = j
            end
        end
        sign = UF[top, best] < 0 ? -1.0 : 1.0
        for j in 1:J
            out[j, l] = sign * UF[j, best]
        end
    end
    (eo, out)
end

# The rows of Y weighted by sqrt(w).
@traceable function few_weighted(Y, sw)
    N = size(Y, 1)
    c = size(Y, 2)
    out = zeros(N, c)
    for b in 1:N
        for l in 1:c
            out[b, l] = Y[b, l] * sw[b]
        end
    end
    out
end

# The rows of Y with zero rows below them to `m` rows: the right-hand side of a system with ridge rows.
@traceable function few_pad_rows(Y, m)
    N = size(Y, 1)
    c = size(Y, 2)
    out = zeros(m, c)
    for b in 1:N
        for l in 1:c
            out[b, l] = Y[b, l]
        end
    end
    out
end

# The weighted rows `X1w` of [1, theta] with a ridge row a shared value below them: a ridge of strength `ridge`
# (`online_ridge`) on its slope in the units of its weighted spread, so on its standardized slope; the intercept free.
# With `ridge` 0 the rows are zero and the least-squares solution is the one without them.
@traceable function few_ridge_rows(X1w, T, w, ridge)
    N = size(X1w, 1)
    q = size(X1w, 2)
    p = q - 1
    out = zeros(N + p, q)
    for b in 1:N
        for l in 1:q
            out[b, l] = X1w[b, l]
        end
    end
    W = 0.0
    for b in 1:N
        W = W + w[b]
    end
    for k in 1:p
        c = 0.0
        for b in 1:N
            c = c + w[b] * T[b, k]
        end
        c = c / W
        v = 0.0
        for b in 1:N
            v = v + w[b] * (T[b, k] - c) * (T[b, k] - c)
        end
        out[N + k, k + 1] = ifelse(ridge > 0.0, sqrt(ridge * max(v, 1e-24 * W)), 0.0)
    end
    out
end

# Y less its weighted regression on X1 (`X1w`: its weighted rows, with any ridge rows below them), the columns then
# multiplied by `factor` (per column).
@traceable function few_residual(X1, X1w, Y, sw, factor)
    C = few_lstsq(X1w, few_pad_rows(few_weighted(Y, sw), size(X1w, 1)))
    F = few_matmul(X1, C)
    N = size(Y, 1)
    J = size(Y, 2)
    out = zeros(N, J)
    for b in 1:N
        for j in 1:J
            out[b, j] = (Y[b, j] - F[b, j]) * factor[j]
        end
    end
    out
end

# The effects' fit: (dl, UF, e, B) from the packed rows z (the standardized effects), g (the model's gradient
# in them), s (the effects' prior scales), theta (the shared values) with weights w; `omega` is the range finder's
# random matrix (J x min(K + 8, J)), K the number of directions. Also the K values the directions' matrix had before
# it was made non-negative (`ec`).
@traceable function few_effects_fit_features(Z, G, S, T, F, w, omega, K, ridge)
    N = size(Z, 1)
    J = size(Z, 2)
    p = size(T, 2)
    L = size(omega, 2)
    sw, W1 = zeros(N), 0.0
    for b in 1:N
        sw[b] = sqrt(w[b])
        W1 = W1 + w[b]
    end
    Bt, Y = zeros(N, J), zeros(N, J)
    D, invD = zeros(J), zeros(J)
    for j in 1:J
        t = 0.0
        for b in 1:N
            Bt[b, j] = Z[b, j] * S[b, j]
            Y[b, j] = (G[b, j] + Z[b, j]) / S[b, j]
            t = t + w[b] * S[b, j]
        end
        D[j] = t / W1
        invD[j] = 1.0 / D[j]
    end
    X1 = zeros(N, p + 1)
    for b in 1:N
        X1[b, 1] = 1.0
        for k in 1:p
            X1[b, k+1] = T[b, k]
        end
    end
    X1w = few_ridge_rows(few_weighted(X1, sw), T, w, ridge)
    nf = div(size(F, 2), max(J, 1))
    bt = nf == 0 ? few_residual(X1, X1w, Bt, sw, invD) : few_basis_residual(T, F, Bt, w, invD, ridge)
    yt = nf == 0 ? few_residual(X1, X1w, Y, sw, D) : few_basis_residual(T, F, Y, w, D, ridge)
    Yw = few_weighted(yt, sw)
    QR = few_qr(few_tmatmul(Yw, few_matmul(Yw, omega)))
    Q = QR[1]
    for it in 1:2
        QR = few_qr(few_tmatmul(Yw, few_matmul(Yw, Q)))
        Q = QR[1]
    end
    YQ = few_matmul(Yw, Q)
    eig = online_eigen(few_tmatmul(YQ, YQ))
    U = few_matmul(Q, few_leading(eig[1], eig[2], K))
    bu = few_matmul(bt, U)
    yu = few_matmul(yt, U)
    nyu = zeros(N, K)
    for b in 1:N
        for k in 1:K
            nyu[b, k] = -yu[b, k] * sw[b]
        end
    end
    lam0 = few_lstsq(few_weighted(bu, sw), nyu)
    lam = zeros(K, K)
    for k in 1:K
        for l in 1:K
            lam[k, l] = 0.5 * (lam0[k, l] + lam0[l, k])
        end
    end
    bl = few_matmul(bu, lam)
    dl = zeros(J)
    # When the directions span this level (including a single effect),
    # the orthogonal residual is zero. Fitting a diagonal to roundoff
    # here can overwhelm a correctly selected centre coefficient.
    for j in 1:ifelse(K < J, J, 0)
        num = 0.0
        den = 0.0
        for b in 1:N
            left = yt[b, j]
            proj = 0.0
            for k in 1:K
                left = left + bl[b, k] * U[j, k]
                proj = proj + bu[b, k] * U[j, k]
            end
            bperp = bt[b, j] - proj
            num = num + w[b] * left * bperp
            den = den + w[b] * bperp * bperp
        end
        dl[j] = max(-num / max(den, 1e-300), 0.0)
    end
    Mk = zeros(K, K)
    for k in 1:K
        for l in 1:K
            t = lam[k, l]
            for j in 1:J
                t = t - U[j, k] * dl[j] * U[j, l]
            end
            Mk[k, l] = t
        end
    end
    eig2 = online_eigen(Mk)
    ec0 = eig2[1]
    Vc = eig2[2]
    UF0 = zeros(J, K)
    for j in 1:J
        for l in 1:K
            t = 0.0
            for k in 1:K
                t = t + U[j, k] * Vc[k, l]
            end
            UF0[j, l] = t * sqrt(max(ec0[l], 0.0)) / D[j]
        end
    end
    for j in 1:J
        dl[j] = dl[j] / (D[j] * D[j])
    end
    canon = few_canonical(ec0, UF0)
    ec = canon[1]
    UF = canon[2]
    BU = few_matmul(Bt, UF)
    Yc = zeros(N, J)
    for b in 1:N
        for j in 1:J
            t = Y[b, j] + Bt[b, j] * dl[j]
            for k in 1:K
                t = t + BU[b, k] * UF[j, k]
            end
            Yc[b, j] = nf == 0 ? t * sw[b] : t
        end
    end
    cb = nf == 0 ? few_lstsq(X1w, few_pad_rows(Yc, size(X1w, 1))) : few_basis_fit(T, F, Yc, w, ridge)
    e = zeros(J)
    B = zeros(J, p)
    DF = zeros(J, nf)
    for j in 1:J
        e[j] = cb[1, j]
        for k in 1:p
            B[j, k] = cb[k+1, j]
        end
        for k in 1:nf
            DF[j, k] = cb[p+k+1, j]
        end
    end
    (dl, UF, e, B, ec, DF)
end

@traceable function few_effects_fit(Z, G, S, T, w, omega, K, ridge)
    fit = few_effects_fit_features(Z, G, S, T, zeros(size(T, 1), 0), w, omega, K, ridge)
    (fit[1], fit[2], fit[3], fit[4], fit[5])
end

# ---------------------------------------------------------------- the centre's candidates

# The natural term per row that the effects' location `e + B theta + DF F` fits (few_effects_fit_features's `Yc`): the
# model's gradient in the effects in their own units plus the curvature `diag(dl) + UF UF'` times the effects less
# their prior location.
@traceable function few_centre_target(Z, G, S, dl, UF)
    N = size(Z, 1)
    J = size(Z, 2)
    K = size(UF, 2)
    Bt, Yc = zeros(N, J), zeros(N, J)
    for b in 1:N
        for j in 1:J
            Bt[b, j] = Z[b, j] * S[b, j]
        end
    end
    BU = few_matmul(Bt, UF)
    for b in 1:N
        for j in 1:J
            t = (G[b, j] + Z[b, j]) / S[b, j] + Bt[b, j] * dl[j]
            for k in 1:K
                t = t + BU[b, k] * UF[j, k]
            end
            Yc[b, j] = t
        end
    end
    Yc
end

# A candidate's part of effect `j`'s centre in fold `f`: its column residualized on the base and on the cell's picks so
# far (`fp`, every row: the training rows' residual and the held-out rows' extension), and its coefficient `g` from
# the training residual (0 for a column without spread left on the training rows).
@traceable function few_candidate_part(FT, GB, RES, fold, w, f, j, n, J, cap)
    N = size(FT, 1)
    fp = zeros(N)
    col = (f - 1) * J + j
    for b in 1:N
        fp[b] = FT[b, col]
    end
    for i in 1:n
        gcol = ((f - 1) * cap + (i - 1)) * J + j
        a = 0.0
        for b in 1:N
            if (fold[b] > 0.0) & (fold[b] != f)
                a = a + w[b] * FT[b, col] * GB[b, gcol]
            end
        end
        for b in 1:N
            fp[b] = fp[b] - a * GB[b, gcol]
        end
    end
    nrm, num, tot = 0.0, 0.0, 0.0
    rcol = (f - 1) * J + j
    for b in 1:N
        if (fold[b] > 0.0) & (fold[b] != f)
            nrm = nrm + w[b] * fp[b] * fp[b]
            num = num + w[b] * fp[b] * RES[b, rcol]
            tot = tot + w[b] * FT[b, col] * FT[b, col]
        end
    end
    ok = (nrm > 1e-10 * tot) & (nrm > 0.0)
    g = ifelse(ok, num / max(nrm, 1e-300), 0.0)
    (fp, g, ok, nrm)
end

# Each cell's held-out miss of its centre, from the held-out residuals `R` (N x J, the natural term less the centre)
# summed over the rows `fold[b] > 0` with weights `w`: per row the residual of the cell's effects in the curvature of
# the effects given the shared values, r' (diag(Dg) + UF UF')^-1 r (Woodbury through the Cholesky factor `LW` of
# I + UF' diag(Dg)^-1 UF), the squared distance of the centre from the row's in widths.
@traceable function few_cell_misses(R, Dg, LW, UF, cells, fold, w, ncells)
    N = size(R, 1)
    J = size(R, 2)
    K = size(UF, 2)
    # Accumulate all cells in one pass over the effects. Index by cell number,
    # including gaps for cells that have no candidates. One solve per cell and
    # row, with the same small Woodbury factor as the full chart.
    out = zeros(ncells)
    diagonal = zeros(ncells)
    v = zeros(ncells, K)
    y = zeros(K)
    for b in 1:N
        if fold[b] > 0.0
            for j in 1:J
                c = Int(cells[j])
                if c > 0
                    u = R[b, j] / Dg[b, j]
                    diagonal[c] = diagonal[c] + R[b, j] * u
                    for k in 1:K
                        v[c, k] = v[c, k] + UF[j, k] * u
                    end
                end
            end
            for c in 1:ncells
                loss = diagonal[c]
                diagonal[c] = 0.0
                for k in 1:K
                    t = v[c, k]
                    v[c, k] = 0.0
                    for l in 1:k-1
                        t = t - LW[b, (l - 1) * K + k] * y[l]
                    end
                    y[k] = t / LW[b, (k - 1) * K + k]
                    loss = loss - y[k] * y[k]
                end
                out[c] = out[c] + w[b] * loss
            end
        end
    end
    out
end

# `v` less its projections on the `n` columns `o + s, o + 2s, ..., o + n s` of `Q` (orthonormal under the weights
# `wt`, modified Gram-Schmidt), on every row: the weighted rows' residual and the other rows' extension.
@traceable function few_project_out(v, Q, o, n, s, wt)
    N = length(v)
    out = copy(v)
    for i in 1:n
        c = o + i * s
        a = 0.0
        for b in 1:N
            a = a + wt[b] * out[b] * Q[b, c]
        end
        for b in 1:N
            out[b] = out[b] - a * Q[b, c]
        end
    end
    out
end

# Shared coordinates can occur again as authored values, including under
# log(exp(x)). Do not fit the rounding error left by projecting such a
# column on the shared coordinates or a declared feature.
@traceable function few_project_column(v, Q, o, n, s, wt)
    out = few_project_out(v, Q, o, n, s, wt)
    total, residual = 0.0, 0.0
    for b in 1:length(v)
        total = total + wt[b] * v[b] * v[b]
        residual = residual + wt[b] * out[b] * out[b]
    end
    if residual <= 1e-24 * total
        for b in 1:length(v)
            out[b] = 0.0
        end
    end
    out
end

# `v` made orthonormal to the `n` columns of `Q` that few_project_out reads, under the weights `wt`, and of unit
# weighted norm; zero (and `false`) when less than 1e-10 of its weighted square is left.
@traceable function few_orthogonalize(v, Q, o, n, s, wt)
    N = length(v)
    tot = 0.0
    for b in 1:N
        tot = tot + wt[b] * v[b] * v[b]
    end
    out = few_project_out(v, Q, o, n, s, wt)
    nrm = 0.0
    for b in 1:N
        nrm = nrm + wt[b] * out[b] * out[b]
    end
    ok = (nrm > 1e-10 * tot) & (nrm > 0.0)
    sc = ifelse(ok, 1.0 / sqrt(max(nrm, 1e-300)), 0.0)
    for b in 1:N
        out[b] = out[b] * sc
    end
    (out, ok)
end

# Train on one chain parity, score on the other. The bases and the held-out
# residuals do not depend on how many candidate columns the model offers.
@traceable function few_pick_folds(w, chains)
    N = length(w)
    fold = zeros(N)
    n1 = 0
    n2 = 0
    for b in 1:N
        f = 0.0
        if (w[b] > 0.0) & (chains[b] > 0.0)
            f = ifelse(chains[b] - 2.0 * floor(0.5 * chains[b]) == 0.0, 2.0, 1.0)
        end
        fold[b] = f
        n1 = n1 + ifelse(f == 1.0, 1, 0)
        n2 = n2 + ifelse(f == 2.0, 1, 0)
    end
    (fold, n1, n2)
end

@traceable function few_pick_base(T, F, Yc, S, dl, UF, w, fold, cells, counts, declared)
    N = size(T, 1)
    p = size(T, 2)
    J = size(Yc, 2)
    K = size(UF, 2)
    # The curvature of the effects given the shared values, per row (its diagonal, and Woodbury's factor).
    Dg = zeros(N, J)
    LW = zeros(N, K * K)
    for b in 1:N
        for j in 1:J
            Dg[b, j] = dl[j] + 1.0 / (S[b, j] * S[b, j])
        end
        C = zeros(K, K)
        for k in 1:K
            for l in 1:K
                t = ifelse(k == l, 1.0, 0.0)
                for j in 1:J
                    t = t + UF[j, k] * UF[j, l] / Dg[b, j]
                end
                C[k, l] = t
            end
        end
        L = online_cholesky(C)
        for l in 1:K
            for k in 1:K
                LW[b, (l - 1) * K + k] = L[k, l]
            end
        end
    end
    # Fit the intercept and shared predictors once per fold. Declared terms come next.
    # Adjacent effects in the same cell can share a scalar candidate's projections.
    q0 = 1 + p
    B0 = zeros(N, 2 * q0)
    GD = zeros(N, 2 * J * max(declared, 1))
    RES = zeros(N, 2 * J)
    same = zeros(J)
    for j in 2:J
        eq = (cells[j] == cells[j - 1]) & (cells[j] > 0.0)
        for k in 1:declared
            for b in 1:N
                eq = eq & (F[b, (k - 1) * J + j] == F[b, (k - 1) * J + j - 1])
            end
        end
        same[j] = ifelse(eq, 1.0, 0.0)
    end
    for f in 1:2
        wt = zeros(N)
        for b in 1:N
            wt[b] = ifelse((fold[b] > 0.0) & (fold[b] != f), w[b], 0.0)
        end
        for i in 1:q0
            v = zeros(N)
            for b in 1:N
                if i == 1
                    v[b] = 1.0
                else
                    v[b] = T[b, i - 1]
                end
            end
            part = few_orthogonalize(v, B0, (f - 1) * q0, i - 1, 1, wt)
            for b in 1:N
                B0[b, (f - 1) * q0 + i] = part[1][b]
            end
        end
        for j in 1:J
            if cells[j] > 0.0
                for k in 1:declared
                    v = zeros(N)
                    for b in 1:N
                        v[b] = F[b, (k - 1) * J + j]
                    end
                    v = few_project_column(v, B0, (f - 1) * q0, q0, 1, wt)
                    part = few_orthogonalize(v, GD, ((f - 1) * declared) * J + j - J, k - 1, J, wt)
                    for b in 1:N
                        GD[b, ((f - 1) * declared + k - 1) * J + j] = part[1][b]
                    end
                end
                v = zeros(N)
                for b in 1:N
                    v[b] = Yc[b, j]
                end
                v = few_project_out(few_project_out(v, B0, (f - 1) * q0, q0, 1, wt), GD,
                                    ((f - 1) * declared) * J + j - J, declared, J, wt)
                for b in 1:N
                    RES[b, (f - 1) * J + j] = v[b]
                end
            end
        end
    end
    held = zeros(N, J)
    for b in 1:N
        for j in 1:J
            f = Int(fold[b])
            if f > 0
                held[b, j] = RES[b, (f - 1) * J + j]
            end
        end
    end
    ncells = length(counts)
    # A relative gain on numerical noise can select a different extra
    # feature on each backend. Stop at a residual of 1e-12 of the
    # original centre in the same norm (these losses are squared).
    scale = few_cell_misses(Yc, Dg, LW, UF, cells, fold, w, ncells)
    current = few_cell_misses(held, Dg, LW, UF, cells, fold, w, ncells)
    (Dg, LW, B0, GD, same, scale, RES, held, current)
end

# Residualize one candidate on the fixed base of both folds.
@traceable function few_pick_column(F, k, B0, GD, same, fold, w, cells, declared)
    N = size(F, 1)
    J = length(cells)
    q0 = div(size(B0, 2), 2)
    FT = zeros(N, 2 * J)
    for f in 1:2
        wt = zeros(N)
        for b in 1:N
            wt[b] = ifelse((fold[b] > 0.0) & (fold[b] != f), w[b], 0.0)
        end
        for j in 1:J
            if cells[j] > 0.0
                col = (f - 1) * J + j
                dup = same[j] > 0.0
                if dup
                    for b in 1:N
                        dup = dup & (F[b, (k - 1) * J + j] == F[b, (k - 1) * J + j - 1])
                    end
                end
                if dup
                    for b in 1:N
                        FT[b, col] = FT[b, col - 1]
                    end
                else
                    v = zeros(N)
                    for b in 1:N
                        v[b] = F[b, (k - 1) * J + j]
                    end
                    v = few_project_column(v, B0, (f - 1) * q0, q0, 1, wt)
                    v = few_project_column(v, GD, ((f - 1) * declared) * J + j - J, declared, J, wt)
                    for b in 1:N
                        FT[b, col] = v[b]
                    end
                end
            end
        end
    end
    FT
end

# Carry the best loss, global index and residual columns across blocks.
# Strict improvement after the first qualifying candidate preserves tie order.
@traceable function few_pick_panel(best, panel, offset, width, base, GB, RES, held, fold, w, cells,
                                   declared, UF, cap, count, done, picks)
    limit = copy(best[1])
    chosen = copy(best[2])
    winners = copy(best[3])
    N = length(w)
    J = length(cells)
    ncells = length(count)
    for k in 1:width
        slot = offset + k
        used = zeros(ncells)
        for c in 1:ncells
            for i in 1:cap
                if picks[(c - 1) * cap + i] == slot
                    used[c] = 1.0
                end
            end
        end
        FT = few_pick_column(panel, k, base[3], base[4], base[5], fold, w, cells, declared)
        trial = copy(held)
        for j in 1:J
            c = Int(cells[j])
            if c > 0
                if (done[c] == 0.0) & (used[c] == 0.0)
                    for f in 1:2
                        part = few_candidate_part(FT, GB, RES, fold, w, f, j, Int(count[c]), J, cap)
                        fp = part[1]
                        g = part[2]
                        for b in 1:N
                            if fold[b] == f
                                trial[b, j] = held[b, j] - g * fp[b]
                            end
                        end
                    end
                end
            end
        end
        miss = few_cell_misses(trial, base[1], base[2], UF, cells, fold, w, ncells)
        for c in 1:ncells
            if (done[c] == 0.0) & (used[c] == 0.0) & isfinite(miss[c])
                if (miss[c] < limit[c]) | ((chosen[c] == 0.0) & (miss[c] == limit[c]))
                    limit[c] = miss[c]
                    chosen[c] = 1.0 * slot
                end
            end
        end
        for j in 1:J
            c = Int(cells[j])
            if c > 0
                if chosen[c] == slot
                    for b in 1:N
                        winners[b, j] = FT[b, j]
                        winners[b, J + j] = FT[b, J + j]
                    end
                end
            end
        end
    end
    (limit, chosen, winners)
end

# Only this loop needs a model-specific operation. The native binding reads
# a block from its target. A closed kernel calls its model's own query. The
# dense helper for small pools and reference checks reads the supplied rows.
function few_pick_definition(name, read)
    :(function $name(T, F, Yc, S, dl, UF, w, chains, cells, counts, declared, slots, P, X, idx, data)
        J = length(cells)
        N = length(w)
        ncells = length(counts)
        cap = min(slots, P)
        picks = zeros(ncells * cap)
        folds = few_pick_folds(w, chains)
        fold = folds[1]
        q = 1 + size(T, 2) + declared
        if (cap > 0) & (folds[2] > q + 1) & (folds[3] > q + 1)
            base = few_pick_base(T, F, Yc, S, dl, UF, w, fold, cells, counts, declared)
            RES = copy(base[7])
            held = copy(base[8])
            current = copy(base[9])
            GB = zeros(N, 2 * J * cap)
            count = zeros(ncells)
            # Cells in other levels have no effects in this scan.
            done = ones(ncells)
            for j in 1:J
                c = Int(cells[j])
                if c > 0
                    done[c] = 0.0
                end
            end
            for step in 1:cap
                scan = false
                for c in 1:ncells
                    if (count[c] + counts[c] >= slots) | (current[c] <= 1e-24 * base[6][c])
                        done[c] = 1.0
                    end
                    scan = scan | (done[c] == 0.0)
                end
                best = (0.99 .* current, zeros(ncells), zeros(N, 2 * J))
                for block in 1:ifelse(scan, div(P + 7, 8), 0)
                    offset = (block - 1) * 8
                    width = min(P - offset, 8)
                    panel = $read(X, idx, declared + offset, width, data)
                    best = few_pick_panel(best, panel, offset, width, base, GB, RES, held, fold, w, cells,
                                          declared, UF, cap, count, done, picks)
                end
                chosen = best[2]
                FT = best[3]
                for c in 1:ncells
                    if chosen[c] > 0
                        picks[(c - 1) * cap + step] = chosen[c]
                        count[c] = count[c] + 1.0
                        current[c] = best[1][c]
                    else
                        done[c] = 1.0
                    end
                end
                for j in 1:J
                    c = Int(cells[j])
                    if c > 0
                        winner = Int(chosen[c])
                        if winner > 0
                            n = Int(count[c]) - 1
                            for f in 1:2
                                part = few_candidate_part(FT, GB, RES, fold, w, f, j, n, J, cap)
                                fp = part[1]
                                g = part[2]
                                sn = ifelse(part[3], 1.0 / sqrt(max(part[4], 1e-300)), 0.0)
                                gcol = ((f - 1) * cap + n) * J + j
                                rcol = (f - 1) * J + j
                                for b in 1:N
                                    GB[b, gcol] = fp[b] * sn
                                    RES[b, rcol] = RES[b, rcol] - g * fp[b]
                                    if fold[b] == f
                                        held[b, j] = RES[b, rcol]
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        picks
    end)
end

@traceable function few_dense_panel(F, cells, offset, width, data)
    J = length(cells)
    out = zeros(size(F, 1), J * 8)
    for i in 1:(J * width)
        for b in 1:size(F, 1)
            out[b, i] = F[b, J * offset + i]
        end
    end
    out
end
@eval @traceable $(few_pick_definition(:few_pick_stored, :few_dense_panel))

# Each effect reads its own cell's declared terms and winners, in model order.
@traceable function few_active_slots(cells, counts, declared, W, picks, cap)
    J = length(cells)
    act = zeros(J, W)
    for j in 1:J
        c = Int(cells[j])
        used = declared
        if c > 0
            used = Int(counts[c])
            for i in 1:cap
                k = Int(picks[(c - 1) * cap + i])
                if k > 0
                    act[j, declared + k] = 1.0
                end
            end
        end
        for k in 1:used
            act[j, k] = 1.0
        end
    end
    act
end

@traceable function few_centre_pick(T, F, Yc, S, dl, UF, w, chains, cells, counts, declared, slots)
    W = div(size(F, 2), max(length(cells), 1))
    P = W - declared
    picks = few_pick_stored(T, F, Yc, S, dl, UF, w, chains, cells, counts, declared, slots, P, F, cells, 0)
    (few_active_slots(cells, counts, declared, W, picks, min(slots, P)), picks)
end

# The feature columns each effect's centre reads (`act[j, k] > 0`), in slot order, gathered into `width` slots (zero
# columns after them), and the slot each came from (0 for none).
@traceable function few_gather_features(F, act, width)
    N = size(F, 1)
    J = size(act, 1)
    W = size(act, 2)
    out = zeros(N, J * width)
    idx = zeros(J, width)
    for j in 1:J
        s = 0
        for k in 1:W
            if (act[j, k] > 0.0) & (s < width)
                s = s + 1
                idx[j, s] = 1.0 * k
                for b in 1:N
                    out[b, (s - 1) * J + j] = F[b, (k - 1) * J + j]
                end
            end
        end
    end
    (out, idx)
end

# The coefficients of the gathered slots (few_gather_features) back in the slots they came from, 0 elsewhere.
@traceable function few_scatter_coefficients(DG, idx, W)
    J = size(DG, 1)
    out = zeros(J, W)
    for j in 1:J
        for s in 1:size(DG, 2)
            k = Int(idx[j, s])
            if k > 0
                out[j, k] = DG[j, s]
            end
        end
    end
    out
end

# The effects' fit with candidates (few_effects_fit_features's numbers, `DF` over every slot of `F`): first on the
# declared slots only, whose curvature and natural term the pick (few_centre_pick) reads, then on the declared slots
# and the picks, unpicked slots' coefficients 0.
@traceable function few_effects_fit_candidates(Z, G, S, T, F, w, chains, cells, counts, declared, slots, omega, K, ridge)
    N = size(Z, 1)
    J = size(Z, 2)
    W = div(size(F, 2), max(J, 1))
    Fd = zeros(N, J * declared)
    for b in 1:N
        for i in 1:(J * declared)
            Fd[b, i] = F[b, i]
        end
    end
    base = few_effects_fit_features(Z, G, S, T, Fd, w, omega, K, ridge)
    Yc = few_centre_target(Z, G, S, base[1], base[2])
    selection = few_centre_pick(T, F, Yc, S, base[1], base[2], w, chains, cells, counts, declared, slots)
    # If no candidate earned a slot, retain the original regression exactly.
    # Even all-zero padding would switch a linear fit to the ridge solver.
    picked = false
    for i in 1:length(selection[2])
        picked = picked | (selection[2][i] > 0.0)
    end
    if picked
        width = min(W, max(slots, declared))
        gathered = few_gather_features(F, selection[1], width)
        fit = few_effects_fit_features(Z, G, S, T, gathered[1], w, omega, K, ridge)
        DF = few_scatter_coefficients(fit[6], gathered[2], W)
        result = (fit[1], fit[2], fit[3], fit[4], fit[5], DF, selection[2])
    else
        DF = zeros(J, W)
        for k in 1:declared
            for j in 1:J
                DF[j, k] = base[6][j, k]
            end
        end
        result = (base[1], base[2], base[3], base[4], base[5], DF, selection[2])
    end
    result
end

# The shared values' Gaussian N(m, Lp Lp') from the weighted rows' positions `Th` and gradients `Gt` in the chart (the
# Batch-and-Match update of Cai et al. 2024 with its learning rate taken to infinity):
# S = C^1/2 (C^1/2 Gamma C^1/2)^-1/2 C^1/2, m = S gbar + zbar; C and Gamma off their diagonals shrunk by `sigma`.
@traceable function few_gaussian(Th, Gt, w, sigma)
    N = size(Th, 1)
    p = size(Th, 2)
    n = 0.0
    for b in 1:N
        n = n + w[b]
    end
    zb, gb = zeros(p), zeros(p)
    for k in 1:p
        tz = 0.0
        tg = 0.0
        for b in 1:N
            tz = tz + w[b] * Th[b, k]
            tg = tg + w[b] * Gt[b, k]
        end
        zb[k] = tz / n
        gb[k] = tg / n
    end
    Cz, Gam = zeros(p, p), zeros(p, p)
    for k in 1:p
        for l in 1:p
            tz = 0.0
            tg = 0.0
            for b in 1:N
                tz = tz + w[b] * Th[b, k] * Th[b, l]
                tg = tg + w[b] * Gt[b, k] * Gt[b, l]
            end
            # off the diagonal shrunk by the rows' support `sigma` (`online_support`)
            shrink = ifelse(k == l, 1.0, sigma)
            Cz[k, l] = shrink * (tz / n - zb[k] * zb[l])
            Gam[k, l] = shrink * (tg / n - gb[k] * gb[l])
        end
    end
    e1 = online_eigen(Cz)
    Vh = zeros(p, p)
    for k in 1:p
        for l in 1:p
            t = 0.0
            for i in 1:p
                t = t + e1[2][k, i] * sqrt(max(e1[1][i], 0.0)) * e1[2][l, i]
            end
            Vh[k, l] = t
        end
    end
    e2 = online_eigen(few_matmul(few_matmul(Vh, Gam), Vh))
    Mid = zeros(p, p)
    for k in 1:p
        for l in 1:p
            t = 0.0
            for i in 1:p
                t = t + e2[2][k, i] / sqrt(max(e2[1][i], 1e-300)) * e2[2][l, i]
            end
            Mid[k, l] = t
        end
    end
    Sg0 = few_matmul(few_matmul(Vh, Mid), Vh)
    Sg = zeros(p, p)
    for k in 1:p
        for l in 1:p
            Sg[k, l] = 0.5 * (Sg0[k, l] + Sg0[l, k])
        end
    end
    m = zeros(p)
    for k in 1:p
        t = zb[k]
        for l in 1:p
            t = t + Sg[k, l] * gb[l]
        end
        m[k] = t
    end
    (m, online_cholesky(Sg))
end

# Per row the packed effects (chart.pack): z = (x - form mu) / f, the model's gradient in them g = gx f, the prior
# scales s, and the shared values theta.
@traceable function few_pack(X, GX, MU, LS, effects, shared, form)
    N = size(X, 1)
    J = length(effects)
    p = length(shared)
    Z, G, S, T = zeros(N, J), zeros(N, J), zeros(N, J), zeros(N, p)
    for b in 1:N
        for j in 1:J
            i = effects[j]
            s = exp(LS[b, j])
            f = exp(form[j] * LS[b, j])
            Z[b, j] = (X[b, i] - form[j] * MU[b, j]) / f
            G[b, j] = GX[b, i] * f
            S[b, j] = s
        end
        for k in 1:p
            T[b, k] = X[b, shared[k]]
        end
    end
    (Z, G, S, T)
end

# Per row the cotangents of the chart's frame position at the row's model point under the effects' part of a chart
# (the shared values left as they are): the effects' gradient is not needed, only what goes to the shared values (the
# prior's cotangents for its pullback, and the part through the effects' location).
@traceable function few_rows_cotangents(X, GX, MU, LS, T, F, dl, UF, e, B, DF, effects, shared, form)
    N = size(X, 1)
    J = length(effects)
    p = length(shared)
    d = size(X, 2)
    CMU, CLS, CT, CL = zeros(N, J), zeros(N, J), zeros(N, p), zeros(N)
    CF = zeros(N, J * size(DF, 2))
    for b in 1:N
        x, gx, mu, ls, theta = zeros(d), zeros(d), zeros(J), zeros(J), zeros(p)
        for i in 1:d
            x[i] = X[b, i]
            gx[i] = GX[b, i]
        end
        for j in 1:J
            mu[j] = MU[b, j]
            ls[j] = LS[b, j]
        end
        for k in 1:p
            theta[k] = T[b, k]
        end
        sf = few_scales(ls, form)
        ef = few_feature_location(e, DF, few_feature_row(F, b, J))
        parts = few_parts(sf[1], theta, dl, UF, ef, B)
        q = few_from_model(x, mu, sf[2], form, parts[8], parts[2], parts[4], parts[5], effects)
        way = few_to_model(q, mu, sf[2], form, parts[8], parts[3], parts[4], parts[5], effects)
        cot = few_cotangents(gx, mu, sf[1], sf[2], form, dl, UF, B, parts[1], parts[2], parts[3], parts[4], parts[5],
                             parts[6], parts[7], parts[8], way[2], way[3], way[4], way[5], way[6], way[7], effects)
        for j in 1:J
            CMU[b, j] = cot[2][j]
            CLS[b, j] = cot[3][j]
        end
        for k in 1:p
            CT[b, k] = cot[4][k]
        end
        for k in 1:size(DF, 2)
            for j in 1:J
                CF[b, (k - 1) * J + j] = cot[5][j] * DF[j, k]
            end
        end
    end
    (CMU, CLS, CT, CL, CF)
end

# The shared values' gradient per row: the model's, the prior's pullback and the part through the effects' location.
@traceable function few_shared_gradient(GX, PULLED, CT, shared)
    N = size(GX, 1)
    p = length(shared)
    Gt = zeros(N, p)
    for b in 1:N
        for k in 1:p
            i = shared[k]
            Gt[b, k] = GX[b, i] + PULLED[b, i] + CT[b, k]
        end
    end
    Gt
end

# ---------------------------------------------------------------- the method

# The sampler's density at frame position `r` under the few-directions chart (`dl`, `UF`, `e`, `B`, `cm`, `cL`),
# with its gradient `g`; also the model point `x`, the model's log density `lp` and gradient `gx` there.
@kernel few_frame_point(r, dl, UF, e, B, DF, cm, cL, effects, shared, form, data, prior, density, pullback,
                        features, feature_pullback) = begin
    q = online_unwhiten(r, cm, cL, shared)
    theta = online_theta(q, shared)
    pr = prior(q, data)
    mu = pr[1]
    ls = pr[2]
    sf = few_scales(ls, form)
    s = sf[1]
    fe = sf[2]
    F = features(q, data)
    ef = few_feature_location(e, DF, F)
    parts = few_parts(s, theta, dl, UF, ef, B)
    c = parts[1]
    dg = parts[2]
    h = parts[3]
    A = parts[4]
    Lg = parts[5]
    w = parts[6]
    beta = parts[7]
    a = parts[8]
    way = few_to_model(q, mu, fe, form, a, h, A, Lg, effects)
    x = way[1]
    model = density(x, data)
    lp = model[1]
    gx = model[2]
    volume = few_log_volume(ls, form, dg, Lg, cL)
    f = lp + volume
    cot = few_cotangents(gx, mu, s, fe, form, dl, UF, B, c, dg, h, A, Lg, w, beta, a, way[2], way[3], way[4], way[5],
                         way[6], way[7], effects)
    pulled = pullback(q, cot[2], cot[3], 0.0, data)
    CF = few_feature_cotangents(cot[5], DF)
    feature_pulled = feature_pullback(q, CF, data)
    gq = online_chart_gradient(gx, cot[1], pulled .+ feature_pulled, cot[4], effects, shared)
    g = online_frame_gradient(gq, cL, shared)
end

# The frame position `r` of model point `x` under the chart, and its chart position `q` (the shared values not whitened).
# With compact centres the features are read at the control's slots, in `DF`.
for (name, slots) in ((:few_inverse_point, ()), (:few_inverse_compact, (:DF,)))
    @eval @kernel $name(x, dl, UF, e, B, DF, cm, cL, effects, shared, form, data, prior, features) = begin
        theta = online_theta(x, shared)
        pr = prior(x, data)
        mu = pr[1]
        ls = pr[2]
        sf = few_scales(ls, form)
        F = features(x, $(slots...), data)
        ef = few_feature_location(e, DF, F)
        parts = few_parts(sf[1], theta, dl, UF, ef, B)
        q = few_from_model(x, mu, sf[2], form, parts[8], parts[2], parts[4], parts[5], effects)
        r = few_whiten(q, cm, cL, shared)
    end
end

# What the refits below do before and after the effects' fit `fit`: the rows with the shared values' predictors, then the
# chart's numbers and the shared values' Gaussian.
const REFIT_ROWS = quote
    pr = prior_rows(X, data)
    MU = pr[1]
    LS = pr[2]
    packed = few_pack(X, GX, MU, LS, effects, shared, form)
    T = packed[4]
    P = few_projection(T, GX, shared, packed[2], packed[3], w)
    predictors = few_design(T, P)
    F = feature_rows(X, data)
end
const REFIT_CHART = quote
    dl = fit[1]
    UF = fit[2]
    e = fit[3]
    B = few_slopes(fit[4], P)
    ec = fit[5]
    DF = fit[6]
    rows = few_rows_cotangents(X, GX, MU, LS, T, F, dl, UF, e, B, DF, effects, shared, form)
    pulled = pullback_rows(X, rows[1], rows[2], rows[4], data)
    feature_pulled = feature_pullback_rows(X, rows[5], data)
    Gt = few_shared_gradient(GX, pulled .+ feature_pulled, rows[3], shared)
    gauss = few_shared_fit(T, Gt, w, sigma)
    m = gauss[1]
    Lp = gauss[2]
end

# The chart fitted on the rows `X` (model points), `GX` (the model's gradients) with weights `w`:
# the effects' part by `few_effects_fit` with the range finder's random matrix `omega`, as many directions as the old
# chart `oUF` has, then the shared values' Gaussian from their gradients in that chart.
@eval @kernel few_refit_point(X, GX, w, omega, oUF, effects, shared, form, data, prior_rows, pullback_rows,
                              feature_rows, feature_pullback_rows) = begin
    $(REFIT_ROWS.args...)
    # the rows' support for the shared values' slopes and Gaussian, besides 1 + F + K regressors an effect
    sigma = online_support(w, size(predictors, 2), 1.0 + div(size(F, 2), max(size(packed[1], 2), 1)) + size(oUF, 2))
    ridge = online_ridge(sigma)
    fit = few_effects_fit_features(packed[1], packed[2], packed[3], predictors, F, w, omega, size(oUF, 2), ridge)
    $(REFIT_CHART.args...)
end

# The refit for a target whose cells offer centre candidates: few_refit_point's, the effects' fit picking each cell's
# candidates (few_effects_fit_candidates) on the rows' chains `chains` (0 for none). `declared` and `slots` are the
# target's and the family's, and the model's `candidate_cells` gives each effect's cell (few_centre_pick), from the
# cells' lengths under `data`.
# The support uses the same per-cell slot count as the first-fit threshold.
@eval @kernel few_refit_candidates_point(X, GX, w, chains, omega, oUF, declared, slots, readable, effects, shared,
                                         form, data, prior_rows, pullback_rows, feature_rows,
                                         feature_pullback_rows, candidate_cells) = begin
    layout = candidate_cells(X, data)
    cells = layout[1]
    counts = layout[2]
    $(REFIT_ROWS.args...)
    sigma = online_support(w, size(predictors, 2), 1.0 + readable + size(oUF, 2))
    ridge = online_ridge(sigma)
    fit = few_effects_fit_candidates(packed[1], packed[2], packed[3], predictors, F, w, chains, cells, counts, declared, slots,
                                     omega, size(oUF, 2), ridge)
    picks = fit[7]
    $(REFIT_CHART.args...)
end

const FEW_REFIT_OUTPUTS = (:dl, :UF, :e, :B, :m, :Lp, :ec, :DF)

const FEW_CANDIDATE_OUTPUTS = (FEW_REFIT_OUTPUTS..., :picks)

# `terms`: the feature columns an effect has in the rows, 1 (its location) in a compact chart (`few_row_terms`).
function few_refit_hints(N, J, K, p, d, nf = 0, terms = nf)
    NJ, Np, e = zeros(N, J), zeros(N, p), zeros(J)
    r = few_predictors(J, p)
    (; pr = (NJ, NJ, zeros(N)), packed = (NJ, NJ, NJ, Np), T = Np, F = zeros(N, J * terms), sigma = 0.0, ridge = 0.0,
       P = zeros(p, few_wide(p) ? r : 0), predictors = few_wide(p) ? zeros(N, r) : Np,
       fit = (e, zeros(J, K), e, zeros(J, r), zeros(K), zeros(J, nf)), B = zeros(few_slope_rows(J, p), r),
       rows = (NJ, NJ, Np, zeros(N), zeros(N, J * terms)), pulled = zeros(N, d), feature_pulled = zeros(N, d),
       Gt = Np, gauss = (zeros(p), zeros(p, few_factor_columns(p))))
end

const FEW_FRAME_OUTPUTS = (:f, :g, :x, :lp, :gx)

# One point's feature values `F` as the `features` kernel gives them, an effect a row and a feature a column. A target
# without centre features has the empty kernel (few_family.jl's `few_empty_features`, or a model's width-0 kernel in
# online_rkppl.jl), whose value is 0 x 0, and a prepared method keeps every intermediate at its exemplar's axes.
few_feature_values_hint(J, nf) = nf == 0 ? zeros(0, 0) : zeros(J, nf)

function few_frame_hints(J, K, p, d, nf = 0)
    v, e = zeros(d), zeros(J)
    (; q = v, theta = zeros(p), pr = (e, e, 0.0), sf = (e, e), F = few_feature_values_hint(J, nf), ef = e,
       CF = zeros(J, nf),
       parts = (e, e, e, zeros(J, K), zeros(K, K), e, zeros(K), e), way = (v, e, zeros(K), zeros(K), zeros(K), e, e),
       x = v, model = (0.0, v), volume = 0.0, cot = (e, e, e, zeros(p), e), pulled = v, feature_pulled = v, gq = v, g = v)
end

function few_inverse_hints(J, K, p, d, nf = 0)
    v, e = zeros(d), zeros(J)
    (; theta = zeros(p), pr = (e, e, 0.0), sf = (e, e), F = few_feature_values_hint(J, nf), ef = e,
       parts = (e, e, e, zeros(J, K), zeros(K, K), e, zeros(K), e), q = v, r = v)
end

"""
    FewMethods

The few-directions chart's methods, prepared for one target and K directions: `frame` (the sampler's density and
gradient in the chart's frame) and `inverse` (the frame position of a model point).
"""
struct FewMethods{F,V,R,PF,PV,PR,D}
    frame::F
    inverse::V
    refit::R
    frame_prepared::PF
    inverse_prepared::PV
    refit_prepared::PR
    J::Int
    K::Int
    p::Int
    d::Int
    rows::Int
    data::D
    levels::Int
    candidates::Bool
end

"""
    FewChart(dl, UF, e, B, m, Lp, DF = zeros(length(e), 0))

A few-directions chart: the effects' curvature `diag(dl) + UF UF'`, their natural term
`e + B theta + sum(DF .* features; dims = 2)`, and the shared values' Gaussian `N(m, Lp Lp')`.
"""
struct FewChart
    dl::Vector{Float64}
    UF::Matrix{Float64}
    e::Vector{Float64}
    B::Matrix{Float64}
    m::Vector{Float64}
    Lp::Matrix{Float64}
    DF::Matrix{Float64}
end
FewChart(dl, UF, e, B, m, Lp) = FewChart(dl, UF, e, B, m, Lp, zeros(length(e), 0))

# The frame and the refit are also used independently by native entries.
# In L levels, each level has its own block of `directions` columns in UF.
function few_method_inputs(@nospecialize(t::Target), directions, bindings = online_bindings(t); slots = 8)
    J, p, d = length(t.effects), length(t.shared), dimension(t)
    L = PreWarmupHMC.centre_level_count(t)
    K = L * Int(directions)
    nf = PreWarmupHMC.control_width(t, slots)
    compact = PreWarmupHMC.compact_centres(t)
    b = compact ? few_stream_bindings(bindings, PreWarmupHMC.centre_width(t)) : bindings
    # Empty feature operations are already closed kernels, so existing
    # no-feature methods still emit with their original model bindings.
    !compact && nf == 0 && (b = merge(b, few_feature_kernels(t, (;), true)))
    frame_features = few_frame_features(compact && nf > 0 ? bindings : b, compact && nf == 0)
    pool = compact && nf > 0 ? PreWarmupHMC.centre_width(t) : 0     # the columns the frame picks a compact chart's from
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    candidates = !isempty(PreWarmupHMC.centre_candidate_names(t))
    (; J, p, d, K, L, nf, b, frame_features, pool, effects, shared, form, candidates, compact,
       levels = L == 1 ? (1:J,) : t.centres.levels)
end

function few_method_chart(q)
    (; J, p, K, nf) = q
    init = few_chart_level_sizes(J, p, 0, nf, 0, 1)[1]
    c = few_control_unpack_features(init, J, 0, p, nf)
    (; dl = c[1], UF = zeros(J, K), e = c[3], B = c[4], DF = c[7], cm = c[5], cL = c[6])
end

# The features the frame calls: the model's own, also in a compact chart, whose slots the frame itself picks. A compact
# chart without slots (`empty`) reads none.
few_frame_features(model, empty) = empty ?
    (; features = PureKernel(few_empty_features; have = (:q, :data), want = :out),
       feature_pullback = PureKernel(few_empty_feature_pullback; have = (:q, :C, :data), want = :out)) :
    (; model.features, model.feature_pullback)

function few_frame_method(q, data, chart = few_method_chart(q))
    (; J, p, d, K, L, nf, b, frame_features, pool, effects, shared, form) = q
    kernel = L == 1 && !q.compact ? few_frame_point : few_level_kernels(L, pool > 0).frame
    hints = L == 1 && !q.compact ? few_frame_hints(J, K, p, d, nf) : few_level_frame_hints(L, J, K, p, d, nf, pool)
    # the model's single-point functions in place: the frame runs at every leapfrog step
    compile_state_transition(kernel, online_evaluate!,
        (; r = zeros(d), chart..., effects, shared, form, data);
        bindings = (; prior = native_into(:prior, b.prior), density = native_into(:density, b.density),
                      pullback = native_into(:pullback, b.pullback),
                      features = native_into(:features, frame_features.features),
                      feature_pullback = native_into(:feature_pullback, frame_features.feature_pullback)),
        hints, outputs = FEW_FRAME_OUTPUTS)
end

# Construct the refit independently of the frame. Only a pool of candidates needs chain IDs
# for held-out scoring. The declared terms occupy the first slots in each cell.
function few_refit_method(@nospecialize(t::Target), q, N, data, slots)
    (; J, p, d, K, L, nf, b, effects, shared, form, candidates) = q
    rows = (; prior_rows = b.prior_rows, pullback_rows = b.pullback_rows,
             feature_rows = b.feature_rows, feature_pullback_rows = b.feature_pullback_rows)
    inputs = (; X = zeros(N, d), GX = zeros(N, d), w = ones(N))
    candidates && (inputs = merge(inputs, (; chains = zeros(N))))
    L == 1 && (inputs = merge(inputs, (; omega = zeros(J, min(K + 8, J)))))
    if L == 1 && !q.compact
        kernel = candidates ? few_refit_candidates_point : few_refit_point
        hints = few_refit_hints(N, J, K, p, d, nf)
    else
        # Each level reads its effects from chart_levels and draws its own random matrix.
        kernels = few_level_kernels(L, q.compact)
        kernel = candidates ? kernels.refit_candidates : kernels.refit
        hints = few_level_refit_hints(L, N, J, K, p, d, nf, q.levels, q.compact)
        L > 1 && (rows = merge(rows, (; chart_levels = b.chart_levels)))
        if q.compact
            rows = merge(rows, (; candidate_fit = b.candidate_fit))
            inputs = merge(inputs, (; pool_width = PreWarmupHMC.centre_width(t)))
        end
    end
    inputs = merge(inputs, (; oUF = zeros(J, K)))
    if candidates
        hints = few_candidate_hints(t, hints, J, slots, L == 1 && !q.compact ? 0 : L)
        inputs = merge(inputs, (; declared = PreWarmupHMC.centre_declared(t), slots = Int(slots),
                                  readable = PreWarmupHMC.centre_read(t, Int(slots))))
        rows = merge(rows, (; candidate_cells = b.candidate_cells))
    end
    outputs = candidates ? FEW_CANDIDATE_OUTPUTS : FEW_REFIT_OUTPUTS
    compile_state_transition(kernel, online_evaluate!, (; inputs..., effects, shared, form, data);
                             bindings = rows, hints, outputs)
end

function few_methods(@nospecialize(t::Target); directions::Integer = 8, rows::Integer = 64,
                     data::NamedTuple = NamedTuple(), prepare::Bool = true, bindings = online_bindings(t),
                     slots::Integer = 8)
    q = few_method_inputs(t, directions, bindings; slots)
    (; J, p, d, K, nf, b, effects, shared, form) = q
    chart = few_method_chart(q)
    frame = few_frame_method(q, data, chart)
    inverse = compile_state_transition(q.compact ? few_inverse_compact : few_inverse_point, online_evaluate!,
        (; x = zeros(d), chart..., effects, shared, form, data);
        bindings = (; prior = b.prior, features = b.features), hints = few_inverse_hints(J, K, p, d, nf), outputs = (:r, :q))
    N = Int(rows)
    refit = few_refit_method(t, q, N, data, slots)
    prepared(m) = prepare ? prepare_with_data(m) : nothing
    FewMethods(frame, inverse, refit, prepared(frame), prepared(inverse), prepared(refit), J, K, p, d, N, data, q.L,
               q.candidates)
end

function few_candidate_hints(t, hints, J, slots, accumulators)
    counts = zeros(length(PreWarmupHMC.centre_sites(t)))
    picks = zeros(length(counts) * min(slots, length(PreWarmupHMC.centre_candidate_names(t))))
    extra = Pair{Symbol,Any}[]
    for l in 0:accumulators-1
        key = Symbol(:acc_, l)
        push!(extra, key => (getproperty(hints, key)..., picks))
    end
    merge(hints, (; layout = (zeros(J), counts), cells = zeros(J), counts, picks,
                    fit = (hints.fit..., picks), extra...))
end

function few_refit_result(prepared, levels, candidates, X, GX, w, chains, omega, data)
    inputs = (; X, GX, w, data)
    levels == 1 && (inputs = merge(inputs, (; omega)))
    candidates && (inputs = merge(inputs, (; chains)))
    transition!(prepared; inputs...)
end

# The range finder's random matrix is an input: `omega`. `chains` is each row's chain (0 for none), which a target's
# centre candidates are picked on.
function few_refit(m::FewMethods, X::AbstractMatrix, GX::AbstractMatrix, w::AbstractVector, omega::AbstractMatrix;
                   data::NamedTuple = m.data, chains::AbstractVector = zeros(size(X, 1)))
    size(X, 1) == m.rows || throw(ArgumentError("the method is prepared for $(m.rows) rows, got $(size(X, 1))"))
    out = few_refit_result(m.refit_prepared, m.levels, m.candidates, collect(Float64, X), collect(Float64, GX),
                           collect(Float64, w), collect(Float64, chains), collect(Float64, omega), data)
    FewChart(copy(out.dl), copy(out.UF), copy(out.e), copy(out.B), copy(out.m), copy(out.Lp), copy(out.DF)), copy(out.ec)
end

function few_frame(m::FewMethods, c::FewChart, r::AbstractVector; data::NamedTuple = m.data)
    few_frame_values(m.frame_prepared, c, r, data)
end

function few_frame_values(prepared, c::FewChart, r, data)
    out = transition!(prepared; r = collect(Float64, r), dl = c.dl, UF = c.UF, e = c.e, B = c.B, DF = c.DF, cm = c.m,
                      cL = c.Lp, data)
    (; f = out.f, g = copy(out.g), x = copy(out.x), lp = out.lp, gx = copy(out.gx))
end

function few_inverse(m::FewMethods, c::FewChart, x::AbstractVector; data::NamedTuple = m.data)
    out = transition!(m.inverse_prepared; x = collect(Float64, x), dl = c.dl, UF = c.UF, e = c.e, B = c.B, DF = c.DF, cm = c.m,
                      cL = c.Lp, data)
    copy(out.r)
end
