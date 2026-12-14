# The pieces of the warm-up that learns its chart (src/online/) as ReactiveKernelMethods methods, on fixed shapes,
# with everything but the model written so that it can be emitted: the sampler's density in the chart's frame with
# its gradient (the target of the NUTS transition), the refit of the chart from a window of draws, and the step size's
# two pieces (a segment's arrival edge, window weights and gain step; the final dual averaging).
#
# The model enters through three functions bound to a method, as in the lane step: `density(x, data) -> (lp, gx)`, and
# the cells' prior and its pullback (`prior(q, data)`, `pullback(q, cmu, cls, clambda, data)`). In the refit they are
# called once for all rows of the window: `prior_rows(X, data) -> (MU, LS, LAMBDA)` (one row per draw) and
# `pullback_rows(X, CMU, CLS, CLAMBDA, data) -> OUT`, where `data` is an opaque runtime NamedTuple (`NamedTuple()` for
# a data-free target). In JAX they come from the model's emitted module (`jax_source(built, plan; values)`:
# `log_density`, and `constrain` with `jax.vjp` for the pullback).
#
# The arithmetic is that of src/online/, written out on fixed shapes: loops over effects, rows and grid points with
# scalar writes, a small linear solve by Gaussian elimination with partial pivoting, a symmetric eigendecomposition by
# cyclic Jacobi rotations, a Cholesky factor and triangular solves. Every matrix is p x p or (p + 1) x (p + 1) for p
# shared parameters, or has one row per draw of the window.
#
# All of it also emits to ReactiveKernels' portable C++ (and from there to C) when the model is bound as RK graphs
# (bench/online_cpp_check.jl). For that the helpers read and write single elements: no slices of a matrix, and no
# `sort`, `clamp` or integer powers, which that emission does not translate.

using PreWarmupHMC: Chart, ONLINE_GRID, FULL_STEP
using PreWarmupHMC: online_implied, online_own_next, online_chart_steps
using LinearAlgebra: I

# ---------------------------------------------------------------- small dense linear algebra, written out

# A \ c by Gaussian elimination with partial pivoting (LAPACK's getf2 and getrs for a small matrix); NaN where a pivot
# is zero.
@traceable function online_solve(A, c)
    m = length(c)
    M = copy(A)
    b = copy(c)
    for k in 1:m
        best = k
        for i in k+1:m
            if abs(M[i, k]) > abs(M[best, k])
                best = i
            end
        end
        for l in 1:m
            tmp = M[k, l]
            M[k, l] = M[best, l]
            M[best, l] = tmp
        end
        tmp = b[k]
        b[k] = b[best]
        b[best] = tmp
        for i in k+1:m
            factor = M[i, k] / M[k, k]
            for l in k+1:m
                M[i, l] = M[i, l] - factor * M[k, l]
            end
            b[i] = b[i] - factor * b[k]
        end
    end
    x = zeros(m)
    for kk in 1:m
        k = m + 1 - kk
        s = b[k]
        for l in k+1:m
            s = s - M[k, l] * x[l]
        end
        x[k] = s / M[k, k]
    end
    x
end

# Eigenvalues and eigenvectors (columns) of a symmetric matrix by cyclic Jacobi rotations, until every off-diagonal
# entry is below 1e-15 of the largest diagonal one or 60 sweeps have run.
@traceable function online_eigen(S)
    n = size(S, 1)
    A = zeros(n, n)
    V = zeros(n, n)
    for i in 1:n
        for j in 1:n
            A[i, j] = 0.5 * (S[i, j] + S[j, i])
        end
        V[i, i] = 1.0
    end
    sweeps = 0
    off = 1.0
    scale = 0.0
    for i in 1:n
        scale = max(scale, abs(A[i, i]))
    end
    while (sweeps < 60) & (off > 0.0)
        off = 0.0
        for p in 1:n-1
            for q in p+1:n
                apq = A[p, q]
                if abs(apq) > 1e-15 * scale
                    off = max(off, abs(apq))
                    theta = (A[q, q] - A[p, p]) / (2 * apq)
                    t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + sqrt(theta * theta + 1))
                    c = 1 / sqrt(t * t + 1)
                    s = t * c
                    for k in 1:n
                        akp = A[k, p]
                        akq = A[k, q]
                        A[k, p] = c * akp - s * akq
                        A[k, q] = s * akp + c * akq
                    end
                    for k in 1:n
                        apk = A[p, k]
                        aqk = A[q, k]
                        A[p, k] = c * apk - s * aqk
                        A[q, k] = s * apk + c * aqk
                    end
                    for k in 1:n
                        vkp = V[k, p]
                        vkq = V[k, q]
                        V[k, p] = c * vkp - s * vkq
                        V[k, q] = s * vkp + c * vkq
                    end
                end
            end
        end
        sweeps += 1
    end
    ev = zeros(n)
    for i in 1:n
        ev[i] = A[i, i]
    end
    (ev, V)
end

# The lower Cholesky factor, NaN where the matrix is not positive definite.
@traceable function online_cholesky(S)
    n = size(S, 1)
    L = zeros(n, n)
    for j in 1:n
        s = S[j, j]
        for k in 1:j-1
            s = s - L[j, k] * L[j, k]
        end
        L[j, j] = s > 0 ? sqrt(s) : NaN
        for i in j+1:n
            t = S[i, j]
            for k in 1:j-1
                t = t - L[i, k] * L[j, k]
            end
            L[i, j] = t / L[j, j]
        end
    end
    L
end

# L \ b for lower triangular L.
@traceable function online_forward(L, b)
    n = length(b)
    x = zeros(n)
    for i in 1:n
        s = b[i]
        for k in 1:i-1
            s = s - L[i, k] * x[k]
        end
        x[i] = s / L[i, i]
    end
    x
end

# L' \ b for lower triangular L.
@traceable function online_backward(L, b)
    n = length(b)
    x = zeros(n)
    for ii in 1:n
        i = n + 1 - ii
        s = b[i]
        for k in i+1:n
            s = s - L[k, i] * x[k]
        end
        x[i] = s / L[i, i]
    end
    x
end

# ---------------------------------------------------------------- the chart on fixed shapes (src/online/chart.jl)

# Per effect the pseudo-observation's precision `r` and location `loc`, and the effect's Gaussian (mean `a`, variance
# `v`) given the shared values `theta`.
@traceable function online_parts(mu, ls, lambda, theta, cd, cbeta, crho)
    J = length(mu)
    r, loc, a, v = zeros(J), zeros(J), zeros(J), zeros(J)
    for j in 1:J
        precision = exp(-2 * ls[j])
        r[j] = exp(-2 * (crho[j] + lambda))
        v[j] = 1 / (precision + r[j])
        s = cd[j]
        for k in 1:length(theta)
            s = s + cbeta[j, k] * theta[k]
        end
        loc[j] = s
        a[j] = v[j] * (mu[j] * precision + r[j] * loc[j])
    end
    (r, loc, a, v)
end

# The chart position of frame position `r`: the shared values unwhitened by `N(cm, cL cL')`.
@traceable function online_unwhiten(r, cm, cL, shared)
    q = copy(r)
    p = length(shared)
    for k in 1:p
        s = cm[k]
        for l in 1:k
            s = s + cL[k, l] * r[shared[l]]
        end
        q[shared[k]] = s
    end
    q
end

@traceable function online_theta(q, shared)
    p = length(shared)
    theta = zeros(p)
    for k in 1:p
        theta[k] = q[shared[k]]
    end
    theta
end

# The model point of chart position `q`.
@traceable function online_to_model(q, mu, ls, a, v, effects, form)
    x = copy(q)
    for j in 1:length(effects)
        i = effects[j]
        centered = a[j] + sqrt(v[j]) * q[i]
        x[i] = form[j] * mu[j] + (centered - mu[j]) * exp((form[j] - 1) * ls[j])
    end
    x
end

@traceable function online_log_volume(ls, v, form)
    total = 0.0
    for j in 1:length(v)
        total = total + (form[j] - 1) * ls[j] + 0.5 * log(v[j])
    end
    total
end

# What the chart position's gradient needs before the prior's pullback: per effect the gradient in its coordinate, the
# cotangents of the prior's location and log scale and of the log noise scale, and the part through the location's
# dependence on the shared values (src/online/chart.jl, `chart_gradient`).
@traceable function online_cotangents(q, gx, mu, ls, r, loc, a, v, cbeta, effects, form)
    J = length(effects)
    p = size(cbeta, 2)
    geff, cmu, cls = zeros(J), zeros(J), zeros(J)
    clambda = 0.0
    through_beta = zeros(p)
    for j in 1:J
        i = effects[j]
        precision = exp(-2 * ls[j])
        unscale = exp((form[j] - 1) * ls[j])
        s = sqrt(v[j])
        w = q[i]
        centered = a[j] + s * w
        g = gx[i] * unscale
        geff[j] = g * s
        cmu[j] = gx[i] * (form[j] - unscale) + g * v[j] * precision
        cls[j] = gx[i] * (centered - mu[j]) * (form[j] - 1) * unscale +
                 g * precision * v[j] * (2 * (a[j] - mu[j]) + s * w) +
                 (form[j] - 1) + precision * v[j]
        clambda = clambda + g * v[j] * r[j] * (2 * (a[j] - loc[j]) + s * w) + v[j] * r[j]
        for k in 1:p
            through_beta[k] = through_beta[k] + g * v[j] * r[j] * cbeta[j, k]
        end
    end
    (geff, cmu, cls, clambda, through_beta)
end

# The gradient at the chart position, and in the frame.
@traceable function online_chart_gradient(gx, geff, pulled, through_beta, effects, shared)
    gq = copy(gx)
    for j in 1:length(effects)
        gq[effects[j]] = geff[j]
    end
    for k in 1:length(shared)
        i = shared[k]
        gq[i] = gx[i] + pulled[i] + through_beta[k]
    end
    gq
end

@traceable function online_frame_gradient(gq, cL, shared)
    g = copy(gq)
    p = length(shared)
    for k in 1:p
        s = 0.0
        for l in k:p
            s = s + cL[l, k] * gq[shared[l]]
        end
        g[shared[k]] = s
    end
    g
end

# ---------------------------------------------------------------- the refit on fixed shapes (src/online/refit.jl)

# Per draw (rows) each effect in centered form and the likelihood's slope in it, and the shared values. Each is a
# comprehension over rows (and effects) of the same expression, so every entry is the same number and emitted code
# computes the rows together.
@traceable function online_effect_inputs(X, GX, MU, LS, effects, shared, form)
    N = size(X, 1)
    J = length(effects)
    p = length(shared)
    xc = [MU[b, j] + (X[b, effects[j]] - form[j] * MU[b, j]) * exp((1 - form[j]) * LS[b, j]) for b in 1:N, j in 1:J]
    glik = [GX[b, effects[j]] * exp((form[j] - 1) * LS[b, j]) + (xc[b, j] - MU[b, j]) * exp(-2 * LS[b, j])
            for b in 1:N, j in 1:J]
    theta = [X[b, shared[k]] for b in 1:N, k in 1:p]
    (xc, glik, theta)
end

# The regressors [1, (theta - centre) / scale] with the weighted centre and spread of the shared values. The sums over
# the rows are array reductions, so they round in another order than a loop over the rows.
@traceable function online_regressors(theta, w)
    N = size(theta, 1)
    p = size(theta, 2)
    W = sum(w)
    centre = zeros(p)
    scale = zeros(p)
    Xr = ones(N, p + 1)
    for k in 1:p
        c = sum(w .* theta[:, k]) / W
        s = sqrt(sum(w .* (theta[:, k] .- c) .^ 2) / W)
        s = s > 0 ? s : 1.0
        centre[k] = c
        scale[k] = s
        Xr[:, k+1] = (theta[:, k] .- c) ./ s
    end
    (Xr, centre, scale, W)
end

# How much of a chart's dependence on its `p` shared values the rows with weights `w` support, from 0 to 1: their
# number (the rows with a positive weight, which the refit's `min_rows` also counts) less twice the `fixed` regressors
# each effect's fit has besides the shared values' slopes, over twice `p`. So 1 from twice every regressor on (the
# families' former fewest rows), where nothing is shrunk and the fit is 0.1.18's, and 0 at twice `fixed` (their fewest
# rows now). Below 1 the fits shrink the slopes on the shared values by a ridge (`online_ridge`) and the shared
# values' Gaussian toward its diagonal, the off-diagonal entries of its two covariances multiplied by the support.
@traceable function online_support(w, p, fixed)
    m = 0.5 * online_count_positive(w) - fixed
    ifelse(p > 0, min(max(m / max(1.0 * p, 1.0), 0.0), 1.0), 1.0)
end

# The ridge on the standardized slopes for a support `sigma` (`online_support`): `1 / sigma - 1`, which keeps the
# slopes' effective number of parameters near what the rows support; 0 at full support, and 1e12 (slopes 0) at none.
@traceable online_ridge(sigma) = ifelse(sigma > 1e-12, 1.0 / ifelse(sigma > 1e-12, sigma, 1.0) - 1.0, 1e12)

# For effect j: the weighted least-squares coefficients and the loss left (`effect_profile`) at each candidate rho of
# `cands`, one column of `coefs` and one entry of `losses` a candidate. The rows are the window's rows up to the last
# that carries weight (`online_refit_effects` passes them); a row of weight 0 among them adds nothing, so the cost
# follows the filled rows, not the window's size. `Sg` to `Sxx` hold each row's weighted sums for effect j and `prec`
# its exp(-2 ls), which no candidate changes. Each row's terms are those of `effect_profile`, but a candidate's sums
# over rows are array reductions: its terms as vectors over the rows, a matrix product for the right-hand side and one
# for the normal matrix. So a candidate costs a few array operations, not a loop over the rows, and the sums round in
# another order than `effect_profile`'s (whose normal matrix is symmetric by construction; here the two triangles can
# differ in the last bit).
@traceable function online_profile(cands, Sg, Sx, Sgg, Sgx, Sxx, prec, lv, wv, live, Xv, W, lam)
    m = size(Xv, 2)
    n = length(cands)
    losses = zeros(n)
    coefs = zeros(m, n)
    for c in 1:n
        r = exp.(-2 .* (cands[c] .+ lv))
        wt = ifelse.(live, (1 ./ (prec .+ r)) .* r .^ 2, 0.0)
        total = sum(ifelse.(live, wt .* (Sgg ./ r .^ 2 .+ 2 .* Sgx ./ r .+ Sxx), 0.0))
        cy = ifelse.(live, wt .* (Sg ./ r .+ Sx), 0.0)
        cc = transpose(Xv) * cy
        A0 = transpose(Xv .* (wt .* wv)) * Xv
        # the ridge `lam` on the slopes (the regressors are standardized), in the units of the rows' weight
        tw = sum(wt .* wv)
        A = [A0[k, l] + ifelse((k == l) & (k > 1) & (lam > 0.0), lam * tw, 0.0) for k in 1:m, l in 1:m]
        coef = online_solve(A, cc)
        fitted = 0.0
        for k in 1:m
            fitted = fitted + cc[k] * coef[k]
        end
        losses[c] = (total - fitted) / W
        for k in 1:m
            coefs[k, c] = coef[k]
        end
    end
    (losses, coefs)
end

# The effects' part of the chart (`refit_effects`): per effect the zoom search for rho on the 33 points of `grid`, each
# level's candidates fitted by `online_profile` over the filled rows, the slopes on the shared values with the ridge
# `lam` (`online_ridge`; 0 on as many rows as `refit_effects` takes).
@traceable function online_refit_effects(xc, glik, LS, lambda, theta, w, grid, levels, lam)
    N = size(xc, 1)
    J = size(xc, 2)
    p = size(theta, 2)
    n = length(grid)
    regress = online_regressors(theta, w)
    Xr = regress[1]
    centre = regress[2]
    scale = regress[3]
    W = regress[4]
    # the rows up to the last that carries weight (the window has at least one row)
    on = w .> 0
    nf = maximum(ifelse.(on, 1:N, 0))
    rows = 1:min(nf, N)
    Xv = Xr[rows, :]
    wv = w[rows]
    lv = lambda[rows]
    live = wv .> 0
    d = zeros(J)
    beta = zeros(J, p)
    rho = zeros(J)
    loss = zeros(J)
    for j in 1:J
        g = glik[rows, j]
        x = xc[rows, j]
        ls = LS[rows, j]
        prec = ifelse.(live, exp.(-2 .* ls), 0.0)
        # over the whole window, whose rows past `rows` carry no weight: never empty
        e = LS[:, j] .- lambda
        lo = minimum(ifelse.(on, e, Inf)) - 6.0
        hi = maximum(ifelse.(on, e, -Inf)) + 6.0
        best = 0.5 * (lo + hi)
        Sg = wv .* g
        Sx = wv .* x
        Sgg = wv .* g .^ 2
        Sgx = wv .* g .* x
        Sxx = wv .* x .^ 2
        for level in 1:levels
            cands = lo .+ (hi - lo) .* grid
            losses = online_profile(cands, Sg, Sx, Sgg, Sgx, Sxx, prec, lv, wv, live, Xv, W, lam)[1]
            low = Inf
            at = 1
            for i in 1:n
                l = losses[i]
                l = isfinite(l) ? l : Inf
                if l < low
                    low = l
                    at = i
                end
            end
            best = lo + (hi - lo) * grid[at]
            new_lo = lo + (hi - lo) * grid[max(at - 1, 1)]
            new_hi = lo + (hi - lo) * grid[min(at + 1, n)]
            lo = new_lo
            hi = new_hi
        end
        fitted = online_profile([best], Sg, Sx, Sgg, Sgx, Sxx, prec, lv, wv, live, Xv, W, lam)
        coef = fitted[2][:, 1]
        loss[j] = fitted[1][1]
        s = coef[1]
        for k in 1:p
            beta[j, k] = coef[k+1] / scale[k]
            s = s - beta[j, k] * centre[k]
        end
        d[j] = s
        rho[j] = best
    end
    (d, beta, rho, loss)
end

# An effect whose fit is not finite keeps its old numbers.
@traceable function online_keep(d, beta, rho, loss, od, obeta, orho)
    J = length(d)
    p = size(beta, 2)
    nd, nbeta, nrho = copy(d), copy(beta), copy(rho)
    kept = 0
    for j in 1:J
        ok = isfinite(loss[j]) & isfinite(d[j]) & isfinite(rho[j])
        for k in 1:p
            ok = ok & isfinite(beta[j, k])
        end
        if !ok
            nd[j] = od[j]
            nrho[j] = orho[j]
            for k in 1:p
                nbeta[j, k] = obeta[j, k]
            end
            kept = kept + 1
        end
    end
    (nd, nbeta, nrho, kept)
end

# Row `b`'s cotangent of the log noise scale: `online_cotangents`' sum over the effects, in its order. `G` is the
# likelihood's slope in each effect's chart coordinate before its scale (`g`), `QE` the coordinates.
@traceable function online_clambda_row(G, RP, LOC, A, V, QE, b)
    total = 0.0
    for j in 1:size(G, 2)
        total = total + G[b, j] * V[b, j] * RP[b, j] * (2 * (A[b, j] - LOC[b, j]) + sqrt(V[b, j]) * QE[b, j]) +
                V[b, j] * RP[b, j]
    end
    total
end

# Row `b`'s part through the location's dependence on shared value `k`: `online_cotangents`' sum over the effects, in
# its order.
@traceable function online_through_row(G, RP, V, cbeta, b, k)
    total = 0.0
    for j in 1:size(G, 2)
        total = total + G[b, j] * V[b, j] * RP[b, j] * cbeta[j, k]
    end
    total
end

# Every row's chart position under the new effects' chart and what its gradient needs before the prior's pullback
# (`chart_point` per draw): the effects' coordinates `QE`, their gradients `GE`, the cotangents, and the part through
# the location's dependence on the shared values. Each is a comprehension over rows (and effects) of the expressions of
# `online_parts` and `online_cotangents`, so every entry is the same number, sums over the effects included, and
# emitted code computes the rows together.
@traceable function online_rows_cotangents(X, GX, MU, LS, lambda, theta, cd, cbeta, crho, effects, form)
    N = size(X, 1)
    J = length(effects)
    p = size(theta, 2)
    parts = online_parts_rows(MU, LS, lambda, theta, cd, cbeta, crho)
    RP = parts[1]
    LOC = parts[2]
    A = parts[3]
    V = parts[4]
    QE = [(MU[b, j] + (X[b, effects[j]] - form[j] * MU[b, j]) * exp((1 - form[j]) * LS[b, j]) - A[b, j]) / sqrt(V[b, j])
          for b in 1:N, j in 1:J]
    G = [GX[b, effects[j]] * exp((form[j] - 1) * LS[b, j]) for b in 1:N, j in 1:J]
    GE = [G[b, j] * sqrt(V[b, j]) for b in 1:N, j in 1:J]
    CMU = [GX[b, effects[j]] * (form[j] - exp((form[j] - 1) * LS[b, j])) + G[b, j] * V[b, j] * exp(-2 * LS[b, j])
           for b in 1:N, j in 1:J]
    CLS = [GX[b, effects[j]] * (A[b, j] + sqrt(V[b, j]) * QE[b, j] - MU[b, j]) * (form[j] - 1) *
           exp((form[j] - 1) * LS[b, j]) +
           G[b, j] * exp(-2 * LS[b, j]) * V[b, j] * (2 * (A[b, j] - MU[b, j]) + sqrt(V[b, j]) * QE[b, j]) +
           (form[j] - 1) + exp(-2 * LS[b, j]) * V[b, j] for b in 1:N, j in 1:J]
    CL = [online_clambda_row(G, RP, LOC, A, V, QE, b) for b in 1:N]
    TB = [online_through_row(G, RP, V, cbeta, b, k) for b in 1:N, k in 1:p]
    (QE, GE, CMU, CLS, CL, TB)
end

# The shared values' gradients at every row, one column a shared value: the model's, the prior's pullback and the
# part through the location (`online_gaussian`'s `gz`).
@traceable function online_gz_rows(GX, PULLED, TB, shared)
    [GX[b, shared[k]] + PULLED[b, shared[k]] + TB[b, k] for b in 1:size(GX, 1), k in 1:length(shared)]
end

# `online_forward(L, c)` for every row `c` of `C` at once, one column of the result a coordinate: the forward
# substitution's operations in `online_forward`'s order, each over all the rows, so every row's result is
# `online_forward`'s to the bit.
@traceable function online_forward_rows(L, C)
    N = size(C, 1)
    n = size(C, 2)
    Z = zeros(N, n)
    for i in 1:n
        s = C[:, i]
        for k in 1:i-1
            s = s .- L[i, k] .* Z[:, k]
        end
        Z[:, i] = s ./ L[i, i]
    end
    Z
end

# Every row's term of the population loss of every shared value, one column a shared value: the row's shared values
# whitened by the new Gaussian (`online_forward_rows`), plus their gradients `GZ` (`online_gz_rows`) lifted by its
# factor, squared. Each row is whitened once for all shared values, so this costs N p² rather than N p³.
@traceable function online_pop_terms(theta, GZ, nm, nL)
    N = size(theta, 1)
    p = size(theta, 2)
    centred = [theta[b, l] - nm[l] for b in 1:N, l in 1:p]
    zeta = online_forward_rows(nL, centred)
    T = zeros(N, p)
    for k in 1:p
        lifted = zeros(N)
        for l in 1:p
            lifted = lifted .+ nL[l, k] .* GZ[:, l]
        end
        T[:, k] = (lifted .+ zeta[:, k]) .^ 2
    end
    T
end

# The shared values' Gaussian by Batch-and-Match's full step on the weighted rows (`bam_full_step`), its Cholesky
# factor (the old Gaussian where it is not finite), and the chart's losses on the rows. Sums over the rows are array
# reductions of the same terms, so they round in another order than `bam_full_step`'s. The rows' gradients, their
# centred values and their whitened values are computed once for all shared values (`online_gz_rows`,
# `online_pop_terms`), each term in the same operations as when it was computed per pair.
@traceable function online_gaussian(theta, GX, PULLED, TB, QE, GE, w, om, oL, shared, lambda_bam, sigma)
    N = size(theta, 1)
    p = size(theta, 2)
    J = size(QE, 2)
    W = sum(w)
    wn = w ./ W
    GZ = online_gz_rows(GX, PULLED, TB, shared)
    zbar = zeros(p)
    gbar = zeros(p)
    for k in 1:p
        zbar[k] = sum(wn .* theta[:, k])
        gbar[k] = sum(wn .* GZ[:, k])
    end
    TC = [theta[b, k] - zbar[k] for b in 1:N, k in 1:p]
    GC = [GZ[b, k] - gbar[k] for b in 1:N, k in 1:p]
    U = zeros(p, p)
    V = zeros(p, p)
    for k in 1:p
        for l in 1:p
            # off the diagonal shrunk by the rows' support `sigma` (`online_support`)
            shrink = ifelse(k == l, 1.0, sigma)
            ckl = shrink * sum(wn .* TC[:, k] .* TC[:, l])
            gkl = shrink * sum(wn .* GC[:, k] .* GC[:, l])
            U[k, l] = lambda_bam * gkl + (lambda_bam / (1 + lambda_bam)) * gbar[k] * gbar[l]
            V[k, l] = ckl + lambda_bam * ckl
        end
    end
    e1 = online_eigen(V)
    ev = e1[1]
    Q = e1[2]
    Vh = zeros(p, p)
    for k in 1:p
        for l in 1:p
            s = 0.0
            for i in 1:p
                s = s + Q[k, i] * sqrt(max(ev[i], 0.0)) * Q[l, i]
            end
            Vh[k, l] = s
        end
    end
    UVh = zeros(p, p)
    for k in 1:p
        for l in 1:p
            s = 0.0
            for i in 1:p
                s = s + U[k, i] * Vh[i, l]
            end
            UVh[k, l] = s
        end
    end
    M = zeros(p, p)
    for k in 1:p
        for l in 1:p
            s = 0.0
            for i in 1:p
                s = s + Vh[k, i] * UVh[i, l]
            end
            M[k, l] = s
        end
    end
    e2 = online_eigen(M)
    ea = e2[1]
    R = e2[2]
    mid = zeros(p, p)
    for k in 1:p
        for l in 1:p
            s = 0.0
            for i in 1:p
                s = s + R[k, i] / (1.0 + sqrt(1.0 + 4.0 * max(ea[i], 0.0))) * R[l, i]
            end
            mid[k, l] = s
        end
    end
    midVh = zeros(p, p)
    for k in 1:p
        for l in 1:p
            s = 0.0
            for i in 1:p
                s = s + mid[k, i] * Vh[i, l]
            end
            midVh[k, l] = s
        end
    end
    S2 = zeros(p, p)
    for k in 1:p
        for l in 1:p
            s = 0.0
            for i in 1:p
                s = s + Vh[k, i] * midVh[i, l]
            end
            S2[k, l] = 2.0 * s
        end
    end
    S = zeros(p, p)
    for k in 1:p
        for l in 1:p
            S[k, l] = 0.5 * (S2[k, l] + S2[l, k])
        end
    end
    m = zeros(p)
    for k in 1:p
        sg = 0.0
        for l in 1:p
            sg = sg + S[k, l] * gbar[l]
        end
        m[k] = zbar[k] / (1 + lambda_bam) + (lambda_bam / (1 + lambda_bam)) * (sg + zbar[k])
    end
    L = online_cholesky(S)
    fine = true
    for k in 1:p
        fine = fine & isfinite(m[k])
        for l in 1:p
            fine = fine & isfinite(L[k, l])
        end
    end
    nm = zeros(p)
    nL = zeros(p, p)
    for k in 1:p
        nm[k] = fine ? m[k] : om[k]
        for l in 1:p
            nL[k, l] = fine ? L[k, l] : oL[k, l]
        end
    end
    effect_loss = zeros(J)
    for j in 1:J
        effect_loss[j] = sum(wn .* (GE[:, j] .+ QE[:, j]) .^ 2)
    end
    terms = online_pop_terms(theta, GZ, nm, nL)
    pop_loss = zeros(p)
    for k in 1:p
        pop_loss[k] = sum(wn .* terms[:, k])
    end
    (nm, nL, effect_loss, pop_loss, !fine)
end

# ---------------------------------------------------------------- a segment's bookkeeping (src/online/stepsize.jl)

# np.quantile(v, 0.75) with its default (linear) interpolation, as numpy's `_lerp` computes it (`numpy_quantile`): NaN
# between -Inf and -Inf, or from -Inf with weight below 1/2. `v` holds one number per chain; they are put in order by
# exchanges of neighbours, with a NaN after every number, as `sort` does.
@traceable function online_upper_quartile(v)
    n = length(v)
    s = copy(v)
    for i in 1:n-1
        for j in 1:n-i
            if (s[j] > s[j+1]) | (isnan(s[j]) & !isnan(s[j+1]))
                tmp = s[j]
                s[j] = s[j+1]
                s[j+1] = tmp
            end
        end
    end
    h = 0.75 * (n - 1)
    lo = 1
    for i in 1:n
        if i - 1 <= h
            lo = i
        end
    end
    hi = min(lo + 1, n)
    frac = h - (lo - 1)
    a = s[lo]
    b = s[hi]
    frac >= 0.5 ? b - (b - a) * (1 - frac) : a + (b - a) * frac
end

# Whether every entry is true.
@traceable function online_all(v)
    out = true
    for i in 1:length(v)
        out = out & v[i]
    end
    out
end

# Statistics.median: the middle number, or the mean of the two middle ones as `x / 2 + y / 2`; NaN if any is NaN. The
# numbers are put in order by exchanges of neighbours.
@traceable function online_median(v)
    n = length(v)
    s = copy(v)
    bad = false
    for i in 1:n
        bad = bad | isnan(s[i])
    end
    for i in 1:n-1
        for j in 1:n-i
            if s[j] > s[j+1]
                tmp = s[j]
                s[j] = s[j+1]
                s[j+1] = tmp
            end
        end
    end
    lo = 0
    for i in 1:n
        if 2 * i <= n
            lo = i
        end
    end
    a = s[max(lo, 1)]
    b = s[lo+1]
    m = 2 * lo == n ? a / 2 + b / 2 : b
    bad ? NaN : m
end

# The last `n` numbers: the oldest dropped and `x` put last when `push` holds.
@traceable function online_ring_push(ring, x, push)
    n = length(ring)
    out = copy(ring)
    if push
        for i in 1:n-1
            out[i] = ring[i+1]
        end
        out[n] = x
    end
    out
end

# The sum of the entries, in order.
@traceable function online_sum(v)
    out = 0.0
    for i in 1:length(v)
        out = out + v[i]
    end
    out
end

# The pooled step size's standard error (`_own_sums` with a fixed metric): the sum over chains that have reported of
# their squared relative influence on the pooled inverse step size, and how many they are.
@traceable function online_step_squares(own_reports, own_steps, inverse_step, step_weight)
    squares = 0.0
    clusters = 0.0
    for c in 1:length(own_reports)
        r = own_reports[c]
        if r > 0.0
            e = (own_steps[c] - r * inverse_step) / (step_weight * inverse_step)
            squares = squares + e * e
            clusters = clusters + 1.0
        end
    end
    (squares, clusters)
end

# Same 32 reductions and bisections as batched-nuts' _lane_median; linear in chains. Only finite values take part:
# a chain whose step size underflowed has an infinite own 1 / step^2, as a chain stuck
# at a non-finite log density does, and with it in the bisection `high` stays infinite, no chain agrees with the median
# and none ever ends its warm-up. Left out, such a chain does not agree with the median and pools nothing.
@traceable function online_lane_median(values, take)
    low = 1.7976931348623157e308
    high = -1.7976931348623157e308
    n = 0.0
    for c in 1:length(values)
        if (take[c] > 0.5) & isfinite(values[c])
            low = min(low, values[c])
            high = max(high, values[c])
            n = n + 1.0
        end
    end
    for k in 1:32
        middle = 0.5 * (low + high)
        below = 0.0
        for c in 1:length(values)
            if (take[c] > 0.5) & isfinite(values[c]) & (values[c] <= middle)
                below = below + 1.0
            end
        end
        if below >= 0.5 * n
            high = middle
        else
            low = middle
        end
    end
    high
end

# Only participating chains must have doubled their transition counts, on each estimate's own clock
# (batched-nuts' `_own_clocks`): the metric's from the start, the step size's from `own_start`.
@traceable function online_behind(completed, own_metric_since, own_step_since, own_start, pooled)
    out = false
    for c in 1:length(completed)
        short = (completed[c] < 2.0 * max(own_metric_since[c], 1.0)) |
                (completed[c] - own_start[c] < 2.0 * max(own_step_since[c] - own_start[c], 1.0))
        out = out | ((pooled[c] > 0.5) & short)
    end
    out
end

# ---------------------------------------------------------------- the two methods

# The sampler's density at frame position `r` under the chart (`cd`, `cbeta`, `crho`, `cm`, `cL`), with its gradient
# `g`; also the model point `x`, the model's log density `lp` and gradient `gx` there (`frame_density!`).
@kernel online_frame_point(r, cd, cbeta, crho, cm, cL, effects, shared, form, data, prior, density, pullback) = begin
    q = online_unwhiten(r, cm, cL, shared)
    theta = online_theta(q, shared)
    pr = prior(q, data)
    mu = pr[1]
    ls = pr[2]
    lambda = pr[3]
    parts = online_parts(mu, ls, lambda, theta, cd, cbeta, crho)
    precision_obs = parts[1]
    loc = parts[2]
    a = parts[3]
    v = parts[4]
    x = online_to_model(q, mu, ls, a, v, effects, form)
    model = density(x, data)
    lp = model[1]
    gx = model[2]
    volume = online_log_volume(ls, v, form)
    f = lp + volume
    cot = online_cotangents(q, gx, mu, ls, precision_obs, loc, a, v, cbeta, effects, form)
    geff = cot[1]
    cmu = cot[2]
    cls = cot[3]
    clambda = cot[4]
    through_beta = cot[5]
    pulled = pullback(q, cmu, cls, clambda, data)
    gq = online_chart_gradient(gx, geff, pulled, through_beta, effects, shared)
    g = online_frame_gradient(gq, cL, shared)
end

# The chart refitted on the window's rows `X` (model points), `GX` (the model's gradients) with weights `w`, from the
# chart (`od`, `obeta`, `orho`, `om`, `oL`) whose numbers an unfit part keeps (`refit_chart`).
@kernel online_refit_point(X, GX, w, od, obeta, orho, om, oL, effects, shared, form, grid, levels, lambda_bam, data,
                           prior_rows, pullback_rows) = begin
    pr = prior_rows(X, data)
    MU = pr[1]
    LS = pr[2]
    LAMBDA = pr[3]
    E = online_effect_inputs(X, GX, MU, LS, effects, shared, form)
    xc = E[1]
    glik = E[2]
    theta = E[3]
    sigma = online_support(w, size(theta, 2), 1.0)
    lam = online_ridge(sigma)
    fit = online_refit_effects(xc, glik, LS, LAMBDA, theta, w, grid, levels, lam)
    fd = fit[1]
    fbeta = fit[2]
    frho = fit[3]
    loss = fit[4]
    kept = online_keep(fd, fbeta, frho, loss, od, obeta, orho)
    nd = kept[1]
    nbeta = kept[2]
    nrho = kept[3]
    effects_kept = kept[4]
    rows = online_rows_cotangents(X, GX, MU, LS, LAMBDA, theta, nd, nbeta, nrho, effects, form)
    QE = rows[1]
    GE = rows[2]
    CMU = rows[3]
    CLS = rows[4]
    CL = rows[5]
    TB = rows[6]
    pulled = pullback_rows(X, CMU, CLS, CL, data)
    gauss = online_gaussian(theta, GX, pulled, TB, QE, GE, w, om, oL, shared, lambda_bam, sigma)
    nm = gauss[1]
    nL = gauss[2]
    effect_loss = gauss[3]
    pop_loss = gauss[4]
    gaussian_kept = gauss[5]
end

@kernel online_evaluate!(s) = begin
end

const FRAME_OUTPUTS = (:f, :g, :x, :lp, :gx)
const REFIT_OUTPUTS = (:nd, :nbeta, :nrho, :nm, :nL, :loss, :effect_loss, :pop_loss, :effects_kept, :gaussian_kept)

# The model's functions a method binds, for a `Target`: one point, and every row of a window at once.
function online_bindings(t::Target)
    J, d = length(t.effects), dimension(t)
    density(x, data) = (g = zeros(d); lp = Float64(t.density(g, x)); (lp, g))
    prior(q, data) = (mu = zeros(J); ls = zeros(J); lambda = Float64(t.prior(mu, ls, q)); (mu, ls, lambda))
    pullback(q, cmu, cls, clambda, data) = (out = zeros(d); t.pullback(out, q, cmu, cls, clambda); out)
    function prior_rows(X, data)
        N = size(X, 1)
        MU, LS, LAMBDA = zeros(N, J), zeros(N, J), zeros(N)
        mu, ls = zeros(J), zeros(J)
        for b in 1:N
            LAMBDA[b] = Float64(t.prior(mu, ls, X[b, :]))
            MU[b, :] .= mu
            LS[b, :] .= ls
        end
        (MU, LS, LAMBDA)
    end
    function pullback_rows(X, CMU, CLS, CL, data)
        OUT = zeros(size(X))
        out = zeros(d)
        for b in 1:size(X, 1)
            t.pullback(out, X[b, :], CMU[b, :], CLS[b, :], CL[b])
            OUT[b, :] .= out
        end
        OUT
    end
    F = PreWarmupHMC.centre_width(t)
    function features(q, data)
        out = zeros(J, F)
        F == 0 || t.centres.values!(out, q)
        out
    end
    function feature_pullback(q, c, data)
        out = zeros(d)
        F == 0 || t.centres.pullback!(out, q, c)
        out
    end
    function feature_rows(X, data)
        out = zeros(size(X, 1), J * F)
        for b in 1:size(X, 1)
            out[b, :] .= vec(features(X[b, :], data))
        end
        out
    end
    function feature_pullback_rows(X, C, data)
        out = zeros(size(X))
        for b in 1:size(X, 1)
            out[b, :] .= feature_pullback(X[b, :], reshape(C[b, :], J, F), data)
        end
        out
    end
    # where each level's effects are (`centre_levels`; few_levels.jl), a target's own: copies, as a kernel's value
    levels = PreWarmupHMC.centre_level_count(t) == 1 ? [collect(1:J)] : t.centres.levels
    chart_levels(data) = Tuple(collect(Int, l) for l in levels)
    (; density, prior, pullback, prior_rows, pullback_rows, features, feature_rows,
       feature_pullback, feature_pullback_rows, chart_levels)
end

"""
    OnlineMethods

The pieces of the warm-up that learns its chart as ReactiveKernelMethods methods, prepared for one target and one
window size: `frame` (the sampler's density and gradient in a chart's frame) and `refit` (the chart from a window).
`jax_source(m.frame)` and `jax_source(m.refit)` emit them.
"""
struct OnlineMethods{F,R,PF,PR,D}
    frame::F
    refit::R
    frame_prepared::PF
    refit_prepared::PR
    J::Int
    p::Int
    d::Int
    rows::Int
    data::D
end

# Exemplars of every value the methods compute through a helper or a bound function: they give the shapes.
function frame_hints(J, p, d)
    v, e = zeros(d), zeros(J)
    (; q = v, theta = zeros(p), pr = (e, e, 0.0), parts = (e, e, e, e), x = v, model = (0.0, v), volume = 0.0,
       cot = (e, e, e, 0.0, zeros(p)), pulled = v, gq = v, g = v)
end

function refit_hints(N, J, p, d)
    NJ, e = zeros(N, J), zeros(J)
    (; pr = (NJ, NJ, zeros(N)), E = (NJ, NJ, zeros(N, p)), sigma = 0.0, lam = 0.0, fit = (e, zeros(J, p), e, e),
       kept = (e, zeros(J, p), e, 0),
       rows = (NJ, NJ, NJ, NJ, zeros(N), zeros(N, p)), pulled = zeros(N, d),
       gauss = (zeros(p), zeros(p, p), e, zeros(p), false))
end

# Compiling the refit alone does not require the single-point frame density.
function online_refit_method(t::Target, b, N, levels, data)
    J, p, d = length(t.effects), length(t.shared), dimension(t)
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    compile_state_transition(online_refit_point, online_evaluate!,
        (; X = zeros(N, d), GX = zeros(N, d), w = ones(N), od = zeros(J), obeta = zeros(J, p), orho = zeros(J),
           om = zeros(p), oL = Matrix{Float64}(I, p, p), effects, shared, form, grid = collect(ONLINE_GRID),
           levels = Int(levels), lambda_bam = FULL_STEP, data);
        bindings = (; prior_rows = b.prior_rows, pullback_rows = b.pullback_rows),
        hints = refit_hints(N, J, p, d), outputs = REFIT_OUTPUTS)
end

function PreWarmupHMC.online_methods(t::Target; rows::Integer = 64, levels::Integer = 4, data::NamedTuple = NamedTuple(),
                                     prepare::Bool = true)
    J, p, d = length(t.effects), length(t.shared), dimension(t)
    b = online_bindings(t)
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    chart = (; cd = zeros(J), cbeta = zeros(J, p), crho = zeros(J), cm = zeros(p), cL = Matrix{Float64}(I, p, p))
    frame = compile_state_transition(online_frame_point, online_evaluate!,
        (; r = zeros(d), chart..., effects, shared, form, data);
        bindings = (; prior = b.prior, density = b.density, pullback = b.pullback),
        hints = frame_hints(J, p, d), outputs = FRAME_OUTPUTS)
    N = Int(rows)
    refit = online_refit_method(t, b, N, levels, data)
    OnlineMethods(frame, refit, prepare ? prepare_with_data(frame) : nothing, prepare ? prepare_with_data(refit) : nothing,
                  J, p, d, N, data)
end

function PreWarmupHMC.online_frame(m::OnlineMethods, c::Chart, r::AbstractVector; data::NamedTuple = m.data)
    out = transition!(m.frame_prepared; r = collect(Float64, r), cd = c.d, cbeta = c.beta, crho = c.rho, cm = c.m,
                      cL = c.L, data)
    (; f = out.f, g = copy(out.g), x = copy(out.x), lp = out.lp, gx = copy(out.gx))
end

function PreWarmupHMC.online_refit(m::OnlineMethods, X::AbstractMatrix, GX::AbstractMatrix, w::AbstractVector, old::Chart;
                                   data::NamedTuple = m.data)
    size(X, 1) == m.rows || throw(ArgumentError("the method is prepared for $(m.rows) rows, got $(size(X, 1))"))
    out = transition!(m.refit_prepared; X = collect(Float64, X), GX = collect(Float64, GX), w = collect(Float64, w),
                      od = old.d, obeta = old.beta, orho = old.rho, om = old.m, oL = old.L, data)
    chart = Chart(copy(out.nd), copy(out.nbeta), copy(out.nrho), copy(out.nm), copy(out.nL))
    chart, PreWarmupHMC.RefitInfo(copy(out.effect_loss), copy(out.pop_loss), Int(out.effects_kept), Bool(out.gaussian_kept))
end

# After a segment: which chains have arrived and which are in the bulk, whether more than half are (`most`), the
# weights of the window's rows (their transition numbers `S` and log densities `LP`), and each chain's search seed
# (`arrival_edge`, `in_bulk`, `online_weights`, `gain_step`). `bulk_band` is `bulk * sqrt(d / 2)`. With
# `evidence`, once more than half of the chains are in the bulk no row from before that is learned from (`learn_from`;
# `in_since` is the transition from which they have been, or -1). Rows are weighed against the learning edge
# (`learning_edge`): the bulk's edge with `learn_bulk` (`learn = :bulk`), the arrival edge without.
@kernel online_segment_point(lp_now, acceptance, log_step, S, LP, now, in_since, evidence, keep, forget, band, bulk_band,
                             target, gain, floor_log_step, learn_bulk) = begin
    quartile = online_upper_quartile(lp_now)
    edge = quartile - band
    learn_edge = ifelse(learn_bulk, quartile - bulk_band, edge)
    arrived = lp_now .>= edge
    inside = lp_now .>= quartile - bulk_band
    n_in = online_sum(ifelse.(inside, 1.0, 0.0))
    n_out = online_sum(ifelse.(inside, 0.0, 1.0))
    most = n_in > n_out
    learn_from = ifelse(evidence & most, ifelse(in_since >= 0.0, in_since, now), 0.0)
    w = ifelse.((S .> (1.0 - keep) * now) .& (LP .>= learn_edge) .& (S .>= learn_from), (S ./ now) .^ forget, 0.0)
    next_log_step = max.(log_step .+ gain .* (acceptance .- target), floor_log_step)
end

# The evidence that ends learning, after a segment (`online_end`). `most`: whether more than half of the chains are in
# the bulk; `in_since`: the transition from which they have been, or -1. `ring`: the last `flat_segments` losses watched, `losses` how many were watched since.
# `mark` and `since`: the last mark and its transition (-1 for none). `taken` says whether a chart was taken in the
# segment, with `loss` its worst loss on the segment's new draws.
@kernel online_end_point(transitions, most, taken, loss, in_since, ring, losses, mark, since, flat_segments,
                         flat_tol) = begin
    next_in_since = ifelse(most, ifelse(in_since >= 0.0, in_since, transitions), -1.0)
    watching = next_in_since >= 0.0
    clean = taken & watching & isfinite(loss)
    next_ring = online_ring_push(ring, loss, clean)
    next_losses = ifelse(watching, losses + ifelse(clean, 1.0, 0.0), 0.0)
    smooth = online_median(next_ring)
    moves = clean & (next_losses >= flat_segments) & ((since < 0.0) | (smooth < (1.0 - flat_tol) * mark))
    next_mark = ifelse(moves, smooth, ifelse(watching, mark, 0.0))
    next_since = ifelse(moves, transitions, ifelse(watching, since, -1.0))
    learned = (next_since >= 0.0) & (next_losses >= 2.0 * flat_segments) &
              (transitions - next_in_since >= 2.0 * (next_since - next_in_since))
end

# Apply the same estimate as the groups between barriers to every reporting chain in the pool.
@traceable function online_implied_all(acceptance, step, target, growth)
    C = length(acceptance)
    out = zeros(C)
    for c in 1:C
        out[c] = online_implied(acceptance[c], step[c], target, growth)
    end
    out
end
@traceable function online_own_next_all(own_step, raw, reports, own_gain)
    C = length(own_step)
    out = zeros(C)
    for c in 1:C
        out[c] = online_own_next(own_step[c], raw[c], reports[c] > 0.5, own_gain)
    end
    out
end


# batched-nuts 0.1.26: each chain's own step, reports from agreeing chains only (a chain that leaves keeps what it
# gave), individual completion after the shared estimate settles, and each chain's count on its estimate's own clock.
# Masks at the interface are Float64. One addition: a chain's warm-up ends only while it is in the bulk (`arrived`), so
# that a chain still on its way in keeps no draws from there.
@kernel online_pooled_point(ended, acceptance, step, count, metric_since, step_count, step_weight, inverse_step, log_step,
                            step_lag, step_since, own_reports, own_steps, own_metric_since, own_step_since, own_start,
                            completed, own_step, anchor,
                            pool_settled, warming, arrived, tolerance, target, growth, own_gain) = begin
    limit = log(tolerance)
    reach = 2.0 * log(growth)
    reports = ifelse.((ended .> 0.5) .& (warming .> 0.5), 1.0, 0.0)
    # each chain's own step size from its report, as a group of chains finds it between barriers
    raw_implied = online_implied_all(acceptance, step, target, growth)
    next_own_step = online_own_next_all(own_step, raw_implied, reports, own_gain)
    log_own = log.(next_own_step)
    pooling = ifelse.((warming .> 0.5) .& ifelse(pool_settled, false, true), 1.0, 0.0)
    middle = online_lane_median(log_own, pooling)
    agree = abs.(log_own .- middle) .<= reach
    pooled = ifelse.((pooling .> 0.5) .& agree, 1.0, 0.0)
    restart = ifelse(pool_settled, false, abs(middle - anchor) > reach)
    next_anchor = ifelse(restart, middle, anchor)
    before_weight = ifelse(restart, 0.0, step_weight)
    before_count = ifelse(restart, 0.0, step_count)
    before_reports = ifelse.(restart, 0.0, own_reports)
    before_steps = ifelse.(restart, 0.0, own_steps)
    taken = reports .* pooled
    implied = ifelse.(taken .> 0.5, raw_implied, 0.0)
    n = online_sum(taken)
    total_implied = online_sum(implied)
    next_count = count + n
    next_metric_since = ifelse((n > 0.0) & (count == 0.0), next_count, metric_since)
    next_step_count = before_count + n
    keep = ifelse(n > 0.0, before_count / max(next_step_count, 1.0), 1.0)
    next_step_weight = keep * before_weight + n
    next_inverse_step = ifelse(n > 0.0, (keep * before_weight * inverse_step + total_implied) / max(next_step_weight, 1.0),
                               inverse_step)
    defined = (next_inverse_step > 0.0) & isfinite(next_inverse_step)
    next_log_step = ifelse(defined, -0.5 * log(max(next_inverse_step, 0.0)), log_step)
    lagged = keep * step_lag + (1.0 - keep) * next_log_step
    change = abs(next_log_step - lagged)
    within = defined & (change < limit)
    moved = ifelse(within, false, true) | (before_count == 0.0)
    next_step_since = ifelse((n > 0.0) & moved, next_step_count, step_since)
    next_step_lag = ifelse((n > 0.0) & moved, next_log_step, lagged)
    held = (next_metric_since > 0.0) & (next_step_since > 0.0) & (next_count >= 2.0 * next_metric_since) &
           (next_step_count >= 2.0 * next_step_since) & isfinite(change) & (change < limit)
    next_own_reports = keep .* before_reports .+ taken
    next_own_steps = keep .* before_steps .+ implied
    sums = online_step_squares(next_own_reports, next_own_steps, next_inverse_step, next_step_weight)
    squares = sums[1]
    clusters = sums[2]
    error = ifelse(clusters > 1.0, 0.5 * sqrt(clusters / max(clusters - 1.0, 1.0) * squares), NaN)
    pooling_round = ifelse(pool_settled, false, true)
    metric_moved = (next_metric_since != metric_since) & pooling_round
    step_moved = (next_step_since != step_since) & pooling_round
    next_completed = completed .+ reports
    next_own_start = ifelse.(restart, completed, own_start)
    next_own_metric_since = ifelse.(metric_moved, next_completed, own_metric_since)
    next_own_step_since = ifelse.(step_moved, next_completed, own_step_since)
    behind = online_behind(next_completed, next_own_metric_since, next_own_step_since, next_own_start, pooled)
    stable = held & (clusters > 1.0) & (2.0 * error < limit) & ifelse(behind, false, true)
    next_pool_settled = pool_settled | stable
    joins = log_own .+ 2.0 * log(exp(next_log_step)) .<= reach
    freeze = (warming .> 0.5) .& (arrived .> 0.5) .& next_pool_settled .& ((pooled .> 0.5) .| joins)
    next_warming = ifelse.(freeze, 0.0, warming)
    still_warming = online_sum(next_warming)
    settled = still_warming == 0.0
end

# One transition of the last part of warm-up: each chain's dual averaging (`dual_step!`).
@kernel online_dual_point(center, iteration, error_sum, log_average, acceptance, target, lowest, highest) = begin
    t = iteration + 1
    tf = t + 0.0
    next_error_sum = error_sum .+ (target .- acceptance)
    log_step = min.(max.(center .- sqrt(tf) / (0.05 * (tf + 10)) .* next_error_sum, lowest), highest)
    next_log_average = log_average .+ tf^-0.75 .* (log_step .- log_average)
    step = exp.(log_step)
end

const SEGMENT_OUTPUTS = (:edge, :arrived, :inside, :most, :learn_from, :w, :next_log_step)
const DUAL_OUTPUTS = (:t, :next_error_sum, :next_log_average, :step)
const END_OUTPUTS = (:next_in_since, :next_ring, :next_losses, :next_mark, :next_since, :learned)
const POOLED_OUTPUTS = (:next_count, :next_metric_since, :next_step_count, :next_step_weight, :next_inverse_step,
                        :next_log_step, :next_step_lag, :next_step_since, :next_own_reports, :next_own_steps,
                        :next_own_metric_since, :next_own_step_since, :next_own_start, :next_completed, :next_own_step, :next_anchor, :next_pool_settled, :next_warming,
                        :change, :error, :settled,
                        # the chains pooled in this round (0/1): with barriers the entries keep those of
                        # the round in which the pool settled, whose warm-up may end at the next barrier
                        :pooled)

"""
    OnlineStepMethods

The bookkeeping of the warm-up that learns its chart as ReactiveKernelMethods methods, for `chains` chains and a window
of `rows` rows:

- `segment`: after a segment, the arrival edge, which chains have arrived, the first transition still learned from,
  the window's weights and each chain's next log step size;
- `ending`: after a segment, the evidence that ends learning;
- `pooled`: one round of the step size without a budget;
- `dual`: one transition of dual averaging (with `ending = :count`).
"""
struct OnlineStepMethods{S,E,P,D,PS,PE,PP,PD}
    segment::S
    ending::E
    pooled::P
    dual::D
    segment_prepared::PS
    ending_prepared::PE
    pooled_prepared::PP
    dual_prepared::PD
    chains::Int
    rows::Int
    flat_segments::Int
end

function PreWarmupHMC.online_step_methods(d::Integer, chains::Integer, rows::Integer;
                                          settings = PreWarmupHMC.OnlineSettings(), prepare::Bool = true)
    C, N, F = Int(chains), Int(rows), Int(settings.flat_segments)
    v, n = zeros(C), zeros(N)
    segment = compile_state_transition(online_segment_point, online_evaluate!,
        (; lp_now = v, acceptance = v, log_step = v, S = n, LP = n, now = 0.0, in_since = -1.0, evidence = true,
           keep = Float64(settings.keep), forget = Float64(settings.forget), band = PreWarmupHMC.arrival_band(d),
           bulk_band = Float64(settings.bulk) * sqrt(d / 2), target = PreWarmupHMC.online_target(settings.target),
           gain = PreWarmupHMC.ONLINE_GAIN, floor_log_step = log(1e-290), learn_bulk = settings.learn === :bulk);
        hints = (; quartile = 0.0, learn_edge = 0.0, n_in = 0.0, n_out = 0.0, most = true), outputs = SEGMENT_OUTPUTS)
    ending = compile_state_transition(online_end_point, online_evaluate!,
        (; transitions = 0.0, most = true, taken = true, loss = 0.0, in_since = -1.0, ring = zeros(F),
           losses = 0.0, mark = 0.0, since = -1.0, flat_segments = Float64(F), flat_tol = Float64(settings.flat_tol));
        hints = (; next_ring = zeros(F), smooth = 0.0), outputs = END_OUTPUTS)
    pooled = compile_state_transition(online_pooled_point, online_evaluate!,
        (; ended = v, acceptance = v, step = v, count = 0.0, metric_since = 0.0, step_count = 0.0, step_weight = 0.0,
           inverse_step = 0.0, log_step = 0.0, step_lag = 0.0, step_since = 0.0, own_reports = v, own_steps = v,
           own_metric_since = v, own_step_since = v, own_start = v, completed = v, own_step = ones(C), anchor = 0.0, pool_settled = false, warming = ones(C),
           arrived = ones(C), own_gain = PreWarmupHMC.POOLED_OWN_GAIN, tolerance = Float64(settings.tolerance), target = PreWarmupHMC.ONLINE_TARGET,
           growth = PreWarmupHMC.POOLED_STEP_GROWTH);
        hints = (; n = 0.0, middle = 0.0, total_implied = 0.0, sums = (0.0, 0.0), behind = false, still_warming = 0.0,
                   raw_implied = v, next_own_step = v), outputs = POOLED_OUTPUTS)
    dual = compile_state_transition(online_dual_point, online_evaluate!,
        (; center = v, iteration = 0, error_sum = v, log_average = v, acceptance = v,
           target = PreWarmupHMC.online_target(settings.target),
           lowest = log(floatmin(Float64)) + 1, highest = log(floatmax(Float64)) - 1);
        outputs = DUAL_OUTPUTS)
    OnlineStepMethods(segment, ending, pooled, dual,
                      prepare ? prepare_julia(segment) : nothing,
                      prepare ? prepare_julia(ending) : nothing,
                      prepare ? prepare_julia(pooled) : nothing,
                      prepare ? prepare_julia(dual) : nothing, C, N, F)
end

function PreWarmupHMC.online_segment(m::OnlineStepMethods, lp_now, acceptance, log_step, S, LP, now;
                                     in_since = nothing, evidence::Bool = false)
    out = transition!(m.segment_prepared; lp_now = collect(Float64, lp_now), acceptance = collect(Float64, acceptance),
                      log_step = collect(Float64, log_step), S = collect(Float64, S), LP = collect(Float64, LP), now = Float64(now),
                      in_since = Float64(something(in_since, -1.0)), evidence)
    (; edge = out.edge, arrived = collect(Bool, out.arrived), inside = collect(Bool, out.inside), most = Bool(out.most),
     learn_from = Float64(out.learn_from), w = copy(out.w), log_step = copy(out.next_log_step))
end

function PreWarmupHMC.online_ending(m::OnlineStepMethods, E::PreWarmupHMC.OnlineEnd, transitions, most, loss)
    F = m.flat_segments
    E.flat_segments == F || throw(ArgumentError("the methods watch $F losses; E watches $(E.flat_segments)"))
    ring = zeros(F)
    k = min(F, length(E.recent))
    for i in 1:k
        ring[F-k+i] = E.recent[end-k+i]
    end
    out = transition!(m.ending_prepared; transitions = Float64(transitions), most = Bool(most),
                      taken = loss !== nothing, loss = Float64(something(loss, 0.0)),
                      in_since = Float64(something(E.in_since, -1.0)), ring, losses = Float64(length(E.recent)),
                      mark = Float64(something(E.mark, 0.0)), since = Float64(something(E.since, -1.0)))
    watching = out.next_in_since >= 0
    marked = out.next_since >= 0
    (; in_since = watching ? Int(out.next_in_since) : nothing, ring = copy(out.next_ring),
     losses = Int(out.next_losses), mark = marked ? Float64(out.next_mark) : nothing,
     since = marked ? Int(out.next_since) : nothing, learned = Bool(out.learned))
end

function PreWarmupHMC.online_pooled(m::OnlineStepMethods, P::PreWarmupHMC.PooledStep, ended, acceptance, step;
                                    arrived = trues(length(ended)))
    out = transition!(m.pooled_prepared; ended = Float64.(ended), acceptance = collect(Float64, acceptance),
                      step = collect(Float64, step), count = P.count, metric_since = P.metric_since, step_count = P.step_count,
                      step_weight = P.step_weight, inverse_step = P.inverse_step, log_step = P.log_step,
                      step_lag = P.step_lag, step_since = P.step_since, own_reports = copy(P.own_reports),
                      own_steps = copy(P.own_steps), own_metric_since = Float64.(P.own_metric_since),
                      own_step_since = Float64.(P.own_step_since), own_start = Float64.(P.own_start),
                      completed = Float64.(P.completed),
                      own_step = copy(P.own_step), anchor = P.anchor, pool_settled = P.pool_settled, warming = Float64.(P.warming),
                      arrived = Float64.(arrived), tolerance = P.tolerance, target = P.target)
    next = PreWarmupHMC.PooledStep(P.tolerance, P.target, out.next_count, out.next_metric_since, out.next_step_count,
                                   out.next_step_weight, out.next_inverse_step, out.next_log_step, out.next_step_lag,
                                   out.next_step_since, copy(out.next_own_reports), copy(out.next_own_steps),
                                   round.(Int, out.next_own_metric_since), round.(Int, out.next_own_step_since),
                                   round.(Int, out.next_own_start), round.(Int, out.next_completed), out.change, out.error,
                                   copy(out.next_own_step), out.next_anchor, Bool(out.next_pool_settled),
                                   collect(Bool, out.next_warming))
    (; settled = Bool(out.settled), P = next)
end

function PreWarmupHMC.online_dual(m::OnlineStepMethods, center, iteration, error_sum, log_average, acceptance)
    out = transition!(m.dual_prepared; center = collect(Float64, center), iteration = Int(iteration),
                      error_sum = collect(Float64, error_sum), log_average = collect(Float64, log_average),
                      acceptance = collect(Float64, acceptance))
    (; iteration = Int(out.t), error_sum = copy(out.next_error_sum), log_average = copy(out.next_log_average), step = copy(out.step))
end
