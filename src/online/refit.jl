# The chart refitted on weighted draws: the effects' pseudo-observations, then the shared values' Gaussian.
#
# Per effect, for a candidate log scale `rho` of the pseudo-observation, the location `d + beta ⋅ theta` that fits the
# draws best is a weighted least squares whose inputs are sums over the draws; `rho` is found by a search in one
# dimension (`levels` zooms of a 33-point grid). One system of size p + 1 per effect and candidate. Then the shared
# values' Gaussian by Batch-and-Match's full step on the draws' shared values and their gradients in the new chart,
# which follow from the stored model gradients by the chain rule: no evaluation of the model.

const ONLINE_GRID = range(0.0, 1.0; length = 33)      # the points of the search for `rho`, as fractions of its bracket
const FULL_STEP = 1e9                                  # the limit of a large Batch-and-Match learning rate

"""
    EffectInputs

Per draw (rows) what the effects' fit reads: each effect in centered form `xc`, the likelihood's slope in it `glik`
(the model's slope with the prior's part taken out), its prior log scale `ls`, the log noise scale `lambda`, and the
shared values `theta`.
"""
struct EffectInputs
    xc::Matrix{Float64}
    glik::Matrix{Float64}
    ls::Matrix{Float64}
    lambda::Vector{Float64}
    theta::Matrix{Float64}
end

function effect_inputs(t::Target, X::AbstractMatrix, GX::AbstractMatrix)
    N = size(X, 1)
    J, p = length(t.effects), length(t.shared)
    xc, glik, ls, lambda, theta = zeros(N, J), zeros(N, J), zeros(N, J), zeros(N), zeros(N, p)
    mu, l = zeros(J), zeros(J)
    for b in 1:N
        x = view(X, b, :)
        lambda[b] = Float64(t.prior(mu, l, x))
        for (j, i) in enumerate(t.effects)
            form = t.form[j]
            xc[b, j] = mu[j] + (x[i] - form * mu[j]) * exp((1 - form) * l[j])
            glik[b, j] = GX[b, i] * exp((form - 1) * l[j]) + (xc[b, j] - mu[j]) * exp(-2 * l[j])
            ls[b, j] = l[j]
        end
        theta[b, :] .= view(x, t.shared)
    end
    EffectInputs(xc, glik, ls, lambda, theta)
end

# A small linear solve that gives NaN where the system is singular, as jnp.linalg.solve does, instead of throwing.
function solve_or_nan(A::AbstractMatrix, c::AbstractVector)
    F = lu(A; check = false)
    issuccess(F) ? F \ c : fill(NaN, length(c))
end

"""
    EffectSums

The sums a candidate `rho` is scored on, per (draw, effect), weights included: `Sg = w glik`, `Sx = w xc`,
`Sgg = w glik^2`, `Sgx = w glik xc`, `Sxx = w xc^2`, `n = w` (`sums` of `q_fit`); with `prec = exp(-2 ls)`, which no
candidate changes, the regressors `X = [1, (theta - centre) / scale]` per draw and the total weight `W`.
"""
struct EffectSums
    Sg::Matrix{Float64}
    Sx::Matrix{Float64}
    Sgg::Matrix{Float64}
    Sgx::Matrix{Float64}
    Sxx::Matrix{Float64}
    n::Vector{Float64}
    prec::Matrix{Float64}
    X::Matrix{Float64}
    W::Float64
    centre::Vector{Float64}
    scale::Vector{Float64}
end

function effect_sums(E::EffectInputs, w::AbstractVector)
    W = sum(w)
    centre = vec(transpose(w) * E.theta) ./ W
    scale = sqrt.(vec(transpose(w) * (E.theta .- transpose(centre)) .^ 2) ./ W)
    scale = [s > 0 ? s : 1.0 for s in scale]
    X = hcat(ones(size(E.theta, 1)), (E.theta .- transpose(centre)) ./ transpose(scale))
    EffectSums(w .* E.glik, w .* E.xc, w .* E.glik .^ 2, w .* E.glik .* E.xc, w .* E.xc .^ 2, collect(Float64, w),
               exp.(-2 .* E.ls), X, W, centre, scale)
end

"""
    effect_profile(rho, S, E, j) -> coef, loss

For effect `j` and candidate `rho`: the weighted least-squares coefficients on `S.X` and the loss left
(`q_profile`):

    r = exp(-2 (rho + lambda)),  v = 1 / (exp(-2 ls) + r),  weight = v r^2
    A = sum weight n X X',   c = sum weight (Sg / r + Sx) X
    loss = (sum weight (Sgg / r^2 + 2 Sgx / r + Sxx) - c ⋅ coef) / W

Only draws with weight are summed, so the cost follows the draws that carry weight; `A` is symmetric, so its upper
triangle is summed and then mirrored. The method's `online_profile` takes the same terms for each draw but sums
them as array reductions, all candidates of a zoom level at once, so its sums round in another order.
"""
function effect_profile(rho::Real, S::EffectSums, E::EffectInputs, j::Integer)
    N, m = size(S.X)
    A, c = zeros(m, m), zeros(m)
    total = 0.0
    for b in 1:N
        S.n[b] > 0 || continue
        r = exp(-2 * (rho + E.lambda[b]))
        v = 1 / (S.prec[b, j] + r)
        weight = v * r^2
        Sy = S.Sg[b, j] / r + S.Sx[b, j]
        Syy = S.Sgg[b, j] / r^2 + 2 * S.Sgx[b, j] / r + S.Sxx[b, j]
        total += weight * Syy
        ww = weight * S.n[b]
        for k in 1:m
            c[k] += weight * Sy * S.X[b, k]
            a = ww * S.X[b, k]
            for l in k:m
                A[k, l] += a * S.X[b, l]
            end
        end
    end
    for l in 1:m-1, k in l+1:m
        A[k, l] = A[l, k]
    end
    coef = solve_or_nan(A, c)
    coef, (total - dot(c, coef)) / S.W
end

"""
    refit_effects(E, w; levels = 4, margin = 6.0) -> d, beta, rho, loss

The effects' part of the chart on draws `E` with weights `w`. Per effect `rho` is searched
from `margin` below the lowest to `margin` above the highest `ls - lambda` among the draws with weight, on 33 points;
each of `levels` levels narrows the bracket to the neighbours of the best point (a sixteenth of it).
"""
function refit_effects(E::EffectInputs, w::AbstractVector; levels::Integer = 4, margin::Real = 6.0)
    S = effect_sums(E, w)
    N, J = size(E.xc)
    p = size(E.theta, 2)
    n = length(ONLINE_GRID)
    d, beta, rho, loss = zeros(J), zeros(J, p), zeros(J), zeros(J)
    grid = zeros(n)
    for j in 1:J
        lo, hi = Inf, -Inf
        for b in 1:N
            w[b] > 0 || continue
            e = E.ls[b, j] - E.lambda[b]
            lo, hi = min(lo, e), max(hi, e)
        end
        lo -= margin
        hi += margin
        best = 0.5 * (lo + hi)
        for level in 1:levels
            grid .= lo .+ (hi - lo) .* ONLINE_GRID
            value = [(l = effect_profile(g, S, E, j)[2]; isfinite(l) ? l : Inf) for g in grid]
            i = argmin(value)                                  # the first of equal values, as jnp.argmin
            best = grid[i]
            lo, hi = grid[max(i - 1, 1)], grid[min(i + 1, n)]
        end
        coef, loss[j] = effect_profile(best, S, E, j)
        beta[j, :] .= coef[2:end] ./ S.scale
        d[j] = coef[1] - dot(view(beta, j, :), S.centre)
        rho[j] = best
    end
    d, beta, rho, loss
end

"""
    bam_full_step(m0, S0, z, g, w; lambda = FULL_STEP) -> m, S

Batch-and-Match's update of a Gaussian `N(m0, S0)` on draws `z` (rows) with gradients `g` and weights `w`
(Cai et al. 2024), in its symmetric form, through two symmetric eigendecompositions of size p.
"""
function bam_full_step(m0::AbstractVector, S0::AbstractMatrix, z::AbstractMatrix, g::AbstractMatrix,
                       w::AbstractVector; lambda::Real = FULL_STEP)
    wn = w ./ sum(w)
    zbar, gbar = vec(transpose(wn) * z), vec(transpose(wn) * g)
    dz, dg = z .- transpose(zbar), g .- transpose(gbar)
    C, Gam = transpose(dz .* wn) * dz, transpose(dg .* wn) * dg
    U = lambda .* Gam .+ (lambda / (1 + lambda)) .* (gbar * transpose(gbar))
    V = S0 .+ lambda .* C .+ (lambda / (1 + lambda)) .* ((m0 .- zbar) * transpose(m0 .- zbar))
    ev, Q = eigen(Symmetric(0.5 .* (V .+ transpose(V))))
    Vh = (Q .* transpose(sqrt.(max.(ev, 0.0)))) * transpose(Q)
    M = Vh * U * Vh
    ea, R = eigen(Symmetric(0.5 .* (M .+ transpose(M))))   # jnp.linalg.eigh symmetrizes its input
    mid = (R ./ transpose(1.0 .+ sqrt.(1.0 .+ 4.0 .* max.(ea, 0.0)))) * transpose(R)
    S = 2.0 .* Vh * mid * Vh
    S = 0.5 .* (S .+ transpose(S))
    m = m0 ./ (1 + lambda) .+ (lambda / (1 + lambda)) .* (S * gbar .+ zbar)
    m, S
end

# Lower Cholesky factor, NaN where the matrix is not positive definite (as jnp.linalg.cholesky).
function cholesky_or_nan(S::AbstractMatrix)
    F = cholesky(Symmetric(S, :L); check = false)
    issuccess(F) ? Matrix(F.L) : fill(NaN, size(S))
end

"""
    RefitInfo

What a refit reports: the chart's loss per effect and per whitened shared value on the weighted draws, how many
effects kept their old numbers because their fit was not finite, and whether the Gaussian did.
"""
struct RefitInfo
    effect_loss::Vector{Float64}
    pop_loss::Vector{Float64}
    effects_kept::Int
    gaussian_kept::Bool
end

"""
    refit_chart(t, X, GX, w, old; levels = 4) -> Chart, RefitInfo

The chart of the weighted draws `X` (model points, rows) with the model's gradients `GX`:
the effects first, then the shared values' Gaussian in the new chart. An effect whose fit is not finite keeps its
numbers in `old`; a Gaussian that is not finite stays as it was. Rows with weight 0 do not enter.
"""
function refit_chart(t::Target, X::AbstractMatrix, GX::AbstractMatrix, w::AbstractVector, old::Chart; levels::Integer = 4)
    used = findall(>(0), w)
    Xu, Gu, wu = X[used, :], GX[used, :], w[used]
    E = effect_inputs(t, Xu, Gu)
    d, beta, rho, loss = refit_effects(E, wu; levels)
    kept = 0
    for j in eachindex(d)
        if !(isfinite(loss[j]) && isfinite(d[j]) && isfinite(rho[j]) && all(isfinite, view(beta, j, :)))
            d[j], rho[j] = old.d[j], old.rho[j]
            beta[j, :] .= view(old.beta, j, :)
            kept += 1
        end
    end
    effects = Chart(d, beta, rho, old.m, old.L)
    N, dim = size(Xu)
    q, g = zeros(N, dim), zeros(N, dim)
    for b in 1:N
        qb, gb = chart_point(t, effects, view(Xu, b, :), view(Gu, b, :))
        q[b, :] .= qb
        g[b, :] .= gb
    end
    wn = wu ./ sum(wu)
    effect_loss = vec(transpose(wn) * (g[:, t.effects] .+ q[:, t.effects]) .^ 2)
    z, gz = q[:, t.shared], g[:, t.shared]
    zbar = vec(transpose(wn) * z)
    cov = transpose((z .- transpose(zbar)) .* wn) * (z .- transpose(zbar))
    m, S = bam_full_step(zbar, cov, z, gz, wu)
    L = cholesky_or_nan(S)
    fine = all(isfinite, L) && all(isfinite, m)
    fine || ((m, L) = (copy(old.m), copy(old.L)))
    zeta = transpose(LowerTriangular(L) \ transpose(z .- transpose(m)))
    pop_loss = vec(transpose(wn) * (gz * L .+ zeta) .^ 2)
    Chart(d, beta, rho, m, L), RefitInfo(effect_loss, pop_loss, kept, !fine)
end
