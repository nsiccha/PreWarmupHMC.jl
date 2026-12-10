# The stand-ins shared by all lanes: one least-squares problem per effect on the lanes' stored points.
#
# At a stored point the data's pull on effect j is the slope of the log density in the centered effect with the
# prior's part taken out: pull = d log p / d x_j + (x_j - mu_j) exp(-2 ls_j). A Gaussian stand-in with precision
# kappa_j and location times precision D_j + B_j . theta would give the pull D_j + B_j . theta - kappa_j x_j. For a
# candidate kappa_j the best (D_j, B_j) is a weighted least-squares fit, the weight being the variance v_j the
# effect's Gaussian then has at that point; what is left is the loss (in the lane's coordinate the misfit of the
# pull is scaled by sqrt(v_j)). kappa_j is searched on a grid with no fixed range.
#
# With a declared noise scale exp(lambda) the stand-in is held in units of the noise: at a point its precision is
# kappa_j exp(-2 lambda) and its location times precision exp(-2 lambda) (D_j + B_j . theta).

const GRID = range(0.0, 1.0; length = 33)

# The effects of a stored model point in centered form, the data's pull on them, their prior log scale, and the log
# noise scale at the point.
function pulls(t::Target, x::AbstractVector, gx::AbstractVector)
    J = length(t.effects)
    mu, ls = zeros(J), zeros(J)
    lambda = Float64(t.prior(mu, ls, x))
    centered, pull = zeros(J), zeros(J)
    for (j, i) in enumerate(t.effects)
        centered[j] = mu[j] + (x[i] - t.form[j] * mu[j]) * exp((1 - t.form[j]) * ls[j])
        pull[j] = gx[i] * exp((t.form[j] - 1) * ls[j]) + (centered[j] - mu[j]) * exp(-2 * ls[j])
    end
    centered, pull, ls, lambda
end

# For candidate precisions `kappa` (one per effect): the best coefficients on the columns of `X` per effect, and the
# loss that is left. `centered`, `pull`, `precision` (the prior's, exp(-2 ls)) and `noise` (exp(-2 lambda)) have one
# row per point.
function profile(kappa, centered, pull, precision, X, noise = ones(size(X, 1)))
    M, J = size(centered)
    m = size(X, 2)
    coef, loss = zeros(J, m), zeros(J)
    # the weighted least-squares problem of one effect, min |W coef - rhs|^2, solved through its normal equations
    W, rhs, weight = similar(X, Float64), zeros(M), zeros(M)
    A, c = zeros(m, m), zeros(m)
    for j in 1:J
        total = 0.0
        for b in 1:M
            r = kappa[j] * noise[b]
            v = 1 / (precision[b, j] + r)
            target = pull[b, j] + r * centered[b, j]
            total += v * target^2
            rhs[b] = sqrt(v) * target
            weight[b] = sqrt(v) * noise[b]
        end
        W .= weight .* X
        mul!(A, transpose(W), W)
        mul!(c, transpose(W), rhs)
        factor = lu!(A; check = false)
        if issuccess(factor) && all(isfinite, c)
            solution = factor \ c
            coef[j, :] .= solution
            loss[j] = (total - dot(c, solution)) / M
        else
            coef[j, :] .= NaN
            loss[j] = NaN
        end
    end
    coef, loss
end

"""
    solve_standins(centered, pull, ls, theta, lambda = zeros(size(theta, 1)); levels = 8) -> StandIns, loss

The stand-ins that fit the pulls at the given points best. One row per point: the effects in centered form, the
data's pull on them, their prior log scales, the shared parameters, and the log noise scale.

The search for each `kappa[j]` runs over `s`, the log standard deviation, in units of the noise, that the effect's
Gaussian has at the widest prior scale among the points (`top`): `exp(-2 s) = exp(-2 top) + kappa`. The first grid
of 33 values runs from `top` down to one e-fold below the spread the points have in that effect. While an effect's
lowest loss sits at the lower end of its grid, its grid is extended downward by its own length. Then the grid is
refined `levels` times around the best value.
"""
function solve_standins(centered::AbstractMatrix, pull::AbstractMatrix, ls::AbstractMatrix, theta::AbstractMatrix,
                        lambda::AbstractVector = zeros(size(theta, 1)); levels::Integer = 8)
    M, J = size(centered)
    centre = vec(mean(theta; dims = 1))
    scale = vec(std(theta; dims = 1, corrected = false))
    X = hcat(ones(M), (theta .- centre') ./ scale')
    precision = exp.(-2 .* ls)
    noise = exp.(-2 .* lambda)
    top = vec(maximum(ls .- lambda; dims = 1))
    kappa_of(s, j) = max(exp(-2 * s) - exp(-2 * top[j]), 0.0)
    n = length(GRID)

    function losses(lo, hi)
        grid = [hi[j] - (hi[j] - lo[j]) * (1.0 - GRID[i]) for i in 1:n, j in 1:J]     # its last row is `hi` exactly
        value = zeros(n, J)
        for i in 1:n
            _, loss = profile([kappa_of(grid[i, j], j) for j in 1:J], centered, pull, precision, X, noise)
            value[i, :] .= ifelse.(isfinite.(loss), loss, Inf)
        end
        grid, value
    end
    lowest(value, j) = argmin(view(value, :, j))
    at_lower_end(value, j) = lowest(value, j) == 1 && isfinite(value[1, j])

    spread = log.(vec(std(centered; dims = 1, corrected = false))) .- mean(lambda)
    lo = min.(spread, top) .- 1.0
    grid, value = losses(lo, top)
    while any(j -> at_lower_end(value, j), 1:J)
        lo = [at_lower_end(value, j) ? lo[j] - (top[j] - lo[j]) : lo[j] for j in 1:J]
        grid, value = losses(lo, top)
    end
    hi = copy(top)
    best = copy(top)
    for level in 1:levels
        level > 1 && ((grid, value) = losses(lo, hi))
        for j in 1:J
            i = lowest(value, j)
            best[j] = grid[i, j]
            lo[j] = grid[max(i - 1, 1), j]
            hi[j] = grid[min(i + 1, n), j]
        end
    end
    kappa = [kappa_of(best[j], j) for j in 1:J]
    coef, loss = profile(kappa, centered, pull, precision, X, noise)
    B = coef[:, 2:end] ./ scale'
    StandIns(coef[:, 1] .- B * centre, B, kappa), loss
end
