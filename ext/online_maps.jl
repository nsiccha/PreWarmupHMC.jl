# The chart's maps on many points at once, as ReactiveKernelMethods methods that can be emitted: what the warm-up's
# loop does to a chain's state between NUTS transitions, without evaluating the model (src/online/chart.jl and
# warmup.jl):
#
# - `model_rows`: frame positions with their frame densities and gradients to model points with the model's log
#   densities and gradients (`model_gradient_from_frame`, and `lp = f - chart_log_volume`);
# - `frame_rows`: model points with the model's log densities and gradients into a chart's frame (`into!`; the rows a
#   new chart's loss is measured on, `new_draw_losses`);
# - `sits`: whether every point maps into a chart and back (`chart_sits`);
# - `model_points`: frame positions to model points (`frame_to_model`).
#
# Points are rows (one per point), as the model's row functions take them: `prior_rows(X, data) -> (MU, LS, LAMBDA)` and
# `pullback_rows(X, CMU, CLS, CLAMBDA, data) -> OUT` (see online_methods.jl). The per-row arithmetic is that of chart.jl,
# with the helpers of online_methods.jl where they already compute it.

# ---------------------------------------------------------------- row helpers

# The shared values of every row.
@traceable function online_theta_rows(Q, shared)
    m = size(Q, 1)
    p = length(shared)
    theta = zeros(m, p)
    for b in 1:m
        for k in 1:p
            theta[b, k] = Q[b, shared[k]]
        end
    end
    theta
end

# Every row's chart position from its frame position: the shared values unwhitened (`online_unwhiten` per row).
@traceable function online_unwhiten_rows(R, cm, cL, shared)
    Q = copy(R)
    p = length(shared)
    for b in 1:size(R, 1)
        if size(cL, 2) == p
            for k in 1:p
                s = cm[k]
                for l in 1:k
                    s = s + cL[k, l] * R[b, shared[l]]
                end
                Q[b, shared[k]] = s
            end
        else
            x = zeros(p)
            for k in 1:p
                x[k] = R[b, shared[k]]
            end
            y = few_factor_apply(x, cL, false, false)
            for k in 1:p
                Q[b, shared[k]] = cm[k] + y[k]
            end
        end
    end
    Q
end

# Every row's frame position from its chart position: `cL \ (theta - cm)` (`whiten` per row).
@traceable function online_whiten_rows(Q, cm, cL, shared)
    R = copy(Q)
    p = length(shared)
    for b in 1:size(Q, 1)
        if size(cL, 2) == p
            for k in 1:p
                s = Q[b, shared[k]] - cm[k]
                for l in 1:k-1
                    s = s - cL[k, l] * R[b, shared[l]]
                end
                R[b, shared[k]] = s / cL[k, k]
            end
        else
            x = zeros(p)
            for k in 1:p
                x[k] = Q[b, shared[k]] - cm[k]
            end
            y = few_factor_apply(x, cL, true, true)
            for k in 1:p
                R[b, shared[k]] = y[k]
            end
        end
    end
    R
end

# Row `b`'s location of effect `j`: `cd[j]` plus its regression on the row's shared values, summed in `online_parts`'
# order.
@traceable function online_location(theta, cd, cbeta, b, j)
    s = cd[j]
    for k in 1:size(theta, 2)
        s = s + cbeta[j, k] * theta[b, k]
    end
    s
end

# Per row and effect the pseudo-observation's precision and location and the effect's Gaussian given the shared values
# (`online_parts` per row). Each is a comprehension over rows and effects of `online_parts`' own expressions, so every
# entry is the same number and emitted code computes the rows together.
@traceable function online_parts_rows(MU, LS, LAMBDA, theta, cd, cbeta, crho)
    m = size(MU, 1)
    J = size(MU, 2)
    RP = [exp(-2 * (crho[j] + LAMBDA[b])) for b in 1:m, j in 1:J]
    V = [1 / (exp(-2 * LS[b, j]) + RP[b, j]) for b in 1:m, j in 1:J]
    LOC = [online_location(theta, cd, cbeta, b, j) for b in 1:m, j in 1:J]
    A = [V[b, j] * (MU[b, j] * exp(-2 * LS[b, j]) + RP[b, j] * LOC[b, j]) for b in 1:m, j in 1:J]
    (RP, LOC, A, V)
end

# Every row's model point from its chart position (`online_to_model` per row).
@traceable function online_to_model_rows(Q, MU, LS, A, V, effects, form)
    X = copy(Q)
    for b in 1:size(Q, 1)
        for j in 1:length(effects)
            i = effects[j]
            centered = A[b, j] + sqrt(V[b, j]) * Q[b, i]
            X[b, i] = form[j] * MU[b, j] + (centered - MU[b, j]) * exp((form[j] - 1) * LS[b, j])
        end
    end
    X
end

# Every row's chart position from its model point (`chart_from_model` per row).
@traceable function online_from_model_rows(X, MU, LS, A, V, effects, form)
    Q = copy(X)
    for b in 1:size(X, 1)
        for j in 1:length(effects)
            i = effects[j]
            centered = MU[b, j] + (X[b, i] - form[j] * MU[b, j]) * exp((1 - form[j]) * LS[b, j])
            Q[b, i] = (centered - A[b, j]) / sqrt(V[b, j])
        end
    end
    Q
end

# The logarithm of every row's volume factor (`chart_log_volume` per row).
@traceable function online_log_volume_rows(LS, V, form)
    m = size(LS, 1)
    out = zeros(m)
    for b in 1:m
        total = 0.0
        for j in 1:length(form)
            total = total + (form[j] - 1) * LS[b, j] + 0.5 * log(V[b, j])
        end
        out[b] = total
    end
    out
end

# The gradient at every row's chart position from the frame density's gradient there: the shared part is
# `cL' \ g` (`model_gradient_from_frame`).
@traceable function online_chart_gradient_rows(GR, cL, shared)
    GQ = copy(GR)
    p = length(shared)
    for b in 1:size(GR, 1)
        if size(cL, 2) == p
            for ii in 1:p
                k = p + 1 - ii
                s = GR[b, shared[k]]
                for l in k+1:p
                    s = s - cL[l, k] * GQ[b, shared[l]]
                end
                GQ[b, shared[k]] = s / cL[k, k]
            end
        else
            x = zeros(p)
            for k in 1:p
                x[k] = GR[b, shared[k]]
            end
            y = few_factor_apply(x, cL, true, false)
            for k in 1:p
                GQ[b, shared[k]] = y[k]
            end
        end
    end
    GQ
end

# `model_gradient_from_frame`'s chain rule run backwards, per row, before the prior's pullback: the model's gradient
# at every effect, the cotangents of the prior's location and log scale and of the log noise scale, and the part
# through the location's dependence on the shared values.
@traceable function online_model_cotangents_rows(Q, GQ, MU, LS, RP, LOC, A, V, cbeta, effects, form)
    m = size(Q, 1)
    J = length(effects)
    p = size(cbeta, 2)
    GE, CMU, CLS = zeros(m, J), zeros(m, J), zeros(m, J)
    CL = zeros(m)
    TB = zeros(m, p)
    for b in 1:m
        clambda = 0.0
        for j in 1:J
            i = effects[j]
            precision = exp(-2 * LS[b, j])
            unscale = exp((form[j] - 1) * LS[b, j])
            s = sqrt(V[b, j])
            w = Q[b, i]
            centered = A[b, j] + s * w
            g = GQ[b, i] / s
            gx = g / unscale
            GE[b, j] = gx
            CMU[b, j] = gx * (form[j] - unscale) + g * V[b, j] * precision
            CLS[b, j] = gx * (centered - MU[b, j]) * (form[j] - 1) * unscale +
                        g * precision * V[b, j] * (2 * (A[b, j] - MU[b, j]) + s * w) +
                        (form[j] - 1) + precision * V[b, j]
            clambda = clambda + g * V[b, j] * RP[b, j] * (2 * (A[b, j] - LOC[b, j]) + s * w) + V[b, j] * RP[b, j]
            for k in 1:p
                TB[b, k] = TB[b, k] + g * V[b, j] * RP[b, j] * cbeta[j, k]
            end
        end
        CL[b] = clambda
    end
    (GE, CMU, CLS, CL, TB)
end

# The model's gradient at every row: the effects' from the chain rule, the shared values' with the prior's pullback
# and the location's part taken off.
@traceable function online_model_gradient_rows(GQ, GE, PULLED, TB, effects, shared)
    GX = copy(GQ)
    for b in 1:size(GQ, 1)
        for j in 1:length(effects)
            GX[b, effects[j]] = GE[b, j]
        end
        for k in 1:length(shared)
            i = shared[k]
            GX[b, i] = GQ[b, i] - PULLED[b, i] - TB[b, k]
        end
    end
    GX
end

# Every row in the chart's frame from its model point and the model's log density and gradient there (`into!`): the
# position, the frame density and its gradient. `QE`, `GE`, `TB` and `PULLED` are what `online_rows_cotangents` and the
# prior's pullback give for the rows.
@traceable function online_frame_rows(X, GX, LP, QE, GE, PULLED, TB, LS, V, cm, cL, effects, shared, form)
    m = size(X, 1)
    p = length(shared)
    R = copy(X)
    G = copy(GX)
    F = zeros(m)
    logvol = online_log_volume_rows(LS, V, form)
    for b in 1:m
        for j in 1:length(effects)
            R[b, effects[j]] = QE[b, j]
            G[b, effects[j]] = GE[b, j]
        end
        for k in 1:p
            s = X[b, shared[k]] - cm[k]
            for l in 1:k-1
                s = s - cL[k, l] * R[b, shared[l]]
            end
            R[b, shared[k]] = s / cL[k, k]
        end
        for k in 1:p
            s = 0.0
            for l in k:p
                i = shared[l]
                s = s + cL[l, k] * (GX[b, i] + PULLED[b, i] + TB[b, l])
            end
            G[b, shared[k]] = s
        end
        F[b] = LP[b] + logvol[b]
    end
    (R, F, G)
end

# Whether every row maps into the chart and back: finite both ways, and back within `1e-6 (1 + max |x|)`
# (`chart_sits`).
@traceable function online_sits_test(X, R, BACK)
    ok = true
    worst = 0.0
    top = 0.0
    for b in 1:size(X, 1)
        for i in 1:size(X, 2)
            ok = ok & isfinite(R[b, i]) & isfinite(BACK[b, i])
            worst = max(worst, abs(BACK[b, i] - X[b, i]))
            top = max(top, abs(X[b, i]))
        end
    end
    ok & (worst <= 1e-6 * (1.0 + top))
end

# ---------------------------------------------------------------- the four methods

@kernel online_model_rows_point(RR, GR, FR, cd, cbeta, crho, cm, cL, effects, shared, form, data, prior_rows,
                                pullback_rows) = begin
    Q = online_unwhiten_rows(RR, cm, cL, shared)
    pr = prior_rows(Q, data)
    MU = pr[1]
    LS = pr[2]
    LAMBDA = pr[3]
    theta = online_theta_rows(Q, shared)
    parts = online_parts_rows(MU, LS, LAMBDA, theta, cd, cbeta, crho)
    X = online_to_model_rows(Q, MU, LS, parts[3], parts[4], effects, form)
    GQ = online_chart_gradient_rows(GR, cL, shared)
    cot = online_model_cotangents_rows(Q, GQ, MU, LS, parts[1], parts[2], parts[3], parts[4], cbeta, effects, form)
    pulled = pullback_rows(Q, cot[2], cot[3], cot[4], data)
    GX = online_model_gradient_rows(GQ, cot[1], pulled, cot[5], effects, shared)
    logvol = online_log_volume_rows(LS, parts[4], form)
    LP = FR .- logvol
end

@kernel online_frame_rows_point(X, GX, LP, cd, cbeta, crho, cm, cL, effects, shared, form, data, prior_rows,
                                pullback_rows) = begin
    pr = prior_rows(X, data)
    MU = pr[1]
    LS = pr[2]
    LAMBDA = pr[3]
    theta = online_theta_rows(X, shared)
    rows = online_rows_cotangents(X, GX, MU, LS, LAMBDA, theta, cd, cbeta, crho, effects, form)
    pulled = pullback_rows(X, rows[3], rows[4], rows[5], data)
    parts = online_parts_rows(MU, LS, LAMBDA, theta, cd, cbeta, crho)
    frame = online_frame_rows(X, GX, LP, rows[1], rows[2], pulled, rows[6], LS, parts[4], cm, cL, effects, shared, form)
    R = frame[1]
    F = frame[2]
    G = frame[3]
end

@kernel online_sits_point(X, cd, cbeta, crho, cm, cL, effects, shared, form, data, prior_rows) = begin
    pr = prior_rows(X, data)
    theta = online_theta_rows(X, shared)
    parts = online_parts_rows(pr[1], pr[2], pr[3], theta, cd, cbeta, crho)
    FROM = online_from_model_rows(X, pr[1], pr[2], parts[3], parts[4], effects, form)
    R = online_whiten_rows(FROM, cm, cL, shared)
    Q2 = online_unwhiten_rows(R, cm, cL, shared)
    pr2 = prior_rows(Q2, data)
    theta2 = online_theta_rows(Q2, shared)
    parts2 = online_parts_rows(pr2[1], pr2[2], pr2[3], theta2, cd, cbeta, crho)
    BACK = online_to_model_rows(Q2, pr2[1], pr2[2], parts2[3], parts2[4], effects, form)
    sits = online_sits_test(X, R, BACK)
end

@kernel online_model_points_point(RR, cd, cbeta, crho, cm, cL, effects, shared, form, data, prior_rows) = begin
    Q = online_unwhiten_rows(RR, cm, cL, shared)
    pr = prior_rows(Q, data)
    theta = online_theta_rows(Q, shared)
    parts = online_parts_rows(pr[1], pr[2], pr[3], theta, cd, cbeta, crho)
    X = online_to_model_rows(Q, pr[1], pr[2], parts[3], parts[4], effects, form)
end
