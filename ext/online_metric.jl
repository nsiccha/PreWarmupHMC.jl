# The metric the chains run with, under a chart and before one: a diagonal plus a few directions, fitted from
# weighted rows of positions and their gradients in the coordinates NUTS runs in (the model's own before the first
# chart, the chart's frame after). Its inverse is `D^½ (I + U (S − 1) Uᵀ) D^½`: `D` the diagonal (Batch-and-Match's
# `sqrt(var x / var g)` per coordinate, `online_diagonal_fit`), `U` (d × k) orthonormal directions in the frame
# scaled by `D` and `S` the variances along them there (1 where no direction is taken). First-order only: draws and
# gradients, no Hessian. Written on single elements, as online_entry_helpers.jl, so that it emits to portable C++.

# The few directions of the metric for rows `X` (N × d, one row a point) and their gradients `GX` with weights `w`,
# in the frame scaled by the diagonal `D` (`y = (x − x̄) / √D`, `h = (g − ḡ) √D`, weighted means). The candidates are
# the `m = min(2k, L)` leading eigenvectors of the scaled rows' weighted covariance and the `m` of the scaled
# gradients' (a range finder with the random matrix `omega`, d × L, two power iterations, as
# `few_effects_fit_features`), those of positive eigenvalue only. Only the leading ones: with every eigenvector a
# candidate, the greedy choice takes directions of extreme ratio that carry little of either variance (on a real
# model's gradients, 8 directions then left the stiffness at 414 of the diagonal's 440, against 157 from the leading
# 16). Up to `k` directions are taken greedily, each orthogonal to those taken before: the one whose variance
# `sd(v·y) / sd(v·h)` (Batch-and-Match's along `v`; 1 where `D` already fits) is furthest from 1, as long as that is
# beyond `exp(threshold)` either way. A direction in which the rows or their gradients do not vary has no such ratio and
# is not taken. Fewer rows than coordinates always leave some, as the starting points do, and there `v'Y'Yv` is not 0
# but its rounding error, of either sign: `online_varies` tells the two apart. All of it is computed in the span of the
# 2m candidates (their Gram matrix and the rows' covariances there), so a fit reads the rows once. Returns
# `(U, S, count)`: `U` (d × k) with `count` orthonormal columns and zero ones after, `S` (k) their variances and 1 after.
@traceable function online_metric_directions(X, GX, w, D, omega, k, threshold)
    d = size(X, 2)
    m = min(2 * k, size(omega, 2))
    scaled = online_scaled_rows(X, GX, w, D)
    Y = scaled[1]
    H = scaled[2]
    have = scaled[3]
    # the candidates: the m leading eigenvectors of Y'Y, then the m of H'H (columns of C), and whether each has a
    # positive eigenvalue
    cy = online_metric_candidates(Y, omega, m)
    ch = online_metric_candidates(H, omega, m)
    C = zeros(d, 2 * m)
    pos = zeros(2 * m)
    for l in 1:m
        pos[l] = cy[2][l]
        pos[m + l] = ch[2][l]
        for i in 1:d
            C[i, l] = cy[1][i, l]
            C[i, m + l] = ch[1][i, l]
        end
    end
    # the rows' covariances and the candidates' Gram matrix in the candidates' span
    YC = Y * C
    HC = H * C
    Ay = YC' * YC
    Ah = HC' * HC
    Gc = C' * C
    n = 2 * m
    A = zeros(n, k)
    S = ones(k)
    used = zeros(n)
    count = 0
    active = have
    for t in 1:k
        best = 0.0
        at = 0
        ratio_at = 1.0
        abest = zeros(n)
        for j in 1:n
            if (pos[j] > 0.0) & (used[j] == 0.0)
                a = zeros(n)
                a[j] = 1.0
                # Gram–Schmidt against the directions taken, in the candidates' inner product
                for s in 1:k
                    if s <= count
                        proj = 0.0
                        for p in 1:n
                            for q in 1:n
                                proj = proj + A[p, s] * Gc[p, q] * a[q]
                            end
                        end
                        for p in 1:n
                            a[p] = a[p] - proj * A[p, s]
                        end
                    end
                end
                nrm2 = 0.0
                vy = 0.0
                vh = 0.0
                size2 = 0.0
                for p in 1:n
                    size2 = size2 + a[p] * a[p]
                    for q in 1:n
                        nrm2 = nrm2 + a[p] * Gc[p, q] * a[q]
                        vy = vy + a[p] * Ay[p, q] * a[q]
                        vh = vh + a[p] * Ah[p, q] * a[q]
                    end
                end
                usable = (nrm2 > 1e-8) & online_varies(vy, size2, cy[3]) & online_varies(vh, size2, ch[3])
                nrm = sqrt(ifelse(usable, nrm2, 1.0))
                ratio = sqrt(ifelse(usable, vy / ifelse(usable, vh, 1.0), 1.0))
                loss = ifelse(usable & isfinite(ratio) & (ratio > 0.0), abs(log(ratio)), 0.0)
                if loss > best
                    best = loss
                    at = j
                    ratio_at = ratio
                    for p in 1:n
                        abest[p] = a[p] / nrm
                    end
                end
            end
        end
        take = active & (at > 0) & (best > threshold)
        if take
            count = count + 1
            used[at] = 1.0
            S[count] = ratio_at
            for p in 1:n
                A[p, count] = abest[p]
            end
        end
        active = take
    end
    U = C * A
    (U, S, count)
end

# Whether the quadratic form `variance` = a'Aa of a covariance A with the largest eigenvalue `top` is more than its own
# rounding error, which is of the order of eps() * top * a'a (`size2` = a'a).
@traceable online_varies(variance, size2, top) = (top > 0.0) & (variance > 1e-12 * top * size2)

# The leading eigenvalues and eigenvectors of M'M (M: N × d) by a range finder with the random matrix `omega` (d × L)
# and two power iterations, as `few_effects_fit_features`: `(ev, V)`, the L values (unordered) and their vectors
# (d × L, columns in the same order).
@traceable function online_range_eigen(M, omega)
    QR = rk_try_qr(M' * (M * omega))
    Q = QR[1]
    for it in 1:2
        QR = rk_try_qr(M' * (M * Q))
        Q = QR[1]
    end
    MQ = M * Q
    eig = rk_try_symmetric_eigen(MQ' * MQ)
    (eig[1], Q * eig[2])
end

# The `m` leading eigenvectors of M'M, largest first (`online_range_eigen`; L ≥ m, the columns beyond m make the
# leading m more accurate): `(V, positive, top)`, V (d × m) the vectors, `positive[l]` 1 where the eigenvalue is above
# 1e-12 of the largest (and that is positive), 0 otherwise, and `top` the largest eigenvalue.
@traceable function online_metric_candidates(M, omega, m)
    re = online_range_eigen(M, omega)
    ev = re[1]
    top = online_maximum(ev)
    V = few_leading(ev, re[2], m)
    evs = online_leading_values(ev, m)
    positive = zeros(m)
    for l in 1:m
        positive[l] = ifelse((top > 0.0) & (evs[l] > 1e-12 * top), 1.0, 0.0)
    end
    (V, positive, top)
end

# The `m` largest of the values `ev`, largest first, in the order `few_leading` takes their vectors.
@traceable function online_leading_values(ev, m)
    n = length(ev)
    taken = zeros(n)
    out = zeros(m)
    for l in 1:m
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
        out[l] = ev[best]
    end
    out
end

# The rows `X` (N × d) and their gradients `GX`, centred at their means under the weights `w` (negative ones count
# as 0) and scaled by the diagonal `D`, each row times `sqrt(w / Σw)`: `(Y, H, have)` with `Y = (x − x̄) / √D` and
# `H = (g − ḡ) √D` row by row, so that `Y'Y` and `H'H` are the weighted covariances, and `have` whether any weight
# is positive (without, the rows are all zero).
@traceable function online_scaled_rows(X, GX, w, D)
    N = size(X, 1)
    d = size(X, 2)
    W = 0.0
    for b in 1:N
        W = W + max(w[b], 0.0)
    end
    have = W > 0.0
    W1 = ifelse(have, W, 1.0)
    mx = zeros(d)
    mg = zeros(d)
    for i in 1:d
        sx = 0.0
        sg = 0.0
        for b in 1:N
            wb = max(w[b], 0.0)
            sx = sx + ifelse(wb > 0.0, wb * X[b, i], 0.0)
            sg = sg + ifelse(wb > 0.0, wb * GX[b, i], 0.0)
        end
        mx[i] = sx / W1
        mg[i] = sg / W1
    end
    Y = zeros(N, d)
    H = zeros(N, d)
    for b in 1:N
        sw = sqrt(max(w[b], 0.0) / W1)
        for i in 1:d
            s = sqrt(D[i])
            Y[b, i] = ifelse(sw > 0.0, sw * (X[b, i] - mx[i]) / s, 0.0)
            H[b, i] = ifelse(sw > 0.0, sw * (GX[b, i] - mg[i]) * s, 0.0)
        end
    end
    (Y, H, have)
end

# The stiffness of the metric `(D, U, S)` on the rows `X` (N × d) and their gradients `GX` with weights `w`: in the
# metric's coordinates `z = A⁻¹ (x − x̄)` with `A = D^½ (I + U (S^½ − 1) Uᵀ)`, where the gradient is `g_z = Aᵀ g`,
# `sqrt(λmax cov z · λmax cov g_z)`: the widest scale the step's trajectory must cross times the largest average
# curvature its step size must resolve. It is 1 for a Gaussian and a metric that fits it, and no smaller than the
# square root of the largest eigenvalue of `cov(x)^½ cov(g) cov(x)^½` for any linear map. First-order only; both
# largest eigenvalues by the range finder with `omega` (d × L). `U` (d × k) has orthonormal columns or zero ones,
# whose `S` is 1. `NaN` without any positive weight.
@traceable function online_metric_stiffness(X, GX, w, D, U, S, omega)
    N = size(X, 1)
    d = size(X, 2)
    k = size(U, 2)
    scaled = online_scaled_rows(X, GX, w, D)
    Y = scaled[1]
    H = scaled[2]
    # z = y + U ((S^-½ − 1) .* (Uᵀ y)) and g_z = h + U ((S^½ − 1) .* (Uᵀ h)), row by row
    YU = Y * U
    HU = H * U
    Z = copy(Y)
    GZ = copy(H)
    for b in 1:N
        for l in 1:k
            cz = (1 / sqrt(S[l]) - 1) * YU[b, l]
            cg = (sqrt(S[l]) - 1) * HU[b, l]
            for i in 1:d
                Z[b, i] = Z[b, i] + U[i, l] * cz
                GZ[b, i] = GZ[b, i] + U[i, l] * cg
            end
        end
    end
    lz = online_maximum(online_range_eigen(Z, omega)[1])
    lg = online_maximum(online_range_eigen(GZ, omega)[1])
    ifelse(scaled[3], sqrt(max(lz, 0.0) * max(lg, 0.0)), online_nan(0.0))
end

# The number of columns of the range finder's random matrix for `k` directions in `d` coordinates: the 2k candidates
# of each covariance and 8 more.
@traceable online_metric_width(d, k) = min(2 * k + 8, d)

# Evaluate all competitors on exactly the same fresh, in-bulk rows. A tied score keeps
# the current metric. Among improvements a simpler metric wins a tie. A collapsed
# segment (zero spread in positions or gradients) supplies no evidence for a change.
# Returns the selected D, U, S, winner (0 current, 1 unit, 2 diagonal, 3 with
# directions), and the four stiffness scores in that order.
@traceable function online_metric_select(X, GX, watched, D, U, S, diagonal, directions, variances, omega)
    k = size(U, 2)
    d = size(X, 2)
    unit = ones(d)
    zero_U = zeros(d, k)
    ones_S = ones(k)
    w = zeros(length(watched))
    for b in 1:length(watched)
        w[b] = ifelse(watched[b], 1.0, 0.0)
    end
    scores = fill(online_nan(0.0), 4)
    winner = 0
    if online_count_positive(w) >= 2
        scores[1] = online_metric_stiffness(X, GX, w, D, U, S, omega)
        scores[2] = online_metric_stiffness(X, GX, w, unit, zero_U, ones_S, omega)
        scores[3] = online_metric_stiffness(X, GX, w, diagonal, zero_U, ones_S, omega)
        if k > 0
            scores[4] = online_metric_stiffness(X, GX, w, diagonal, directions, variances, omega)
        end
        best = scores[1]
        for j in 2:4
            score = scores[j]
            if isfinite(score) & (score > 0.0) & (score < best)
                best = score
                winner = j - 1
            end
        end
    end
    next_D = copy(D)
    next_U = copy(U)
    next_S = copy(S)
    if winner > 0
        for i in 1:d
            next_D[i] = ifelse(winner == 1, 1.0, diagonal[i])
        end
        for l in 1:k
            next_S[l] = ifelse(winner == 3, variances[l], 1.0)
            for i in 1:d
                next_U[i, l] = ifelse(winner == 3, directions[i, l], 0.0)
            end
        end
    end
    (next_D, next_U, next_S, winner, scores)
end

# Fit a candidate using positive weights only. Before a second row there is no
# covariance estimate. Leave the identity in place, including the inactive columns.
@traceable function online_metric_fit(X, GX, w, omega, k, threshold)
    fit = online_diagonal_fit(X, GX, w)
    rows = online_count_positive(w)
    U = zeros(size(X, 2), k)
    S = ones(k)
    if (k > 0) & (rows >= 2)
        candidate = online_metric_directions(X, GX, w, fit[2], omega, k, threshold)
        U = copy(candidate[1])
        S = copy(candidate[2])
    end
    (fit[1], fit[2], U, S, rows)
end

# The window already contains the new segment. Remove its rows from both fits.
# WX and NX (and their gradients) must be expressed in the same frame.
@traceable function online_metric_refit(WX, WGX, w, stamps, now, NX, NGX, watched, D, U, S, omega, threshold)
    train = online_training_weights(w, stamps, now)
    k = size(U, 2)
    out = (copy(D), copy(U), copy(S), 0, fill(online_nan(0.0), 4))
    if (online_count_positive(train) >= 2) & (online_count(watched) >= 2)
        fit = online_metric_fit(WX, WGX, train, omega, k, threshold)
        out = online_metric_select(NX, NGX, watched, D, U, S, fit[2], fit[3], fit[4], omega)
    end
    out
end

# Two chart fits can return the very same control. Only a different frame
# invalidates the stored metric and calls for a new step-size search.
@traceable function online_frame_changed(control, candidate)
    changed = false
    for i in 1:length(control)
        changed = changed | (control[i] != candidate[i])
    end
    changed
end

# Apply the bulk cut in model coordinates, before any change in log volume.
# Even when the chart may learn from a wider band, the metric uses bulk rows.
@traceable function online_metric_bulk(w, WLP, watched, NLP, edge)
    weights = copy(w)
    mask = copy(watched)
    for i in 1:length(w)
        weights[i] = ifelse(WLP[i] >= edge, w[i], 0.0)
    end
    for i in 1:length(watched)
        mask[i] = watched[i] & (NLP[i] >= edge)
    end
    (weights, mask)
end

# Called after the chart decision, with window and watched rows mapped through
# the *same* accepted control. A metric from another frame has no meaning here.
# Start the comparison from identity in that case, even without usable evidence.
@traceable function online_metric_update(WX, WGX, WLP, w, stamps, now, NX, NGX, NLP, watched, D, U, S, changed)
    d = length(D)
    k = length(S)
    base_D = copy(D)
    base_U = copy(U)
    base_S = copy(S)
    if changed
        base_D = ones(d)
        base_U = zeros(d, k)
        base_S = ones(k)
    end
    weights = copy(w)
    mask = copy(watched)
    for i in 1:length(w)
        if w[i] > 0.0
            weights[i] = ifelse(online_row_finite(WX, WGX, WLP, i), w[i], 0.0)
        end
    end
    for i in 1:length(watched)
        mask[i] = watched[i] & online_row_finite(NX, NGX, NLP, i)
    end
    omega = few_omega(d, online_metric_width(d, k))
    selected = online_metric_refit(WX, WGX, weights, stamps, now, NX, NGX, mask,
                                   base_D, base_U, base_S, omega, log(1.5))
    (selected[1], selected[2], selected[3], changed | (selected[4] > 0))
end

# `online_metric_update` of window rows in a chart's frame as the `frame_rows` binding gives them: `frame` is
# `(R, F, G)`, the rows' positions, log densities and gradients there.
@traceable function online_metric_update_framed(frame, w, stamps, now, NX, NGX, NLP, watched, D, U, S, changed)
    online_metric_update(frame[1], frame[3], frame[2], w, stamps, now, NX, NGX, NLP, watched, D, U, S, changed)
end

# Validate a first-stage estimate before it becomes mutable sampler state.
# Inactive columns are zero with unit variance. Active directions must be
# orthonormal for the momentum transform to invert the velocity transform.
function online_metric_seed(metric, d, rank)
    k = min(d, rank)
    (; centre, inverse_mass, directions, variances, rows) = metric
    size(centre) == (d,) && size(inverse_mass) == (d,) &&
        size(directions) == (d, k) && size(variances) == (k,) ||
        throw(DimensionMismatch("expected a metric for $d coordinates and $k directions"))
    rows isa Integer && rows >= 0 || throw(ArgumentError("metric.rows must be a nonnegative integer"))
    c, D = collect(Float64, centre), collect(Float64, inverse_mass)
    U, S = collect(Float64, directions), collect(Float64, variances)
    positive(v) = isfinite(v) && v > 0
    all(isfinite, c) && all(isfinite, U) && all(positive, D) && all(positive, S) ||
        throw(ArgumentError("expected finite metric values and positive diagonal and variances"))
    for j in 1:k
        u = view(U, :, j)
        iszero(u) && S[j] == 1 && continue
        abs(dot(u, u) - 1) <= 1e-8 && all(i -> abs(dot(u, view(U, :, i))) <= 1e-8, 1:j-1) ||
            throw(ArgumentError("active metric directions must be orthonormal"))
    end
    (; uncharted_centre = c, uncharted_var = copy(D), uncharted_rows = Int(rows),
       inverse_mass = D, metric_directions = U, metric_variances = S)
end
