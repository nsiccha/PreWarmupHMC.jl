# The few-directions family's shared block. Small charts retain the exact dense layout.
# For wide charts the location is e + A (P' theta). Store [A; P] as B, so the same
# projections serve every cell and level. The factor of the shared Gaussian has a
# separate basis learned from gradients *after* fitting those locations.
@eval @traceable few_wide(p) = p > $(PreWarmupHMC.DENSE_SHARED_LIMIT)
@traceable few_predictors(J, p) = ifelse(few_wide(p), min(64, J), p)
@traceable few_slope_rows(J, p) = ifelse(few_wide(p), J + p, J)
@traceable few_slope_length(J, p) = few_slope_rows(J, p) * few_predictors(J, p)
@traceable few_factor_columns(p) = ifelse(few_wide(p), 2 + 8, p)
@traceable few_factor_length(p) = p * few_factor_columns(p)
@traceable few_scale_index(k, p) = ifelse(few_wide(p), k, (k - 1) * p + k)

# Sketch effect scores against the shared coordinates' standardized residual
# x/s + s*g. Independent Gaussian coordinates then contribute no noise. The
# position term has zero population cross moment with the effect score by
# integration by parts. Centre the sketch and undo the scaling after thin QR.
# The residual and cross moment need neither an N by p copy nor a J by p array.
@traceable function few_projection(T, GX, shared, G, S, w)
    p = size(T, 2)
    J = size(G, 2)
    N = size(T, 1)
    r = few_predictors(J, p)
    P = zeros(p, ifelse(few_wide(p), r, 0))
    if few_wide(p)
        score = zeros(N, J)
        for j in 1:J
            for b in 1:N
                score[b, j] = G[b, j] / S[b, j]
            end
        end
        Y = score * few_omega(J, r)
        W = sum(w)
        for l in 1:r
            m = 0.0
            for b in 1:N
                m = m + w[b] * Y[b, l]
            end
            for b in 1:N
                Y[b, l] = w[b] * (Y[b, l] - m / W)
            end
        end
        spread = ones(p)
        for k in 1:p
            m = 0.0
            for b in 1:N
                m = m + w[b] * T[b, k]
            end
            v = 0.0
            for b in 1:N
                diff = T[b, k] - m / W
                v = v + w[b] * diff * diff
            end
            spread[k] = ifelse(v > 0.0, sqrt(v / W), 1.0)
        end
        cross = zeros(p, r)
        for k in 1:p
            residual = zeros(N)
            for b in 1:N
                residual[b] = T[b, k] / spread[k] + GX[b, shared[k]] * spread[k]
            end
            for l in 1:r
                v = 0.0
                for b in 1:N
                    v = v + residual[b] * Y[b, l]
                end
                cross[k, l] = v
            end
        end
        Q = rk_try_qr(cross)[1]
        for l in 1:r
            for k in 1:p
                P[k, l] = Q[k, l] / spread[k]
            end
        end
    end
    P
end

@traceable few_design(T, P) = few_wide(size(T, 2)) ? T * P : T

@traceable function few_slopes(A, P)
    J = size(A, 1)
    p = size(P, 1)
    B = zeros(few_slope_rows(J, p), size(A, 2))
    for l in 1:size(A, 2)
        for j in 1:J
            B[j, l] = A[j, l]
        end
    end
    for l in 1:size(P, 2)
        for k in 1:p
            B[J + k, l] = P[k, l]
        end
    end
    B
end

# The slopes of a wide chart have the predictors' matrix P below them (`few_slopes`): the predictors are P'theta. In
# a narrow chart they are the shared values themselves. (The slices are copies of P: C++ has no view of some rows.)
@traceable few_predict(theta, B, J) = size(B, 1) == J ? copy(theta) : B[J+1:size(B, 1), :]' * theta

# A copy in both arms: a prepared gradient keeps the storage of an array its helper returns only if `zeros` or `copy` made it.
@traceable few_pull_slopes(B, J, v) = size(B, 1) == J ? copy(v) : copy(B[J+1:size(B, 1), :] * v)

# The pullback of the slopes' part of the effects' location (`few_parts`).
@traceable function few_slope_cotangents(B, cbar)
    out = zeros(size(B, 2))
    for l in 1:size(B, 2)
        out[l] = dot(view(B, 1:length(cbar), l), cbar)
    end
    out
end

# L = diag(a) (I + U diag(s - 1) U'). Store a, the orthonormal directions U,
# then s (unit scale on unused columns). The same symmetric update with 1/s
# is the inverse. Use the existing first-order fit in the chart coordinates.
@traceable function few_shared_fit(T, Gt, w, sigma)
    p = size(T, 2)
    if few_wide(p)
        cols = few_factor_columns(p)
        k = cols - 2
        fit = online_metric_fit(T, Gt, w, few_omega(p, online_metric_width(p, k)), k, log(1.5))
        L = zeros(p, cols)
        for i in 1:p
            L[i, 1] = sqrt(fit[2][i])
        end
        for l in 1:k
            L[l, cols] = exp(0.5 * sigma * log(fit[4][l]))
            for i in 1:p
                L[i, l + 1] = fit[3][i, l]
            end
        end
        out = (fit[1], L)
    else
        out = few_gaussian(T, Gt, w, sigma)
    end
    out
end

# Forward and inverse-transpose scale last. Transpose and inverse scale first.
@traceable function few_factor_apply(v, L, inverse, scale_first)
    p = length(v)
    cols = size(L, 2)
    x = copy(v)
    for i in 1:p
        if scale_first
            x[i] = ifelse(inverse, v[i] / L[i, 1], v[i] * L[i, 1])
        end
    end
    y = copy(x)
    for l in 1:cols-2
        z = 0.0
        for i in 1:p
            z = z + x[i] * L[i, l + 1]
        end
        z = z * (ifelse(inverse, 1.0 / L[l, cols], L[l, cols]) - 1.0)
        for i in 1:p
            y[i] = y[i] + z * L[i, l + 1]
        end
    end
    for i in 1:p
        if !scale_first
            y[i] = ifelse(inverse, y[i] / L[i, 1], y[i] * L[i, 1])
        end
    end
    y
end
