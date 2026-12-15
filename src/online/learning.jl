# Learning rules shared by online_warmup and the resumable entries.
using ReactiveKernels: @traceable

# The newest segment is validation data, never part of its candidate's fit.
@traceable function online_training_weights(w, stamps, now)
    out = copy(w)
    for b in 1:length(w)
        out[b] = stamps[b] < now ? w[b] : 0.0
    end
    out
end

# Whether the chart is refitted after the segment that ends at transition `now`, its last refit at transition `at` (0
# before the first): once the transitions have grown by the share `growth` since then (`OnlineSettings`'
# `refit_growth`), so after every segment while that share is less than a segment, and always with `growth = 0`. The
# refits' rows grow with the transitions, so their total cost stays a fixed multiple of the last one's.
@traceable online_refit_due(now, at, growth) = (growth <= 0.0) | (now >= (1.0 + growth) * at)

# Score the selected chart on the held-out segment, including a retained
# incumbent. Pass NaNs for an absent incumbent. Ties go to the candidate.
@traceable function online_select_chart(effect, population, old_effect, old_population)
    candidate = max(effect, population)
    previous = max(old_effect, old_population)
    taken = isfinite(candidate) & (!isfinite(previous) | (candidate <= previous))
    scored = taken | isfinite(previous)
    (taken, scored, ifelse(taken, effect, old_effect), ifelse(taken, population, old_population))
end

# The standard normal quantile of `p`, with `upper` = 1 - p computed by the caller where it is exact: Wichura's AS 241
# (PPND16, as StatsFuns' `norminvcdf`), relative error about 1e-16 (scipy's `norm.ppf`).
@traceable function online_normal_quantile(p, upper)
    q = p - 0.5
    out = 0.0
    if abs(q) <= 0.425
        r = 0.180625 - q * q
        num = (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r + 6.7265770927008700853e4) * r +
                   4.5921953931549871457e4) * r + 1.3731693765509461125e4) * r + 1.9715909503065514427e3) * r +
                1.3314166789178437745e2) * r + 3.3871328727963666080e0)
        den = (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r + 3.9307895800092710610e4) * r +
                   2.1213794301586595867e4) * r + 5.3941960214247511077e3) * r + 6.8718700749205790830e2) * r +
                4.2313330701600911252e1) * r + 1.0)
        out = q * num / den
    else
        tail = ifelse(q < 0.0, p, upper)
        s = sqrt(-log(tail))
        z = 0.0
        if s < 5.0
            t = s - 1.6
            num = (((((((7.74545014278341407640e-4 * t + 2.27238449892691845833e-2) * t + 2.41780725177450611770e-1) * t +
                       1.27045825245236838258e0) * t + 3.64784832476320460504e0) * t + 5.76949722146069140550e0) * t +
                    4.63033784615654529590e0) * t + 1.42343711074968357734e0)
            den = (((((((1.05075007164441684324e-9 * t + 5.47593808499534494600e-4) * t + 1.51986665636164571966e-2) * t +
                       1.48103976427480074590e-1) * t + 6.89767334985100004550e-1) * t + 1.67638483018380384940e0) * t +
                    2.05319162663775882187e0) * t + 1.0)
            z = num / den
        else
            t = s - 5.0
            num = (((((((2.01033439929228813265e-7 * t + 2.71155556874348757815e-5) * t + 1.24266094738807843860e-3) * t +
                       2.65321895265761230930e-2) * t + 2.96560571828504891230e-1) * t + 1.78482653991729133580e0) * t +
                    5.46378491116411436990e0) * t + 6.65790464350110377720e0)
            den = (((((((2.04426310338993978564e-15 * t + 1.42151175831644588870e-7) * t + 1.84631831751005468180e-5) * t +
                       7.86869131145613259100e-4) * t + 1.48753612908506148525e-2) * t + 1.36929880922735805310e-1) * t +
                    5.99832206555887937690e-1) * t + 1.0)
            z = num / den
        end
        out = ifelse(q < 0.0, -z, z)
    end
    out
end

# A block's means and variances of shared positions and model gradients,
# with one row per independently seeded chain. Serial draws inside a chain
# are averaged, not counted as independent replicates.
@traceable function online_learning_moments(X, GX, mask, shared, n, C)
    p = length(shared)
    out = zeros(C, 4 * p + 1)
    for c in 1:C
        count = 0.0
        for b in (c - 1) * n + 1:c * n
            if mask[b]
                count = count + 1.0
                for k in 1:p
                    x, g = X[b, shared[k]], GX[b, shared[k]]
                    dx = x - out[c, k]
                    dg = g - out[c, p + k]
                    out[c, k] = out[c, k] + dx / count
                    out[c, p + k] = out[c, p + k] + dg / count
                    out[c, 2 * p + k] = out[c, 2 * p + k] + dx * (x - out[c, k])
                    out[c, 3 * p + k] = out[c, 3 * p + k] + dg * (g - out[c, p + k])
                end
            end
        end
        for k in 2*p+1:4*p
            out[c, k] = out[c, k] / max(1.0, count)
        end
        out[c, 4 * p + 1] = count
    end
    out
end

# Student's t quantile with upper tail `upper` at `df` degrees of freedom, `df` a whole number from 1 to `C` (`C` only
# bounds the loops, for the traced forms). The t distribution's tail at whole degrees of freedom has a closed form in
# the angle `phi` with `t = sqrt(df) cot(phi)` (Abramowitz and Stegun 26.7.3 and 26.7.4), increasing in `phi`; the
# quantile is that `phi`'s, by bisection to the last bit: StatsFuns' `tdistinvccdf(df, upper)` to 2e-12.
@traceable function online_t_quantile(upper, df, C)
    odd = false
    for j in 1:C
        odd = ifelse(1.0 * j <= df, !odd, odd)
    end
    lo = 0.0
    hi = 0.5 * 3.141592653589793
    for iteration in 1:100
        phi = 0.5 * (lo + hi)
        c = sin(phi)
        s = cos(phi)
        # odd df: c + (2/3) c^3 + (2 4)/(3 5) c^5 + ... up to c^(df - 2); even df: 1 + (1/2) c^2 + (1 3)/(2 4) c^4 + ...
        # up to c^(df - 2)
        odd_sum = 0.0
        odd_term = c
        even_sum = 0.0
        even_term = 1.0
        for j in 1:C
            odd_sum = odd_sum + ifelse(2.0 * j + 1.0 <= df, odd_term, 0.0)
            even_sum = even_sum + ifelse(2.0 * j <= df, even_term, 0.0)
            odd_term = odd_term * c * c * (2.0 * j) / (2.0 * j + 1.0)
            even_term = even_term * c * c * (2.0 * j - 1.0) / (2.0 * j)
        end
        tail = ifelse(odd, (phi - s * odd_sum) / 3.141592653589793, 0.5 * (1.0 - s * even_sum))
        hi = ifelse(tail > upper, phi, hi)
        lo = ifelse(tail > upper, lo, phi)
    end
    phi = 0.5 * (lo + hi)
    sqrt(df) * cos(phi) / sin(phi)
end

# Compare to the last reference block, keeping it until exploration changes.
# Paired chain differences estimate the uncertainty of a change. Spreads
# around the common mean are compared as log ratios: raw second-moment
# differences can hide even a large contraction behind their squared tails.
# Bonferroni's 1% threshold covers positions, gradients, means and spreads.
# This is an adaptation diagnostic, not a posterior convergence claim.
@traceable function online_learning_shift(reference, current)
    C = size(current, 1)
    q = div(size(current, 2) - 1, 2)
    paired = 0.0
    new_chain = false
    for c in 1:C
        old_ok = reference[c, 2 * q + 1] > 0.0
        new_ok = current[c, 2 * q + 1] > 0.0
        paired = paired + ifelse(old_ok & new_ok, 1.0, 0.0)
        new_chain = new_chain | (new_ok & !old_ok)
    end
    tested = (q == 0) | (paired >= 2.0)
    shifted = new_chain
    upper = 0.01 / (4.0 * max(1, q))
    # The paired differences' t statistic against Student's t at paired - 1
    # degrees of freedom, exact however few the chains (`online_t_quantile`).
    df = max(1.0, paired - 1.0)
    critical = online_t_quantile(upper, df, C)
    for k in 1:q
        anchor = 0.0
        for c in 1:C
            if (reference[c, 2*q+1] > 0.0) & (current[c, 2*q+1] > 0.0)
                anchor = anchor + 0.5 * (reference[c, k] + current[c, k]) / max(1.0, paired)
            end
        end
        for moment in 1:2
            delta, squares = 0.0, 0.0
            for c in 1:C
                if (reference[c, 2*q+1] > 0.0) & (current[c, 2*q+1] > 0.0)
                    a = current[c, k] - reference[c, k]
                    before = reference[c, q+k] + (reference[c, k] - anchor)^2
                    after = current[c, q+k] + (current[c, k] - anchor)^2
                    v = moment == 1 ? a : log(max(after, 1e-300)) - log(max(before, 1e-300))
                    delta = delta + v
                    squares = squares + v * v
                end
            end
            mean = delta / max(1.0, paired)
            variance = max(0.0, squares - delta * mean) / df
            floor = moment == 1 ? 1e-20 * (1.0 + anchor * anchor) : 1e-20
            moved = !isfinite(mean) | (mean * mean > max(floor, critical * critical * variance / max(1.0, paired)))
            shifted = shifted | (tested & moved)
        end
    end
    (shifted, tested)
end

# A host may supply the carried entry's inputs independently of the saved-draw fit.
@traceable function online_carried_metric(saved_mass, saved_valid, dim)
    mass = ones(dim)
    applied = 0
    if (length(saved_mass) == dim) & (length(saved_valid) == dim)
        for k in 1:dim
            if saved_valid[k] & (saved_mass[k] > 0.0) & isfinite(saved_mass[k])
                mass[k] = saved_mass[k]
                applied = applied + 1
            end
        end
    end
    (mass, applied)
end

# Per-coordinate standard score-matching loss `mean((z_i + g_{z,i})^2)` on coordinates × draws (`d × M`)
# under the inverse mass matrix `diag(√D) * (I + U * diag(S - 1) * U') * diag(√D)` and origin shift `centre`:
# `y = (r - centre) / √D`, `h = √D * g`, `z = y + U ((S^(-1/2) - 1) .* (U' y))`,
# `g_z = h + U ((S^(1/2) - 1) .* (U' h))`. `directions` (`d × k`, `k = 0` for diagonal/unit) has orthonormal
# active columns and zero inactive columns whose `variances` entry is 1. Returns `NaN` per coordinate when `M == 0`.
@traceable function online_metric_column_loss(R, G, centre, inverse_mass, directions, variances)
    d = size(R, 1)
    M = size(R, 2)
    k = size(directions, 2)
    loss = zeros(d)
    if M == 0
        for i in 1:d
            loss[i] = NaN
        end
    else
        sd = zeros(d)
        inv_sd = zeros(d)
        for i in 1:d
            s = sqrt(inverse_mass[i])
            sd[i] = s
            inv_sd[i] = 1.0 / s
        end
        cz = zeros(k)
        cg = zeros(k)
        for l in 1:k
            sv = sqrt(variances[l])
            cz[l] = 1.0 / sv - 1.0
            cg[l] = sv - 1.0
        end
        y = zeros(d)
        h = zeros(d)
        w = zeros(k)
        for b in 1:M
            for i in 1:d
                y[i] = (R[i, b] - centre[i]) * inv_sd[i]
                h[i] = G[i, b] * sd[i]
            end
            for l in 1:k
                ay = 0.0
                ah = 0.0
                for i in 1:d
                    u = directions[i, l]
                    ay = ay + u * y[i]
                    ah = ah + u * h[i]
                end
                w[l] = cz[l] * ay + cg[l] * ah
            end
            for i in 1:d
                v = y[i] + h[i]
                for l in 1:k
                    v = v + directions[i, l] * w[l]
                end
                loss[i] = loss[i] + v * v
            end
        end
        for i in 1:d
            loss[i] = loss[i] / M
        end
    end
    loss
end
