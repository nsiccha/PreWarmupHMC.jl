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
    z = online_normal_quantile(1.0 - upper, upper)
    # Small numbers of independent chains need a wider threshold than the
    # normal limit. These are the first two Student-t quantile corrections.
    df = max(1.0, paired - 1.0)
    critical = z + (z^3 + z) / (4.0 * df) + (5.0 * z^5 + 16.0 * z^3 + 3.0 * z) / (96.0 * df * df)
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
