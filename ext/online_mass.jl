# Chains stranded in a region of negligible posterior mass, for the look (online_entries.jl): WarmupHMC's
# `max_admitted_log_mass_gap` (its src/completion_warmup_mcmc.jl, `_log_mass_estimate`, `_mass_jackknife`,
# `_volume_bias` and `_low_mass`), written once for every target. test/test_online_mass.jl holds the numbers to
# WarmupHMC's own functions.
#
# A chain in a minor mode keeps as many draws as the others, so it counts, and the counted chains then never agree.
# Its score is the mean model-frame log density of its draws plus the log of the volume they cover, the sum of the log
# marginal standard deviations. That is an estimate of the log posterior mass of the region the chain explores, up to a
# constant all chains share. The volume ignores correlations between coordinates, which is why the cutoff is wide
# (`PreWarmupHMC.LOG_MASS_GAP`).
#
# NaN stands for WarmupHMC's `nothing`: a score or an error that the draws cannot give. Every array has a size fixed by
# the store's, of which the first entries are read.

# How many combined standard errors a gap must exceed besides the cutoff, and the fewest blocks an error takes. The
# constants here are integers because the C++ emitter inlines a global integer and refuses any other global number.
const LOG_MASS_GAP_STANDARD_ERRORS = 4
const LOG_MASS_BLOCKS = 8
# A score needs more draws than this.
const LOG_MASS_DRAWS = 10
# The most lags of an autocorrelation, MCMCDiagnosticTools' default.
const LOG_MASS_LAGS = 250

# Whether a look judges masses: not with the check switched off (`Inf`), nor in a daily update whose carried draws
# count, which has an end rule of its own.
@traceable online_mass_judged(cutoff, ess_carried) = isfinite(cutoff) & (ess_carried <= 0.0)

# The correlation time of `x[1:n]`: 1 for a constant series, `Inf` where the effective sample size is no number, which
# leaves the chain without a standard error. The effective sample size is MCMCDiagnosticTools' default `ess` of kind
# `:basic`, as in WarmupHMC: the series cut in two, and the autocorrelations up to lag 250 summed in pairs, each pair
# above 0 and at most the one before it, plus the one at the next even lag if it is above 0.
# ReactiveKernelMethods' `effective_sample_size` is that rule from 0.1.95 on and another one before, so the sum is
# written out here while this package admits earlier versions.
@traceable function online_mass_time(x, n)
    h = div(n, 2)
    halves = zeros(length(x))
    lowest = Inf
    highest = -Inf
    for i in 1:n
        lowest = ifelse(x[i] < lowest, x[i], lowest)            # skips a NaN on every target, which `min` does not
        highest = ifelse(x[i] > highest, x[i], highest)
    end
    for i in 1:h
        halves[i] = x[i]
        halves[h + i] = x[n - h + i]
    end
    stats = chain_variances(halves, 2, h)
    within = stats[1]
    estimator = stats[2]
    means = stats[3]
    last_lag = min(LOG_MASS_LAGS, h - 4)
    running = 2.0 - (within - chain_autocovariance(halves, 2, h, means, 1)) / estimator     # lags 0 and 1
    total = running
    at = 2                                                      # the even lag after the last pair counted
    going = true
    for i in 1:div(LOG_MASS_LAGS, 2)
        going = going & (2 * i < last_lag - 1)
        if going
            even = 1.0 - (within - chain_autocovariance(halves, 2, h, means, 2 * i)) / estimator
            odd = 1.0 - (within - chain_autocovariance(halves, 2, h, means, 2 * i + 1)) / estimator
            pair = even + odd
            going = pair > 0.0
            running = ifelse(going & (pair < running), pair, running)
            total = ifelse(going, total + running, total)
            at = ifelse(going, 2 * i + 2, at)
        end
    end
    single = 0.0
    if last_lag > 1
        rho = 1.0 - (within - chain_autocovariance(halves, 2, h, means, at)) / estimator
        single = ifelse(rho > 0.0, rho, 0.0)
    end
    # at least 1 / log10 of the number of draws, as in Stan's estimator
    tau = max(2.0 * total + single - 1.0, 2.302585092994046 / log(2.0 * h))
    time = ifelse((h > 4) & isfinite(estimator) & isfinite(total) & isfinite(single), max(1.0, n * tau / (2 * h)), Inf)
    ifelse(highest > lowest, time, 1.0)
end

# The score of chain `c` of `C` from its first `n` stored draws (`KS`, their log densities `KF`), its block jackknife
# standard error, and the ceiling no weighting of these draws can exceed: `(log_mass, se, ceiling)`.
#
# - Autocorrelation biases the volume low, by about twice as much in half of the draws. The log variance over all draws
#   less its mean over the two halves estimates that bias, at most log 2 a coordinate (`_volume_bias`).
# - The error deletes contiguous blocks from the whole score, each at least two correlation times and `sqrt(n)` long,
#   because the coordinates and the density fluctuate together. Fewer than eight blocks give none.
# - The ceiling takes the largest log density for the mean, and half of each coordinate's range for its deviation.
@traceable function online_chain_mass(KS, KF, c, n, C)
    d = size(KS, 1)
    capacity = div(length(KF), C)
    offset = (c - 1) * capacity
    m = div(n, 2)
    mu = zeros(d)
    m2 = zeros(d)
    mu_first = zeros(d)
    m2_first = zeros(d)
    mu_last = zeros(d)
    m2_last = zeros(d)
    low = fill(Inf, d)
    high = fill(-Inf, d)
    lp = zeros(capacity)
    total = 0.0
    top = -Inf
    for j in 1:n
        f = KF[offset + j]
        lp[j] = f
        total = total + f
        top = max(top, f)
        for k in 1:d
            y = KS[k, offset + j]
            step = y - mu[k]
            mu[k] = mu[k] + step / j
            m2[k] = m2[k] + step * (y - mu[k])
            if j <= m
                step_first = y - mu_first[k]
                mu_first[k] = mu_first[k] + step_first / j
                m2_first[k] = m2_first[k] + step_first * (y - mu_first[k])
            end
            if j > n - m
                step_last = y - mu_last[k]
                mu_last[k] = mu_last[k] + step_last / (j - (n - m))
                m2_last[k] = m2_last[k] + step_last * (y - mu_last[k])
            end
            low[k] = min(low[k], y)
            high[k] = max(high[k], y)
        end
    end
    mean_lp = total / n
    varies = true
    volume = 0.0
    bias = 0.0
    widest = 0.0
    for k in 1:d
        varies = varies & (m2[k] > 0.0)
        whole = log(m2[k] / (n - 1))
        growth = whole - (log(m2_first[k] / (m - 1)) + log(m2_last[k] / (m - 1))) / 2
        volume = volume + whole / 2
        bias = bias + min(growth, 0.6931471805599453)
        widest = widest + log((high[k] - low[k]) / 2)
    end
    score = mean_lp + volume + bias / 2
    log_mass = NaN
    se = NaN
    ceiling = NaN
    if varies & isfinite(score) & (n > LOG_MASS_DRAWS)
        log_mass = score
        ceiling = max(score, top + widest + d * log(n / (n - 1)) / 2)
        # first-order fluctuations of the log volume at each draw, and of the whole score
        moved = zeros(capacity)
        joint = zeros(capacity)
        for j in 1:n
            s = 0.0
            for k in 1:d
                z = KS[k, offset + j] - mu[k]
                s = s + z * z / m2[k]
            end
            moved[j] = (n - 1) / 2 * s
            joint[j] = lp[j] - mean_lp + moved[j]
        end
        tau = max(online_mass_time(lp, n), max(online_mass_time(moved, n), online_mass_time(joint, n)))
        width = max(sqrt(1.0 * n), 2.0 * tau)
        blocks = floor(Int, n / width)
        if blocks >= LOG_MASS_BLOCKS
            pseudo = zeros(capacity)
            weight = zeros(capacity)
            sums = zeros(d)
            squares = zeros(d)
            valid = true
            center = 0.0
            for b in 1:blocks
                from = div((b - 1) * n, blocks)
                upto = div(b * n, blocks)
                deleted = upto - from
                remaining = n - deleted
                for k in 1:d
                    sums[k] = 0.0
                    squares[k] = 0.0
                end
                shift = 0.0
                for j in from+1:upto
                    shift = shift + (lp[j] - mean_lp)
                    for k in 1:d
                        z = KS[k, offset + j] - mu[k]
                        sums[k] = sums[k] + z
                        squares[k] = squares[k] + z * z
                    end
                end
                delta = -shift / remaining
                for k in 1:d
                    removed = (squares[k] + sums[k]^2 / remaining) / m2[k]
                    # a coordinate that no longer varies without the block gives no error
                    inside = removed < 1.0
                    valid = valid & inside
                    delta = delta + (log1p(-ifelse(inside, removed, 0.0)) + log1p(deleted / (remaining - 1))) / 2
                end
                pseudo[b] = -remaining / deleted * delta
                weight[b] = deleted / n
                center = center + weight[b] * pseudo[b]
            end
            spread = 0.0
            for b in 1:blocks
                spread = spread + weight[b] * (pseudo[b] - center)^2
            end
            deviation = sqrt(spread / (blocks - 1))
            se = ifelse(valid & isfinite(deviation), deviation, NaN)
        end
    end
    (log_mass, se, ceiling)
end

# The scores, errors and ceilings of the `counted` chains from the first `n` stored draws of each, NaN for the others.
@traceable function online_log_masses(KS, KF, counted, n)
    C = length(counted)
    log_mass = fill(NaN, C)
    se = fill(NaN, C)
    ceiling = fill(NaN, C)
    for c in 1:C
        if counted[c]
            got = online_chain_mass(KS, KF, c, n, C)
            log_mass[c] = got[1]
            se[c] = got[2]
            ceiling[c] = got[3]
        end
    end
    (log_mass, se, ceiling)
end

# The chain the others are compared with: the best score with a standard error (its number, 0 for none). A chain
# without an error cannot justify leaving another out.
@traceable function online_mass_reference(log_mass, se)
    best = 0
    top = -Inf
    for c in 1:length(log_mass)
        if !isnan(se[c]) & (log_mass[c] > top)
            best = c
            top = log_mass[c]
        end
    end
    best
end

# Which scored chains to leave out: those more than `cutoff` nats and more than four combined standard errors below the
# reference. A chain without an error of its own is read at its ceiling, the reference at four errors below its score.
# No chain is left out where fewer than `least` of the `counted` would remain: the run then goes on sampling.
@traceable function online_low_mass(log_mass, se, ceiling, counted, cutoff, least)
    C = length(log_mass)
    low = fill(false, C)
    best = online_mass_reference(log_mass, se)
    remaining = 0
    if best > 0
        reference = log_mass[best]
        reference_se = se[best]
        for c in 1:C
            if !isnan(log_mass[c])
                gap = reference - log_mass[c]
                bound = LOG_MASS_GAP_STANDARD_ERRORS * sqrt(se[c]^2 + reference_se^2)
                at_best = reference - LOG_MASS_GAP_STANDARD_ERRORS * reference_se - ceiling[c]
                low[c] = ifelse(isnan(se[c]), at_best > cutoff, (gap > cutoff) & (gap > bound))
            end
        end
    end
    for c in 1:C
        remaining = remaining + ifelse(counted[c] & !low[c], 1, 0)
    end
    for c in 1:C
        low[c] = low[c] & (remaining >= least)
    end
    low
end

# The chains `among` without those left out for their mass, and the number each is cut to, the fewest kept draws of
# them.
@traceable function online_admitted(kept, among, low)
    C = length(kept)
    keep = fill(false, C)
    cut = 0
    first = true
    for c in 1:C
        if among[c] & !low[c]
            keep[c] = true
            cut = ifelse(first, kept[c], min(cut, kept[c]))
            first = false
        end
    end
    (keep, cut)
end
