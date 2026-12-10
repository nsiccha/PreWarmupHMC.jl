# The daily update's weighing: yesterday's draws, carried into today's coordinates, weighed for today's
# posterior with Pareto-smoothed importance sampling (PSIS). Helpers on single elements, as in online_entry_helpers.jl,
# so that they emit to portable C++: no slices, sorting, comprehensions or `vcat`. The arrays have the learning
# window's `rows` entries, of which the first `n` (a runtime number) are draws and the rest padding. The sort and the
# normal quantile are online_ess.jl's.

# The number of draws in the smoothed tail, with `r_eff = 1`: `3 sqrt(n)` above 225 draws, `n / 5` otherwise, rounded
# down (arviz-stats 1.3 `_get_ps_tails`, the loo package's rule).
@traceable function online_psis_tail(n)
    t = ifelse(n > 225, floor(3.0 * sqrt(1.0 * n)), floor(n / 5.0))
    Int(t)
end

# The generalized Pareto fit of a sorted sample `x[1:m]` (ascending, all positive): Zhang and Stephens' empirical
# Bayes estimate with the weakly informative prior on the shape of Vehtari et al. (2024), as arviz-stats 1.3
# `_gpdfit` without weights: `(k, sigma)`. `(NaN, NaN)` when the first quartile is not above the minimum (far from a
# generalized Pareto); `(Inf, NaN)` when the shape is not a number.
@traceable function online_gpdfit(x, m)
    prior_bs = 3.0
    prior_k = 10.0
    m_est = 30 + Int(floor(sqrt(1.0 * m)))
    q = Int(floor(m / 4.0 + 0.5 - 1.0)) + 1
    xstar = x[q]
    k_out = NaN
    sigma_out = NaN
    if xstar > x[1]
        # the grid's `m_est` entries in buffers of a fixed size (JAX has no array whose length depends on data)
        b = zeros(length(x) + 30)
        ks = zeros(length(x) + 30)
        ls = zeros(length(x) + 30)
        top = -Inf
        for j in 1:m_est
            bj = (1.0 - sqrt(m_est / (j - 0.5))) / (prior_bs * xstar) + 1.0 / x[m]
            b[j] = bj
            total = 0.0
            for i in 1:m
                total = total + log1p(-bj * x[i])
            end
            kj = total / m
            ks[j] = kj
            lj = m * (log(-bj / kj) - kj - 1.0)
            ls[j] = lj
            top = max(top, lj)
        end
        z = 0.0
        for j in 1:m_est
            z = z + exp(ls[j] - top)
        end
        lz = top + log(z)
        # the posterior weights of the grid, those below 10 machine epsilons dropped, then normalized
        wsum = 0.0
        wb = 0.0
        for j in 1:m_est
            wj = exp(ls[j] - lz)
            if wj >= 2.220446049250313e-15       # 10 eps(1.0), as a literal (no C++ call for eps)
                wsum = wsum + wj
                wb = wb + wj * b[j]
            end
        end
        b_post = wb / wsum
        total = 0.0
        for i in 1:m
            total = total + log1p(-b_post * x[i])
        end
        kappa = total / m
        sigma_out = -kappa / b_post
        k_out = (m * kappa + prior_k * 0.5) / (m + prior_k)
        if isnan(k_out)
            k_out = Inf
        end
    end
    (k_out, sigma_out)
end

# PSIS of the log importance ratios `lr[1:n]` (r_eff 1; arviz-stats 1.3 `psislw` on `-(lr - max)`):
# the largest `online_psis_tail(n)` ratios are replaced by the expected order statistics
# of the generalized Pareto fitted to their excess over the largest ratio below them (no larger than the largest ratio),
# then the log weights are normalized. Returns `(lw, k)`: `lw[1:n]` the normalized smoothed log weights and `-Inf`
# after `n`, `k` the Pareto shape. Unsmoothed, only normalized, when the tail has fewer than 5 draws or its values are
# all equal (`k = Inf`: arviz refuses such a sample) or the fit gives no finite shape (`k` as the fit gives it).
@traceable function online_psis(lr, n)
    N = length(lr)
    top = -Inf
    for i in 1:n
        top = max(top, lr[i])
    end
    a = zeros(N)
    for i in 1:N
        a[i] = ifelse(i <= n, lr[i] - top, -Inf)
    end
    M = online_psis_tail(n)
    k = Inf
    if M >= 5
        order = online_sort_order(a, n)        # online_ess.jl's heap sort of indices
        first_tail = n - M + 1
        cutoff = a[order[first_tail - 1]]
        max_tail = a[order[n]]
        min_tail = a[order[first_tail]]
        if abs(max_tail - min_tail) >= 2.2250738585072014e-308       # numpy's finfo(float).tiny (floatmin, no C++ call)
            ec = exp(cutoff)
            x = zeros(N)
            for j in 1:M
                x[j] = exp(a[order[first_tail + j - 1]]) - ec
            end
            fit = online_gpdfit(x, M)
            k = fit[1] + 0.0
            sigma = fit[2] + 0.0
            if isfinite(k) & (sigma > 0.0)
                for j in 1:M
                    p = (j - 0.5) / M
                    # the generalized Pareto quantile (k = 0: the exponential's); one expression, as JAX takes it
                    qj = ifelse(k == 0.0, ec - sigma * log1p(-p), ec + sigma * expm1(-k * log1p(-p)) / k)
                    s = min(log(qj), max_tail)
                    a[order[first_tail + j - 1]] = s
                end
            end
        end
    end
    top2 = -Inf
    for i in 1:n
        top2 = max(top2, a[i])
    end
    z = 0.0
    for i in 1:n
        z = z + exp(a[i] - top2)
    end
    lz = top2 + log(z)
    lw = zeros(N)
    for i in 1:N
        lw[i] = ifelse(i <= n, a[i] - lz, -Inf)
    end
    (lw, k)
end

# Kish's effective size `1 / sum w^2` of normalized log weights `lw[1:n]`.
@traceable function online_kish(lw, n)
    s = 0.0
    for i in 1:n
        s = s + exp(2.0 * lw[i])
    end
    1.0 / s
end

# Each carried draw's log importance ratio: its carried log weight plus today's log density minus the density it was
# drawn from (`lw0 + lp1 - lp0`), `-Inf` (weight 0) where that is not a number or the draw's position is not finite,
# and after the `n` draws.
@traceable function online_daily_ratios(X, lw0, lp0, lp1, n)
    dim = size(X, 1)
    N = length(lw0)
    lr = zeros(N)
    for i in 1:N
        r = lw0[i] + lp1[i] - lp0[i]
        ok = (i <= n) & !isnan(r)
        for k in 1:dim
            ok = ok & isfinite(X[k, i])
        end
        lr[i] = ifelse(ok, r, -Inf)
    end
    lr
end

# Log weights `lw[1:n]` normalized (to sum 1), `-Inf` after `n`.
@traceable function online_daily_normalized(lw, n)
    N = length(lw)
    top = -Inf
    for i in 1:n
        top = max(top, lw[i])
    end
    z = 0.0
    for i in 1:n
        z = z + exp(lw[i] - top)
    end
    lz = top + log(z)
    out = zeros(N)
    for i in 1:N
        out[i] = ifelse(i <= n, lw[i] - lz, -Inf)
    end
    out
end

# The draws that keep weight: normalized log weights `lw[1:n]` above `log(prune / n)` (a draw below `prune / n` of
# the weight is dropped), renormalized over the kept ones; `-Inf` for the dropped draws and after
# `n`. Returns `(lw, kept, dropped_weight)`.
@traceable function online_daily_prune(lw, n, prune)
    N = length(lw)
    floor_lw = log(prune / n)
    z = 0.0
    kept = 0
    for i in 1:n
        if lw[i] > floor_lw
            z = z + exp(lw[i])
            kept = kept + 1
        end
    end
    out = zeros(N)
    for i in 1:N
        out[i] = ifelse((i <= n) & (lw[i] > floor_lw), lw[i] - log(z), -Inf)
    end
    (out, kept, 1.0 - z)
end

# The rows today's chart is fitted from: `m` points `(u + j - 1) / m` (`0 <= u < 1`) on the running sum of the weights
# `exp(lw)`, each taking the first draw whose running weight reaches it (systematic resampling); a draw's entry is how
# many points took it. `m = 0` takes none.
@traceable function online_daily_count(lw, n, m, u)
    N = length(lw)
    count = zeros(N)
    run = 0.0
    j = 1
    last_good = 1
    for i in 1:n
        if lw[i] > -Inf
            last_good = i
        end
    end
    for i in 1:n
        run = run + exp(lw[i])
        while (j <= m) && ((u + j - 1.0) / m <= run)
            count[i] = count[i] + 1.0
            j = j + 1
        end
    end
    # points the rounding of the running sum left past its end take the last draw with weight
    if j <= m
        count[last_good] = count[last_good] + (m - j + 1.0)
    end
    count
end

# The weighted mean and standard deviation of every coordinate over the draws `X[:, 1:n]`, weights `exp(lw)` (summing
# to 1): the carried estimate rule B compares the fresh draws with.
@traceable function online_daily_moments(X, lw, n)
    dim = size(X, 1)
    mc = zeros(dim)
    sc = zeros(dim)
    for k in 1:dim
        m = 0.0
        for i in 1:n
            if lw[i] > -Inf
                m = m + exp(lw[i]) * X[k, i]
            end
        end
        v = 0.0
        for i in 1:n
            if lw[i] > -Inf
                v = v + exp(lw[i]) * (X[k, i] - m)^2
            end
        end
        mc[k] = m
        sc[k] = sqrt(max(v, 1e-300))
    end
    (mc, sc)
end

# The weighing entry: yesterday's result carried into today's coordinates (`X`, one draw a
# column, the first `ncarried` of the learning window's `rows`), its log weights `lw0`, the log density `lp0` each was
# drawn from and today's `lp1` at it (values the host gives: the entry evaluates no density), and yesterday's effective
# size `ess_prev`. PSIS weighs them for today (`online_psis`); their share is the drop in Kish's effective size the
# day's weights cause, and they count for `ess_prev * share` unless the day is gated: the Pareto shape above `k_gate`
# (or not a number), or that effective size below `gate_share` of `ess_target`. A draw below `prune / n` of the weight
# is dropped. `enough` says the carried draws alone reach `ess_target` (the result is then the weighted carried set,
# at no gradient). Otherwise `count` picks the rows today's chart is fitted from by systematic resampling of
# `min(kept, ceil(chart_rows * ess_target))` points at offset `u`, for the draws entry with `logw = log(count)` and
# today's gradients at those rows; `mean_c` and `sd_c` are the carried estimate rule B tests the fresh draws against.
@kernel online_weigh_phase(X, lw0, lp0, lp1, ncarried, ess_prev, u) = begin
    carried = size(X, 2)
end

@kernel online_daily_weigh!(s, ess_target, k_gate, gate_share, prune, chart_rows) = begin
    X = s.X
    lw0 = s.lw0
    lp0 = s.lp0
    lp1 = s.lp1
    ncarried = s.ncarried
    ess_prev = s.ess_prev
    u = s.u
    lr = online_daily_ratios(X, lw0, lp0, lp1, ncarried)
    smoothed = online_psis(lr, ncarried)
    lw_s = online_copy(smoothed[1])
    khat = smoothed[2] + 0.0
    prior = online_daily_normalized(lw0, ncarried)
    share = online_kish(lw_s, ncarried) / online_kish(prior, ncarried)
    ess_raw = ess_prev * share
    gated = !(khat <= k_gate) | (ess_raw < gate_share * ess_target)
    ess_carried = ifelse(gated, 0.0, ess_raw)
    enough = ess_carried >= ess_target
    pruned = online_daily_prune(lw_s, ncarried, prune)
    lw = online_copy(pruned[1])
    kept = pruned[2] + 0
    dropped_weight = pruned[3] + 0.0
    m = min(kept, Int(ceil(chart_rows * ess_target)))
    count = online_daily_count(lw, ncarried, m, u)
    moments = online_daily_moments(X, lw, ncarried)
    mean_c = online_copy(moments[1])
    sd_c = online_copy(moments[2])
    return lw, khat, share, ess_carried, gated, enough, kept, dropped_weight, count, mean_c, sd_c
end

const DAILY_WEIGH_OUTPUTS = (:lw, :khat, :share, :ess_carried, :gated, :enough, :kept, :dropped_weight, :count, :mean_c,
                             :sd_c)

# The day's result, in the window's `rows` columns: the carried draws
# that kept weight (`lw > -Inf`, normalized over them) with log weights `log(a) + lw`, then the fresh draws, every
# `stride`-th stored draw of each counted chain among its first `cut` kept draws (online_ess.jl's store `KS` at stride
# `kstride`), each `log(1 - a) - log(fresh)`, where `a = ess_c / (ess_c + ess_f)`. The stride keeps about `2 ess_f`
# fresh draws (`fresh_wanted` of them), or as many as the columns the carried draws leave:
# the entries are built with `rows` at least the carried set's size plus `2 ess` (the default window's 16,000 is).
# `lp` carries the carried draws' `lpc` and NaN for the fresh ones, whose log density the host gives before
# tomorrow's weighing. Returns `(X, lw, lp, n, fresh, fresh_wanted, ess)`, `n` the draws in the result,
# `ess = ess_c + ess_f`.
@traceable function online_daily_result(X, lw, lpc, ncarried, ess_c, KS, kstride, counted, cut, ess_f)
    dim = size(X, 1)
    N = size(X, 2)
    C = length(counted)
    capacity = div(size(KS, 2), C)
    kept = 0
    for i in 1:ncarried
        if lw[i] > -Inf
            kept = kept + 1
        end
    end
    m = 0
    for c in 1:C
        m = m + ifelse(counted[c], 1, 0)
    end
    a = ifelse(ess_c + ess_f > 0.0, ess_c / (ess_c + ess_f), 0.0)
    carried_in = ifelse(a > 0.0, kept, 0)
    stored = ifelse((cut > 0) & (m > 0), div(cut - 1, kstride) + 1, 0)
    stride = max(1, Int(floor(m * stored / max(2.0 * ess_f, 1.0))))
    per_chain = ifelse(stored > 0, div(stored - 1, stride) + 1, 0)
    wanted = m * per_chain
    # at most `room / m` a chain: the smallest stride with div(stored - 1, stride) + 1 <= that
    most = ifelse(m > 0, div(max(N - carried_in, 0), max(m, 1)), 0)
    if per_chain > most
        per_chain = most
        stride = ifelse(most > 0, div(stored - 1, max(most, 1)) + 1, stride)
    end
    fresh = m * per_chain
    Xn = zeros(dim, N)
    lwn = zeros(N)
    lpn = zeros(N)
    for i in 1:N
        lwn[i] = -Inf
        lpn[i] = NaN
    end
    j = 0
    if a > 0.0
        for i in 1:ncarried
            if lw[i] > -Inf
                j = j + 1
                for k in 1:dim
                    Xn[k, j] = X[k, i]
                end
                lwn[j] = log(a) + lw[i]
                lpn[j] = lpc[i]
            end
        end
    end
    if fresh > 0
        each = log(1.0 - a) - log(1.0 * fresh)
        for c in 1:C
            if counted[c]
                for q in 1:per_chain
                    i = 1 + (q - 1) * stride
                    j = j + 1
                    for k in 1:dim
                        Xn[k, j] = KS[k, (c - 1) * capacity + i]
                    end
                    lwn[j] = each
                end
            end
        end
    end
    (Xn, lwn, lpn, j, fresh, wanted, ess_c + ess_f)
end

# The result entry: the weighed carried draws (`X` and `lw` as the weighing entry left them, `lpc` today's log density
# at them, `ncarried`, `ess_c`) and the fresh run's end (`KS`, `kstride`, `counted`, `cut` from the step entry's final
# state, `ess_f` the smaller of its last look's bulk and tail ESS) as the day's weighted result
# (`online_daily_result`). On a day the carried draws alone were enough, `cut = 0` and `ess_f = 0`: the result is the
# weighted carried set.
@kernel online_result_phase(X, lw, lpc, ncarried, ess_c, KS, kstride, counted, cut, ess_f) = begin
    carried = size(X, 2)
end

@kernel online_daily_result!(s) = begin
    got = online_daily_result(s.X, s.lw, s.lpc, s.ncarried, s.ess_c, s.KS, s.kstride, s.counted, s.cut, s.ess_f)
    X_next = online_copy(got[1])
    lw_next = online_copy(got[2])
    lp_next = online_copy(got[3])
    n_next = got[4] + 0
    fresh = got[5] + 0
    fresh_wanted = got[6] + 0
    ess_next = got[7] + 0.0
    return X_next, lw_next, lp_next, n_next, fresh, fresh_wanted, ess_next
end

const DAILY_RESULT_OUTPUTS = (:X_next, :lw_next, :lp_next, :n_next, :fresh, :fresh_wanted, :ess_next)
