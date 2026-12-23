# The daily update's weighing: yesterday's draws, carried into today's coordinates, weighed for today's
# posterior with Pareto-smoothed importance sampling (PSIS, ReactiveKernelMethods' `psis_log_weights`). The arrays have
# the learning window's `rows` entries, of which the first `n` (a runtime number) are draws and the rest padding.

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
# size `ess_prev`. PSIS weighs them for today (`psis_log_weights`); their share is the drop in Kish's effective size the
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
    smoothed = psis_log_weights(lr, ncarried)
    lw_s = online_copy(smoothed[1])
    khat = smoothed[2] + 0.0
    prior = normalized_log_weights(lw0, ncarried)
    share = kish_effective_size(lw_s, ncarried) / kish_effective_size(prior, ncarried)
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
