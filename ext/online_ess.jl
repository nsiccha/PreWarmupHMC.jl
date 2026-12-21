# The end of the kept draws on evidence, for the resumable entries (online_entries.jl). At a look the smallest bulk ESS
# and the smallest tail ESS over all coordinates of the chains that count, and the largest rank-normalized R-hat, are
# computed (on the definitions of numpyro 0.22's `effective_sample_size` and `split_gelman_rubin`); the stream ends
# when both ESS have reached a target and the R-hat is below a bound. No draw count is set.
#
# The kept draws the look reads are held in the state, `capacity` a chain (`online_store_push`): every `stride`-th kept
# draw of a chain, the stride doubling (every chain keeping every other stored draw) when a chain's store is full. Up
# to the first doubling these are all the kept draws.
#
# Written on single elements so that they emit to portable C++, which has no sort or normal quantile of its own: a
# heap sort of indices and Wichura's AS 241 are written out. Every array has a size fixed by the store's (JAX has no
# array whose length depends on data): a helper reads the first `N` entries of its vectors.

# The order that sorts `v[1:n]` ascending: a heap sort of the indices (ties in no particular order).
@traceable function online_sort_order(v, n)
    o = fill(0, length(v))
    for i in 1:n
        o[i] = i
    end
    for kk in 1:n
        k = n + 1 - kk
        root = k
        searching = true
        while searching
            child = 2 * root
            if child > n
                searching = false
            else
                if (child + 1 <= n) && (v[o[child + 1]] > v[o[child]])
                    child = child + 1
                end
                if v[o[child]] > v[o[root]]
                    tmp = o[root]
                    o[root] = o[child]
                    o[child] = tmp
                    root = child
                else
                    searching = false
                end
            end
        end
    end
    for ee in 1:n-1
        e = n + 1 - ee
        tmp = o[1]
        o[1] = o[e]
        o[e] = tmp
        root = 1
        searching = true
        while searching
            child = 2 * root
            if child > e - 1
                searching = false
            else
                if (child + 1 <= e - 1) && (v[o[child + 1]] > v[o[child]])
                    child = child + 1
                end
                if v[o[child]] > v[o[root]]
                    tmp = o[root]
                    o[root] = o[child]
                    o[child] = tmp
                    root = child
                else
                    searching = false
                end
            end
        end
    end
    o
end

# scipy.stats.rankdata (method "average") of `v[1:n]`, given the order `o` that sorts it: tied values share the mean
# of their positions.
@traceable function online_average_ranks(v, o, n)
    r = zeros(length(v))
    i = 1
    while i <= n
        j = i
        going = true
        while going
            if j < n
                if v[o[j + 1]] == v[o[i]]
                    j = j + 1
                else
                    going = false
                end
            else
                going = false
            end
        end
        a = 0.5 * (i + j)
        for k in i:j
            r[o[k]] = a
        end
        i = j + 1
    end
    r
end

# The rank scores of `v[1:n]`: the normal quantiles of (rank - 0.375) / (n + 0.25),
# the ranks averaged over ties. `o` sorts `v`.
@traceable function online_rank_scores(v, o, n)
    r = online_average_ranks(v, o, n)
    z = zeros(length(v))
    for i in 1:n
        p = (r[i] - 0.375) / (n + 0.25)
        upper = (n + 0.625 - r[i]) / (n + 0.25)
        z[i] = online_normal_quantile(p, upper)
    end
    z
end

# numpyro's `_compute_chain_variance_stats` for `m` chains of `n` draws, chain k's draw i at `Z[(k - 1) n + i]`: the
# mean within-chain variance, the variance estimator, and the chains' means.
@traceable function online_chain_variances(Z, m, n)
    means = zeros(length(Z))
    for k in 1:m
        s = 0.0
        for i in 1:n
            s = s + Z[(k - 1) * n + i]
        end
        means[k] = s / n
    end
    within = 0.0
    for k in 1:m
        s = 0.0
        for i in 1:n
            dev = Z[(k - 1) * n + i] - means[k]
            s = s + dev * dev
        end
        within = within + s / (n - 1)
    end
    within = within / m
    estimator = within * (n - 1) / n
    if m > 1
        grand = 0.0
        for k in 1:m
            grand = grand + means[k]
        end
        grand = grand / m
        between = 0.0
        for k in 1:m
            dev = means[k] - grand
            between = between + dev * dev
        end
        estimator = estimator + between / (m - 1)
    else
        within = estimator
    end
    (within, estimator, means)
end

# The chains' mean autocovariance at lag `t` (numpyro's `autocovariance` with `bias = True`: each chain's sum over its
# `n - t` products, divided by `n`).
@traceable function online_mean_autocovariance(Z, m, n, means, t)
    total = 0.0
    for k in 1:m
        s = 0.0
        for i in 1:n-t
            s = s + (Z[(k - 1) * n + i] - means[k]) * (Z[(k - 1) * n + i + t] - means[k])
        end
        total = total + s / n
    end
    total / m
end

# Long positive sequences need up to n lags. Compute their autocovariances together in O(m n log n)
# work, with the same divisor as online_mean_autocovariance. Zero padding prevents circular overlap.
# Use real work arrays and scalar butterflies so the same calculation emits to C++ and JAX. The power
# spectrum is real and even, so the second forward transform equals the unscaled inverse.
@traceable function online_autocovariances(Z, m, n, means)
    width = 1
    while width < 2 * n
        width = 2 * width
    end
    re = zeros(4 * length(Z))
    im = zeros(4 * length(Z))
    ac = zeros(length(Z))
    for k in 1:m
        for i in 1:n
            re[i] = Z[(k - 1) * n + i] - means[k]
        end
        for i in n+1:width
            re[i] = 0.0
        end
        for pass in 1:2
            j = 0
            for i in 1:width
                im[i] = 0.0
                if i < j + 1
                    tmp = re[i]
                    re[i] = re[j + 1]
                    re[j + 1] = tmp
                end
                bit = div(width, 2)
                while (bit > 0) & (j >= bit)
                    j = j - bit
                    bit = div(bit, 2)
                end
                j = j + bit
            end
            half = 1
            while half < width
                for a in 0:half-1
                    angle = -3.141592653589793 * a / half
                    wr = cos(angle)
                    wi = sin(angle)
                    for b in 0:div(width, 2 * half)-1
                        left = 2 * half * b + a + 1
                        right = left + half
                        tr = wr * re[right] - wi * im[right]
                        ti = wr * im[right] + wi * re[right]
                        re[right] = re[left] - tr
                        im[right] = im[left] - ti
                        re[left] = re[left] + tr
                        im[left] = im[left] + ti
                    end
                end
                half = 2 * half
            end
            if pass == 1
                for i in 1:width
                    re[i] = re[i] * re[i] + im[i] * im[i]
                end
            end
        end
        for i in 1:n
            ac[i] = ac[i] + re[i] / width / n / m
        end
    end
    ac
end

# numpyro 0.22's `effective_sample_size` of `m` chains of `n` draws (no split): the autocorrelations from the variance
# estimator (Stan's), summed in pairs, the first pair as it is and the later ones clipped at 0 and made non-increasing
# (Geyer's initial monotone sequence). A pair at 0 ends the sum, as every later one is 0 too (a NaN does not: it
# makes the sum NaN, as in numpyro).
@traceable function online_chain_ess(Z, m, n)
    stats = online_chain_variances(Z, m, n)
    within = stats[1]
    estimator = stats[2]
    means = stats[3]
    rho1 = 1.0 - (within - online_mean_autocovariance(Z, m, n, means, 1)) / estimator
    total = 1.0 + rho1
    pairs = div(n, 2)
    running = 0.0
    going = true
    # Short sequences end cheaply with direct products. Bound their number independently of the prefix length.
    ac = zeros(length(Z))
    for i in 1:pairs-1
        if going
            if i < 32
                cov_even = online_mean_autocovariance(Z, m, n, means, 2 * i)
                cov_odd = online_mean_autocovariance(Z, m, n, means, 2 * i + 1)
            else
                if i == 32
                    ac = online_autocovariances(Z, m, n, means)
                end
                cov_even = ac[2 * i + 1]
                cov_odd = ac[2 * i + 2]
            end
            even = 1.0 - (within - cov_even) / estimator
            odd = 1.0 - (within - cov_odd) / estimator
            pair = max(even + odd, 0.0)
            running = ifelse(i == 1, pair, min(running, pair))
            total = total + running
            going = !(running <= 0.0)
        end
    end
    tau = -1.0 + 2.0 * total
    m * n / tau
end

# numpyro's `split_gelman_rubin` of `m` chains of `n` draws: each chain's first and last `n ÷ 2` draws as two chains.
@traceable function online_split_rhat(Z, m, n)
    h = div(n, 2)
    S = zeros(length(Z))
    for k in 1:m
        for i in 1:h
            S[(k - 1) * h + i] = Z[(k - 1) * n + i]
            S[(m + k - 1) * h + i] = Z[(k - 1) * n + n - h + i]
        end
    end
    stats = online_chain_variances(S, 2 * m, h)
    sqrt(stats[2] / stats[1])
end

# numpy's `quantile` (method "linear") at `q` of `v[1:n]`, sorted by `o`: the values on either side of position
# (n - 1) q, mixed as numpy's `_lerp` mixes them.
@traceable function online_linear_quantile(v, o, q, n)
    at = (n - 1) * q
    below = 0
    for k in 1:n-1
        if k <= at
            below = k
        end
    end
    gamma = at - below
    i = below + 1
    j = min(i + 1, n)
    a = v[o[i]]
    b = v[o[j]]
    diff = b - a
    ifelse(gamma >= 0.5, b - diff * (1.0 - gamma), a + diff * gamma)
end

# One coordinate of `m` chains of `n` draws (`V[1:m n]`, chain by chain): the bulk ESS (on the rank scores),
# tail ESS (the smaller of the ESS of the indicators of the lowest and highest 5%), and rank-normalized R-hat (the
# larger of the split R-hats of the rank scores and of the rank scores of the distance from the median).
@traceable function online_coordinate_diagnostics(V, m, n)
    N = m * n
    o = online_sort_order(V, N)
    z = online_rank_scores(V, o, N)
    bulk = online_chain_ess(z, m, n)
    lo = online_linear_quantile(V, o, 0.05, N)
    hi = online_linear_quantile(V, o, 0.95, N)
    below = zeros(length(V))
    above = zeros(length(V))
    for i in 1:N
        below[i] = ifelse(V[i] <= lo, 1.0, 0.0)
        above[i] = ifelse(V[i] >= hi, 1.0, 0.0)
    end
    tail_lo = online_chain_ess(below, m, n)
    tail_hi = online_chain_ess(above, m, n)
    tail = ifelse(isnan(tail_lo) | isnan(tail_hi), NaN, min(tail_lo, tail_hi))
    h = div(N, 2)
    a = V[o[max(h, 1)]]
    b = V[o[h + 1]]
    middle = ifelse(2 * h == N, (a + b) / 2, b)
    folded = zeros(length(V))
    for i in 1:N
        folded[i] = abs(V[i] - middle)
    end
    fo = online_sort_order(folded, N)
    zf = online_rank_scores(folded, fo, N)
    r1 = online_split_rhat(z, m, n)
    r2 = online_split_rhat(zf, m, n)
    rhat = ifelse(isnan(r1) | isnan(r2), NaN, max(r1, r2))
    (bulk, tail, rhat)
end

# The look's numbers: over every coordinate of the store `KS` (the first `n` stored draws of each chain in `counted`),
# the smallest bulk ESS and the smallest tail ESS (NaN if any is, as numpy's `min`), the largest R-hat over the
# coordinates where it is a number (numpy's `nanmax`; NaN if none is), and whether every value read is finite (a
# look is taken only then).
@traceable function online_ess_rhat(KS, counted, n)
    d = size(KS, 1)
    C = length(counted)
    capacity = div(size(KS, 2), C)
    m = 0
    for c in 1:C
        m = m + ifelse(counted[c], 1, 0)
    end
    N = m * n
    finite = true
    bulk = Inf
    tail = Inf
    bulk_nan = false
    tail_nan = false
    rhat = -Inf
    rhat_any = false
    V = zeros(size(KS, 2))
    for j in 1:d
        k = 0
        for c in 1:C
            if counted[c]
                for i in 1:n
                    x = KS[j, (c - 1) * capacity + i]
                    finite = finite & isfinite(x)
                    V[k * n + i] = x
                end
                k = k + 1
            end
        end
        if finite
            got = online_coordinate_diagnostics(V, m, n)
            bulk_nan = bulk_nan | isnan(got[1])
            tail_nan = tail_nan | isnan(got[2])
            bulk = ifelse(isnan(got[1]), bulk, min(bulk, got[1]))
            tail = ifelse(isnan(got[2]), tail, min(tail, got[2]))
            if !isnan(got[3])
                rhat = max(rhat, got[3])
                rhat_any = true
            end
        end
    end
    (ifelse(bulk_nan, NaN, bulk), ifelse(tail_nan, NaN, tail), ifelse(rhat_any, rhat, NaN), finite)
end

# Rule B of the daily update: whether the fresh draws agree with the carried estimate. Over every coordinate of the
# store `KS` (the first `n` stored draws of each chain in `counted`), the fresh mean minus the carried weighted mean
# `mean_c`, over `sqrt(var_f / max(bulk ESS_f, 1) + sd_c^2 / ess_c)` (the fresh variance over every draw read, as
# numpy's `var`; the bulk ESS as the look's), in absolute value: the largest of these, and whether every value read
# is finite. The test passes while it stays below the two-sided normal quantile at family-wise level `agree` over the
# coordinates (Bonferroni, `online_agreement_cut`).
@traceable function online_agreement(KS, counted, n, mean_c, sd_c, ess_c)
    d = size(KS, 1)
    C = length(counted)
    capacity = div(size(KS, 2), C)
    m = 0
    for c in 1:C
        m = m + ifelse(counted[c], 1, 0)
    end
    N = m * n
    finite = true
    z = 0.0
    V = zeros(size(KS, 2))
    for j in 1:d
        k = 0
        total = 0.0
        for c in 1:C
            if counted[c]
                for i in 1:n
                    x = KS[j, (c - 1) * capacity + i]
                    finite = finite & isfinite(x)
                    V[k * n + i] = x
                    total = total + x
                end
                k = k + 1
            end
        end
        if finite
            mean_f = total / N
            sq = 0.0
            for i in 1:N
                sq = sq + (V[i] - mean_f)^2
            end
            var_f = sq / N
            got = online_coordinate_diagnostics(V, m, n)
            bulk = ifelse(isnan(got[1]), 1.0, max(got[1], 1.0))
            se2 = var_f / bulk + sd_c[j]^2 / ess_c
            z = max(z, abs(mean_f - mean_c[j]) / sqrt(se2))
        end
    end
    (z, finite)
end

# Rule B's bound: the two-sided standard normal quantile at family-wise level `agree` over `d` coordinates,
# `Phi^-1(1 - agree / (2 d))`.
@traceable function online_agreement_cut(agree, d)
    upper = agree / (2.0 * d)
    online_normal_quantile(1.0 - upper, upper)
end

# The kept draws a call completed (`kept_X[:, 1:count]`, model coordinates, chains `kept_chain`, in the order they
# were completed) into the store `KS`: chain c's stored draws are columns `(c - 1) capacity + 1 ..` of it, `stored[c]`
# of them, its kept draws number 1, 1 + stride, 1 + 2 stride, ... When a draw is due and its chain's store is full,
# every chain keeps every other stored draw (the odd ones) and the stride doubles; the draw is then stored if it is
# still due. `kept` is each chain's number of kept draws after the call.
@traceable function online_store_push(KS, stored, stride, kept, kept_X, kept_chain, count)
    placed = online_store_places(stored, stride, kept, kept_chain, count, size(KS, 2))
    (online_store_fill(KS, placed[1], kept_X), placed[2], placed[3])
end

# Where each of the store's `columns` columns comes from: a stored draw's column (its own, if it stays), or, beyond
# `columns`, kept draw `i` as `columns + i`. With each chain's number of stored draws and the stride after the call.
# The entries call this and `online_store_fill` apart, so that the store, their largest array, is written once.
@traceable function online_store_places(stored, stride, kept, kept_chain, count, columns)
    C = length(stored)
    capacity = div(columns, C)
    source = fill(0, columns)
    for q in 1:columns
        source[q] = q
    end
    st = copy(stored)
    s = stride
    seen = fill(0, C)
    for c in 1:C
        seen[c] = kept[c]
    end
    for i in 1:count
        c = kept_chain[i]
        seen[c] = seen[c] - 1
    end
    for i in 1:count
        c = kept_chain[i]
        seen[c] = seen[c] + 1
        k = seen[c]
        if (k - 1) % s == 0
            if st[c] >= capacity
                for cc in 1:C
                    h = div(st[cc] + 1, 2)
                    for q in 1:h
                        source[(cc - 1) * capacity + q] = source[(cc - 1) * capacity + 2 * q - 1]
                    end
                    st[cc] = h
                end
                s = 2 * s
            end
            if (k - 1) % s == 0
                st[c] = st[c] + 1
                source[(c - 1) * capacity + st[c]] = columns + i
            end
        end
    end
    (source, st, s)
end
@traceable function online_store_fill(KS, source, kept_X)
    S = copy(KS)
    columns = size(KS, 2)
    for q in 1:columns
        from = source[q]
        if from > columns
            for j in 1:size(KS, 1)
                S[j, q] = kept_X[j, from - columns]
            end
        else
            if from != q
                for j in 1:size(KS, 1)
                    S[j, q] = KS[j, from]
                end
            end
        end
    end
    S
end

# Whether the stream looks now (once the median chain's kept draws, the median rounded toward zero, have reached
# `mark + look`), and the new mark (that number rounded down to a multiple of `look`).
@traceable function online_look_due(kept, mark, look)
    C = length(kept)
    v = zeros(C)
    for c in 1:C
        v[c] = 1.0 * kept[c]
    end
    med = floor(online_median(v))
    (med >= mark + look, look * floor(med / look))
end

# How many of each counted chain's stored draws the look reads: those among its first `cut` kept draws.
@traceable online_stored_cut(cut, stride) = div(cut - 1, stride) + 1

# The gradients a run has taken, as the look counts them: every NUTS leapfrog step, the first
# step-size search's, the model evaluations of the chart's learning, one per chain at its start and one per chain a
# round. Read from a state's counters by the look (at its mark) and by `daily_result`'s cost (at the run's end).
@traceable online_gradient_total(n_nuts, n_first_step, n_model_evaluations, chains, rounds) =
    1.0 * (n_nuts + n_first_step + n_model_evaluations + chains + chains * rounds)

# The gradients of a finished run (a state after `finish!`): its NUTS steps, the kept rounds, the first step-size
# search's and the chart's model evaluations, as the plain loop counts them (`counts["nuts"] + counts["kept_nuts"]`).
# The end adds the stream's first evaluation and its rounds until `pool_round` to `n_nuts`, and the rounds after to
# `n_kept_nuts`, so `online_gradient_total` read after the end counts the rounds before `pool_round` twice. This
# equals the last look's count when the run ended at that look.
online_finished_gradients(s) = Int(s.n_nuts) + Int(s.n_kept_nuts) + Int(s.n_first_step) + Int(s.n_model_evaluations)

# The look's row: draws used a chain, chains counted, gradients so far, the
# smallest bulk and tail ESS and the largest R-hat; then the largest R-hat over every chain with kept draws (NaN when the
# look did not need it: the counted chains had not met the evidence); then rule B's largest z (`online_agreement`; NaN unless the daily update's
# carried draws count and the fresh ESS had met their shortfall).
@traceable function online_look_row(cut, counted, gradients, bulk, tail, rhat, rhat_all, z_agree)
    m = 0
    for c in 1:length(counted)
        m = m + ifelse(counted[c], 1, 0)
    end
    row = zeros(8)
    row[1] = 1.0 * cut
    row[2] = 1.0 * m
    row[3] = gradients
    row[4] = bulk
    row[5] = tail
    row[6] = rhat
    row[7] = rhat_all
    row[8] = z_agree
    row
end

# Whether the evidence ends the stream: both ESS at least `target` and the R-hat below `below` (NaN never ends it).
@traceable online_ess_tests(bulk, tail, rhat, target, below) =
    (bulk >= target, tail >= target, rhat < below)

@traceable function online_ess_reached(bulk, tail, rhat, target, below)
    tests = online_ess_tests(bulk, tail, rhat, target, below)
    tests[1] & tests[2] & tests[3]
end

# Whether every chain with kept draws agrees: the largest R-hat over the chains
# `online_with_draws` picks is a number below `below`, and every value read was finite.
@traceable online_all_agree(rhat_all, finite, below) = finite & (rhat_all < below)

# The stream's progress at a look: the smaller ESS over the target, at most 1 (NaN reads as 0).
@traceable function online_ess_progress(bulk, tail, target)
    low = min(bulk, tail)
    ifelse(isnan(low), 0.0, min(1.0, max(low, 0.0) / target))
end

# The look's numbers alone as a method (`online_ess_method`), for checking the emitted C++ and JAX against the native
# helpers: `KS`, `counted` and `n` as `online_ess_rhat` takes them.
@kernel online_ess_point(KS, counted, n) = begin
    got = online_ess_rhat(KS, counted, n)
    ess_bulk = got[1] + 0.0
    ess_tail = got[2] + 0.0
    rhat = got[3] + 0.0
    finite = got[4] & true
end

const ESS_OUTPUTS = (:ess_bulk, :ess_tail, :rhat, :finite)

online_ess_method(d::Integer, C::Integer, capacity::Integer) =
    compile_state_transition(online_ess_point, online_evaluate!,
                             (; KS = zeros(d, capacity * C), counted = fill(true, C), n = 0);
                             hints = (; got = (0.0, 0.0, 0.0, true)), outputs = ESS_OUTPUTS)
