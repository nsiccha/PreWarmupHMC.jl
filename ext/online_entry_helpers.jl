# Small helpers of the resumable entries (online_entries.jl), written on single elements so that they emit to portable
# C++: no slices, sorting, comprehensions or `vcat`.

# Row `c` of a matrix, and column `j`.
@traceable function online_row(A, c)
    n = size(A, 2)
    v = zeros(n)
    for i in 1:n
        v[i] = A[c, i]
    end
    v
end
@traceable function online_column(A, j)
    n = size(A, 1)
    v = zeros(n)
    for i in 1:n
        v[i] = A[i, j]
    end
    v
end
# Column `j` of a matrix as a matrix of one row, and entry `j` of a vector as a vector of one entry: one ended
# transition's position, gradient and log density, as the chart's `model_rows` takes rows.
@traceable function online_column_rows(A, j)
    n = size(A, 1)
    M = zeros(1, n)
    for i in 1:n
        M[1, i] = A[i, j]
    end
    M
end
@traceable function online_entry_vector(v, j)
    out = zeros(1)
    out[1] = v[j]
    out
end

# Each chain's mean: `total[c] / count[c]`, or `otherwise` for a chain with no count (a chain that ended no transition
# since the last barrier, whose acceptance then leaves its step size as it is).
@traceable function online_mean_or(total, count, otherwise)
    C = length(total)
    out = zeros(C)
    for c in 1:C
        out[c] = ifelse(count[c] > 0, total[c] / max(count[c], 1), otherwise)
    end
    out
end

# A copy of `A` with row `c` replaced by `v`.
@traceable function online_with_row(A, c, v)
    B = copy(A)
    for i in 1:length(v)
        B[c, i] = v[i]
    end
    B
end

# A copy of `A` with row `c` replaced by row `k` of `M`.
@traceable function online_with_row_of(A, c, M, k)
    B = copy(A)
    for i in 1:size(A, 2)
        B[c, i] = M[k, i]
    end
    B
end

# A copy of `v` with entry `c` replaced by `x`.
@traceable function online_with_entry(v, c, x)
    w = copy(v)
    w[c] = x
    w
end

# The columns of `A` as rows.
@traceable function online_transpose(A)
    m = size(A, 1)
    n = size(A, 2)
    B = zeros(n, m)
    for i in 1:m
        for j in 1:n
            B[j, i] = A[i, j]
        end
    end
    B
end

# ---------------------------------------------------------------- the step-size search (`first_step_size`)

# The settings of the dual averaging that ReactiveKernelMethods' step-size search starts from its step size
# (`dual_averaging_settings` with `target_acceptance = target`); the entries keep only the step size.
@traceable function online_search_settings(target)
    (; target_acceptance = target, gamma = 0.05, t0 = 10, kappa = 0.75)
end

# ---------------------------------------------------------------- the window (`OnlineWindow`)

# Whether row `b` of `A`, of `B` and entry `b` of `v` are all finite.
@traceable function online_row_finite(A, B, v, b)
    ok = isfinite(v[b])
    for i in 1:size(A, 2)
        ok = ok & isfinite(A[b, i]) & isfinite(B[b, i])
    end
    ok
end

# The window after the rows of `NX`, `NGX`, `NLP` that are finite have been pushed, oldest overwritten first, each
# made at transition `now` by the chain `NC` gives (its chain column `WC`); and which rows were pushed.
@traceable function online_window_push(WX, WGX, WS, WLP, next, filled, NX, NGX, NLP, now, WC, NC)
    N = length(WS)
    X = copy(WX)
    GX = copy(WGX)
    S = copy(WS)
    LP = copy(WLP)
    CH = copy(WC)
    pushed = fill(false, length(NLP))
    nxt = next
    fil = filled
    for b in 1:length(NLP)
        if online_row_finite(NX, NGX, NLP, b)
            i = nxt + 1
            for k in 1:size(NX, 2)
                X[i, k] = NX[b, k]
                GX[i, k] = NGX[b, k]
            end
            S[i] = now
            LP[i] = NLP[b]
            CH[i] = NC[b]
            nxt = ifelse(nxt + 1 == N, 0, nxt + 1)
            fil = min(N, fil + 1)
            pushed[b] = true
        end
    end
    (X, GX, S, LP, nxt, fil, pushed, CH)
end

# Whether column `b` of `A`, of `B` and entry `b` of `v` are all finite.
@traceable function online_column_finite(A, B, v, b)
    ok = isfinite(v[b])
    for i in 1:size(A, 1)
        ok = ok & isfinite(A[i, b]) & isfinite(B[i, b])
    end
    ok
end

# The window after the first `count` columns of `NX`, `NGX` and entries of `NLP` that are finite have been pushed as
# rows, oldest overwritten first, each stamped `now` and its chain from `NC` (the chain column `WC`).
@traceable function online_window_push_columns(WX, WGX, WS, WLP, next, filled, NX, NGX, NLP, count, now, WC, NC)
    N = length(WS)
    X = copy(WX)
    GX = copy(WGX)
    S = copy(WS)
    LP = copy(WLP)
    CH = copy(WC)
    nxt = next
    fil = filled
    for b in 1:count
        if online_column_finite(NX, NGX, NLP, b)
            i = nxt + 1
            for k in 1:size(NX, 1)
                X[i, k] = NX[k, b]
                GX[i, k] = NGX[k, b]
            end
            S[i] = now
            LP[i] = NLP[b]
            CH[i] = 1.0 * NC[b]
            nxt = ifelse(nxt + 1 == N, 0, nxt + 1)
            fil = min(N, fil + 1)
        end
    end
    (X, GX, S, LP, nxt, fil, CH)
end

# Equal unit weight on every filled slot of the kept-draw window (`WS[i] > 0`), 0 on empty slots.
@traceable function online_kept_weights(WS)
    N = length(WS)
    w = zeros(N)
    for i in 1:N
        w[i] = ifelse(WS[i] > 0.0, 1.0, 0.0)
    end
    w
end

# ---------------------------------------------------------------- a chart from carried draws (`draws`)

# Each carried draw's weight (a column of `D`, its gradient the column of `GD`, its log weight `logw[i]`):
# `exp(logw[i] - the largest)` where all three are finite, so the heaviest draw weighs 1 as the learning's newest window
# rows do and equal log weights give the kept draws' 1s (`online_kept_weights`); 0 for a draw with any non-finite
# number. Only the first `ndraws` columns are draws: the rest pad `D` to the window's rows and weigh 0, as the
# window's unfilled rows do.
@traceable function online_draws_weights(D, GD, logw, ndraws)
    dim = size(D, 1)
    N = size(D, 2)
    good = zeros(N)
    top = -Inf
    for i in 1:N
        ok = (i <= ndraws) & isfinite(logw[i])
        for k in 1:dim
            ok = ok & isfinite(D[k, i]) & isfinite(GD[k, i])
        end
        good[i] = ifelse(ok, 1.0, 0.0)
        if ok
            top = max(top, logw[i])
        end
    end
    w = zeros(N)
    for i in 1:N
        if good[i] > 0.0
            w[i] = exp(logw[i] - top)
        end
    end
    w
end

# The draws (columns of `D`) as the refit's rows, with a draw of weight 0 a row of zeros, as the window's unfilled rows
# are: the refit weighs every row, and a non-finite number times a zero weight would not vanish.
# The chain of each of a segment's `n C` rows (chain c's `n` rows the c-th block, as the segment lays them out).
@traceable function online_row_chains(n, C)
    out = zeros(n * C)
    for c in 1:C
        for k in 1:n
            out[(c - 1) * n + k] = 1.0 * c
        end
    end
    out
end

# Carried draws come without their chains: the draws that weigh (`w > 0`) are given chain 1 for their first half and
# 2 for the rest, in the order the host lays them out (chain by chain, the halves are then two groups of chains).
@traceable function online_draws_chains(w)
    N = length(w)
    m = 0
    for i in 1:N
        m = m + ifelse(w[i] > 0.0, 1, 0)
    end
    out = zeros(N)
    seen = 0
    for i in 1:N
        if w[i] > 0.0
            seen = seen + 1
            out[i] = ifelse(2 * seen <= m, 1.0, 2.0)
        end
    end
    out
end

@traceable function online_draws_rows(D, w)
    dim = size(D, 1)
    N = size(D, 2)
    B = zeros(N, dim)
    for i in 1:N
        if w[i] > 0.0
            for k in 1:dim
                B[i, k] = D[k, i]
            end
        end
    end
    B
end

# Centre around a live observation before summing. A constant coordinate then has exactly zero variance
# even with fractional weights. A discarded row can contain NaNs.
@traceable function online_diagonal_moments(x, w, W, anchor)
    delta = ifelse.(w .> 0.0, x .- x[anchor], 0.0)
    shift = sum(w .* delta) / W
    spread = sum(w .* (delta .- shift) .^ 2) / W
    (x[anchor] + shift, spread)
end

@traceable function online_live_anchor(w)
    anchor = 1
    for i in 1:length(w)
        anchor = ifelse(w[i] > 0.0, i, anchor)
    end
    anchor
end

# The family's round-trip check and map visit every row. Use a genuine draw in the unused
# slots so even a model whose origin is out of bounds only sees live points. Keep their weights zero.
@traceable function online_live_rows(X, w, anchor)
    rows = copy(X)
    for i in 1:length(w)
        if w[i] == 0.0
            for k in 1:size(X, 2)
                rows[i, k] = X[anchor, k]
            end
        end
    end
    rows
end

# Balanced diagonal inverse mass sd(x) / sd(g) from weighted second central moments.
# Requires positive finite spread in both position and gradient; otherwise returns 1.0 and false.
@traceable function online_diagonal_scale(x_spread, g_spread)
    ok_spread = isfinite(x_spread) & isfinite(g_spread) & (x_spread > 0.0) & (g_spread > 0.0)
    x_safe = ifelse(ok_spread, x_spread, 1.0)
    g_safe = ifelse(ok_spread, g_spread, 1.0)
    v = sqrt(x_safe) / sqrt(g_safe)
    ok = ok_spread & (v > 0.0) & isfinite(v)
    (ifelse(ok, v, 1.0), ok)
end

# With normalized weights p, sum(p^2) = 1/n_eff. Sample position SD divides the weighted
# second central moment by 1 - 1/n_eff. The diagonal inverse mass is the gradient-aware
# balanced ratio sd(r) / sd(g) (sharing `online_diagonal_fit`'s rule; the 1 - 1/n_eff factor
# cancels in the ratio). Requires n_eff > 1 and positive finite spread in both position and
# gradient; invalid coordinates keep 1.0 and false.
@traceable function online_frame_metric(R, G, w, anchor)
    d = size(R, 2)
    sd = fill(NaN, d)
    valid = fill(false, d)
    mass = ones(d)
    W = sum(w)
    if W > 0.0
        ridge = sum(w .* w) / (W * W)
        if ridge < 1.0
            for k in 1:d
                xm = online_diagonal_moments(R[:, k], w, W, anchor)
                gm = online_diagonal_moments(G[:, k], w, W, anchor)
                variance = xm[2] / (1.0 - ridge)
                sd[k] = sqrt(variance)
                scale = online_diagonal_scale(xm[2], gm[2])
                mass[k] = scale[1]
                valid[k] = scale[2]
            end
        end
    end
    (mass, sd, valid)
end

# The draws the chains start from: systematic resampling on the weights `w` at the midpoints `(k - 1/2) / chains` of
# their total, chain `k` taking the first draw whose running weight reaches its point. Equal weights give draws evenly
# spaced over their order (yesterday's chains one after another: each chain's start from a different stretch). Without
# a positive weight each of the `ndraws` draws counts 1 (the padding none), so the starts are still evenly spaced.
@traceable function online_draws_pick(D, w, chains, ndraws)
    dim = size(D, 1)
    N = size(D, 2)
    n = max(min(ndraws, N), 1)
    total = 0.0
    for i in 1:N
        total = total + w[i]
    end
    weighted = total > 0.0
    whole = ifelse(weighted, total, 1.0 * n)
    X0 = zeros(dim, chains)
    for k in 1:chains
        point = (k - 0.5) / chains * whole
        run = 0.0
        j = n
        found = false
        for i in 1:N
            run = run + ifelse(weighted, w[i], ifelse(i <= n, 1.0, 0.0))
            if !found
                if run >= point
                    j = i
                    found = true
                end
            end
        end
        for r in 1:dim
            X0[r, k] = D[r, j]
        end
    end
    X0
end

# ---------------------------------------------------------------- reductions

@traceable function online_count(mask)
    n = 0
    for i in 1:length(mask)
        n = n + ifelse(mask[i], 1, 0)
    end
    n
end
@traceable function online_count_positive(w)
    sum(ifelse.(w .> 0.0, 1, 0))
end

# ---------------------------------------------------------------- a refit's rows: those that carry weight

# How many rows a refit of a window of `N` rows reads when `m` of them carry weight: 64, 128, 256, … rows, the
# smallest that holds all `m`, but at most `N`; with no row of weight, `N`. Rounding up to a power of two keeps the
# number of sizes a target prepares (or a JAX entry traces) to a few, and the floor of 64 rows keeps the first refits,
# with a few dozen rows of weight, from each needing a size of their own.
@traceable function online_refit_size(m, N)
    n = 64
    while n < m
        n = 2 * n
    end
    ifelse(m == 0, N, min(n, N))
end

# The sizes a refit of a window of `N` rows can have (`online_refit_size`), smallest first: 64, 128, … below `N`,
# then `N`.
function online_refit_sizes(N::Integer)
    sizes = Int[]
    n = 64
    while n < N
        push!(sizes, n)
        n *= 2
    end
    push!(sizes, Int(N))
    sizes
end

# The first index `i` with `pos[i] >= target` of a nondecreasing `pos` (its last index if there is none), by bisection.
@traceable function online_first_at_least(pos, target)
    lo = 1
    hi = length(pos)
    while lo < hi
        mid = div(lo + hi, 2)
        if pos[mid] >= target
            hi = mid
        else
            lo = mid + 1
        end
    end
    lo
end

# The rows a refit of size `n` reads from a window with weights `w`: those of positive weight in their order, then the
# last of them again up to `n` rows (the first row if none has weight). `n log N` work: one running count of the
# weighted rows and a bisection of it for each of the `n` rows.
@traceable function online_weighted_index(w, n)
    pos = cumsum(ifelse.(w .> 0.0, 1, 0))
    m = pos[length(w)]
    [online_first_at_least(pos, min(k, m)) for k in 1:n]
end

# The weights of the rows `online_weighted_index(w, n)` picks: a repeated row has weight 0, so it changes a refit only
# by rounding (its sums run over more terms).
@traceable function online_gathered_weights(w, n)
    idx = online_weighted_index(w, n)
    m = online_count_positive(w)
    [ifelse(k <= m, w[idx[k]], 0.0) for k in 1:n]
end

# The rows of a window matrix (one row per draw) and of a window vector that a refit of size `n` reads.
@traceable function online_gathered_rows(M, w, n)
    idx = online_weighted_index(w, n)
    [M[idx[k], j] for k in 1:n, j in 1:size(M, 2)]
end
@traceable function online_gathered_entries(v, w, n)
    idx = online_weighted_index(w, n)
    [v[idx[k]] for k in 1:n]
end
@traceable function online_any(mask)
    out = false
    for i in 1:length(mask)
        out = out | mask[i]
    end
    out
end
@traceable function online_minimum(v)
    out = v[1]
    for i in 2:length(v)
        out = min(out, v[i])
    end
    out
end
@traceable function online_maximum(v)
    out = v[1]
    for i in 2:length(v)
        out = max(out, v[i])
    end
    out
end
@traceable function online_mean(v)
    online_sum(v) / length(v)
end

# Statistics.median by a heap sort: `n log n`, for numbers per effect (NaN if any is NaN).
@traceable function online_heap_median(v)
    n = length(v)
    s = copy(v)
    bad = false
    for i in 1:n
        bad = bad | isnan(s[i])
    end
    # build a max-heap, then move the largest to the end, repeatedly
    for kk in 1:n
        k = n + 1 - kk
        root = k
        searching = true
        while searching
            child = 2 * root
            if child > n
                searching = false
            else
                if (child + 1 <= n) && (s[child + 1] > s[child])
                    child = child + 1
                end
                if s[child] > s[root]
                    tmp = s[root]
                    s[root] = s[child]
                    s[child] = tmp
                    root = child
                else
                    searching = false
                end
            end
        end
    end
    for ee in 1:n-1
        e = n + 1 - ee
        tmp = s[1]
        s[1] = s[e]
        s[e] = tmp
        root = 1
        searching = true
        while searching
            child = 2 * root
            if child > e - 1
                searching = false
            else
                if (child + 1 <= e - 1) && (s[child + 1] > s[child])
                    child = child + 1
                end
                if s[child] > s[root]
                    tmp = s[root]
                    s[root] = s[child]
                    s[child] = tmp
                    root = child
                else
                    searching = false
                end
            end
        end
    end
    lo = 0
    for i in 1:n
        if 2 * i <= n
            lo = i
        end
    end
    a = s[max(lo, 1)]
    b = s[lo+1]
    m = 2 * lo == n ? a / 2 + b / 2 : b
    bad ? NaN : m
end

# The chart's loss on a segment's new draws (`new_draw_loss`): per frame coordinate the mean of `(g + r)^2` over the
# rows `mask` selects, then the largest over the effects and over the shared values; NaN without rows.
@traceable function online_new_draw_loss(R, G, mask, effects, shared)
    dim = size(R, 2)
    per = zeros(dim)
    n = 0
    for b in 1:size(R, 1)
        if mask[b]
            for i in 1:dim
                per[i] = per[i] + (G[b, i] + R[b, i])^2
            end
            n = n + 1
        end
    end
    eff = -Inf
    for j in 1:length(effects)
        eff = max(eff, per[effects[j]] / n)
    end
    sh = -Inf
    for k in 1:length(shared)
        sh = max(sh, per[shared[k]] / n)
    end
    (ifelse(n > 0, eff, NaN), ifelse(n > 0, sh, NaN))
end

# Batch-and-Match restricted to the diagonal. For each coordinate the inverse mass is sd(x) / sd(g)
# and the centre used to score it is mean(x) + variance * mean(g). With no spread keep the unit metric.
@traceable function online_diagonal_fit(X, GX, w)
    dim = size(X, 2)
    centre = zeros(dim)
    variance = ones(dim)
    W = sum(w)
    if W > 0.0
        anchor = 1
        for b in 1:length(w)
            anchor = ifelse(w[b] > 0.0, b, anchor)
        end
        for i in 1:dim
            x = online_diagonal_moments(X[:, i], w, W, anchor)
            g = online_diagonal_moments(GX[:, i], w, W, anchor)
            scale = online_diagonal_scale(x[2], g[2])
            v = scale[1]
            fitted = scale[2]
            c = x[1] + ifelse(fitted, v * g[1], 0.0)
            variance[i] = v
            centre[i] = ifelse(isfinite(c), c, ifelse(isfinite(x[1]), x[1], 0.0))
        end
    end
    (centre, variance)
end

# Cold starts and fallback from a carried chart use the same finite columns and already evaluated gradients.
# Skip the fit when the caller supplies the metric or a carried chart is valid.
@traceable function online_start_metric(starts, LP, gradients, rank, fit_initial)
    d = size(starts, 1)
    k = min(d, rank)
    initial = (zeros(d), ones(d), zeros(d, k), ones(k), 0)
    if fit_initial
        X = online_transpose(starts)
        GX = online_transpose(gradients)
        w = zeros(length(LP))
        for c in 1:length(LP)
            w[c] = ifelse(online_row_finite(X, GX, LP, c), 1.0, 0.0)
        end
        omega = few_omega(d, online_metric_width(d, k))
        initial = online_metric_fit(X, GX, w, omega, k, log(1.5))
    end
    initial
end

# The diagonal metric's loss on a segment's new draws, the one a chart's is (`online_new_draw_loss`) in the frame
# `(x - centre) / sqrt(variance)`, where the gradient is `g sqrt(variance)`.
@traceable function online_diagonal_loss(X, GX, mask, centre, variance, effects, shared)
    N = size(X, 1)
    dim = size(X, 2)
    R = zeros(N, dim)
    G = zeros(N, dim)
    for i in 1:dim
        s = sqrt(variance[i])
        for b in 1:N
            R[b, i] = (X[b, i] - centre[i]) / s
            G[b, i] = GX[b, i] * s
        end
    end
    online_new_draw_loss(R, G, mask, effects, shared)
end

# Which chains count (`pooled_chains`): at least half the median number of kept draws, and 8; and the number each is
# cut to, and the median number of kept draws.
@traceable function online_counted(kept)
    C = length(kept)
    v = zeros(C)
    for c in 1:C
        v[c] = 1.0 * kept[c]
    end
    m = online_median(v)
    bar = max(8.0, 0.5 * m)
    keep = fill(false, C)
    cut = 0
    first = true
    for c in 1:C
        if v[c] >= bar
            keep[c] = true
            cut = ifelse(first, kept[c], min(cut, kept[c]))
            first = false
        end
    end
    (keep, cut, m)
end

# Every chain the end's agreement check reads: those with at least 8 kept draws,
# counted or not, and the number each is cut to, the fewest among them. A chain with fewer, such as one still warming up
# or stuck at a non-finite log density with none, is not read.
@traceable function online_with_draws(kept)
    C = length(kept)
    keep = fill(false, C)
    cut = 0
    first = true
    for c in 1:C
        if kept[c] >= 8
            keep[c] = true
            cut = ifelse(first, kept[c], min(cut, kept[c]))
            first = false
        end
    end
    (keep, cut)
end

# ---------------------------------------------------------------- arrays of a given shape, and functional updates

@traceable function online_zeros(n)
    v = zeros(n)
    v
end
@traceable function online_zeros_matrix(m, n)
    A = zeros(m, n)
    A
end
@traceable function online_nan_matrix(m, n)
    A = zeros(m, n)
    for j in 1:n
        for i in 1:m
            A[i, j] = NaN
        end
    end
    A
end
@traceable function online_int_zeros(n)
    v = fill(0, n)
    v
end
@traceable function online_bools(n, x)
    v = fill(x, n)
    v
end
@traceable function online_fill(n, x)
    v = zeros(n)
    for i in 1:n
        v[i] = x
    end
    v
end

# A copy of `A` with column `c` replaced by `v`.
@traceable function online_with_column(A, c, v)
    B = copy(A)
    for i in 1:length(v)
        B[i, c] = v[i]
    end
    B
end

# Column `k` of `M` written into rows `first ..` of `A` as one row each: the transitions of one chain (columns of a
# segment's trace) as rows of the segment's new draws.
@traceable function online_columns_as_rows(A, first, M)
    B = copy(A)
    for k in 1:size(M, 2)
        for i in 1:size(M, 1)
            B[first + k - 1, i] = M[i, k]
        end
    end
    B
end

# The last column of `M`, and the last entry of `v`.
@traceable function online_last_column(M)
    online_column(M, size(M, 2))
end
@traceable function online_last(v)
    v[length(v)]
end

# ---------------------------------------------------------------- the chart as one vector (`chart_vector`)

# The chart's numbers from `control = [flag; d; vec(beta); rho; m; vec(L)]` (`online_control`).
@traceable function online_chart_unpack(control, J, p)
    cd = zeros(J)
    cbeta = zeros(J, p)
    crho = zeros(J)
    cm = zeros(p)
    cL = zeros(p, p)
    o = 1
    for j in 1:J
        cd[j] = control[o + j]
    end
    o = o + J
    for k in 1:p
        for j in 1:J
            cbeta[j, k] = control[o + (k - 1) * J + j]
        end
    end
    o = o + J * p
    for j in 1:J
        crho[j] = control[o + j]
    end
    o = o + J
    for k in 1:p
        cm[k] = control[o + k]
    end
    o = o + p
    for l in 1:p
        for k in 1:p
            cL[k, l] = control[o + (l - 1) * p + k]
        end
    end
    (cd, cbeta, crho, cm, cL)
end

# `online_control` of a chart: `[1; d; vec(beta); rho; m; vec(L)]`, into a vector shaped as `control`.
@traceable function online_chart_pack(control, cd, cbeta, crho, cm, cL)
    out = copy(control)
    J = length(cd)
    p = length(cm)
    out[1] = 1.0
    o = 1
    for j in 1:J
        out[o + j] = cd[j]
    end
    o = o + J
    for k in 1:p
        for j in 1:J
            out[o + (k - 1) * J + j] = cbeta[j, k]
        end
    end
    o = o + J * p
    for j in 1:J
        out[o + j] = crho[j]
    end
    o = o + J
    for k in 1:p
        out[o + k] = cm[k]
    end
    o = o + p
    for l in 1:p
        for k in 1:p
            out[o + (l - 1) * p + k] = cL[k, l]
        end
    end
    out
end

# ---------------------------------------------------------------- a segment's bookkeeping

# Which chains are in the bulk as a round of the stream ends, as a Float64 mask: the log density each
# chain has after the round (its trajectory's end `PF` if the trajectory ended in it, `done`, else `F`) within
# `bulk_band` of the chains' upper quartile, as `in_bulk` has it. A chain's warm-up ends only while it is.
@traceable function online_arrived(F, PF, done, bulk_band)
    C = length(F)
    lp = copy(F)
    for c in 1:C
        if done[c]
            lp[c] = PF[c]
        end
    end
    edge = online_upper_quartile(lp) - bulk_band
    out = fill(0.0, C)
    for c in 1:C
        out[c] = ifelse(lp[c] >= edge, 1.0, 0.0)
    end
    out
end

# Of the segment's new draws (chain by chain, `n` per chain), whether each was pushed and is at or above the edge
# (`use`), and of those the ones whose chain is in the bulk (`bulk_rows`).
# The learning edge (`learning_edge`): the bulk's edge with `learn_bulk`, the arrival edge (`band`) without.
@traceable online_learn_edge(lp_now, band, bulk_band, learn_bulk) =
    online_upper_quartile(lp_now) - ifelse(learn_bulk, bulk_band, band)
@traceable function online_use(pushed, NLP, edge)
    m = length(pushed)
    out = fill(false, m)
    for b in 1:m
        out[b] = pushed[b] & (NLP[b] >= edge)
    end
    out
end
@traceable function online_watched(use, inside, n)
    m = length(use)
    out = fill(false, m)
    for b in 1:m
        out[b] = use[b] & inside[div(b - 1, n) + 1]
    end
    out
end

# Whether the chain's model point and log density are finite.
@traceable function online_point_finite(X, LP, c)
    ok = isfinite(LP[c])
    for i in 1:size(X, 1)
        ok = ok & isfinite(X[i, c])
    end
    ok
end

# The fields of a learning segment's row of the trace (`online_warmup`'s `trace`), in this order; NaN where the row
# has no such field.
const ONLINE_TRACE_FIELDS = ("transition", "step_size_median", "step_size_min", "step_size_max", "acceptance",
    "steps_per_transition", "divergent", "nuts", "chains_arrived", "chains_in_bulk", "rows_watched", "window",
    "window_used", "log_density_best", "log_density_worst", "edge", "effect_loss_max", "effect_loss_median",
    "population_loss_max", "effects_kept", "gaussian_kept", "rho_min", "rho_max", "chart_taken",
    "new_effect_loss_max", "new_population_loss_max", "step_sizes_searched", "learn_from", "most_in_since",
    "losses_since_clean", "loss_mark", "loss_mark_at", "learned")

# The row's first part, from the segment (before the refit).
@traceable function online_trace_segment(trace, transitions, log_step, acceptance, steps_taken, n, divergent, nuts,
                                         arrived, inside, watched, filled, w, lp_now, edge)
    out = copy(trace)
    for i in 1:length(out)
        out[i] = NaN
    end
    C = length(log_step)
    total = 0
    for c in 1:C
        total = total + steps_taken[c]
    end
    out[1] = 1.0 * transitions
    out[2] = exp(online_median(log_step))
    out[3] = exp(online_minimum(log_step))
    out[4] = exp(online_maximum(log_step))
    out[5] = online_mean(acceptance)
    out[6] = total / (n * C)
    out[7] = 1.0 * divergent
    out[8] = 1.0 * nuts
    out[9] = 1.0 * online_count(arrived)
    out[10] = 1.0 * online_count(inside)
    out[11] = 1.0 * online_count(watched)
    out[12] = 1.0 * filled
    out[13] = 1.0 * online_count_positive(w)
    out[14] = online_maximum(lp_now)
    out[15] = online_minimum(lp_now)
    out[16] = edge
    out
end

# The refit's fields: the seven numbers the family's refit reports (`effect_loss_max` .. `rho_max`), and whether its
# chart was taken.
@traceable function online_trace_refit(trace, numbers, taken)
    out = copy(trace)
    for i in 1:7
        out[16 + i] = numbers[i]
    end
    out[24] = ifelse(taken, 1.0, 0.0)
    for i in 8:length(numbers)
        out[length(out) - length(numbers) + i] = numbers[i]
    end
    out
end

# The first `n` of a refit's trace numbers (a family may give more than the seven every family gives).
@traceable function online_first_numbers(numbers, n)
    out = zeros(n)
    for i in 1:n
        out[i] = numbers[i]
    end
    out
end

# The new chart's losses on the watched draws, and the end of learning's fields.
# Fresh-segment losses are those of the selected chart, including the old
# chart when a candidate was rejected. `chart_taken` remains the refit's flag.
@traceable function online_trace_end(trace, scored, new_effect, new_population, searched, learn_from, in_since, losses,
                                     mark, since, learned)
    out = copy(trace)
    if scored
        out[25] = new_effect
        out[26] = new_population
    end
    out[27] = 1.0 * searched
    out[28] = learn_from
    out[29] = ifelse(in_since >= 0.0, in_since, NaN)
    out[30] = losses
    out[31] = ifelse(since >= 0.0, mark, NaN)
    out[32] = ifelse(since >= 0.0, since, NaN)
    out[33] = ifelse(learned, 1.0, 0.0)
    out
end

# How close learning is to ending if the chart improves no further: `online_end`'s rule read as a fraction. 0 while too
# few chains are in the bulk for the evidence to count (`in_since` -1). Then the smaller of the losses watched over the
# `2 flat_segments` the rule needs and, once there is a mark (`since` >= 0), the transitions since the start
# (`in_since`, or the chains' last move if that came later) over twice those from the start to the mark; before the mark
# the first ratio is below 1/2 and at it both are 1/2. While a chain is outside the bulk, never more than the larger
# of `share_in`, the share of chains in the bulk, and how long learning has waited for it over the wait's bound
# (`online_outwaited`). 1 once learning is `over` (by the evidence, or at the cap). It falls back to 1/2 when the mark
# moves, because the chart improved, and to 0 when the chains leave the bulk.
@traceable function online_learning(transitions, in_since, last_move, losses, since, flat_segments, share_in, over)
    counted = min(1.0, losses / (2.0 * flat_segments))
    from = max(in_since, last_move)
    span = since - from
    timed = ifelse(span > 0.0, min(1.0, (transitions - from) / (2.0 * span)), 1.0)
    waited = ifelse(since >= 0.0, ifelse(span > 0.0, min(1.0, (transitions - from) / (4.0 * span)), 1.0), 0.0)
    outside = ifelse(share_in >= 1.0, 1.0, max(share_in, waited))
    evidence = min(outside, ifelse(since >= 0.0, min(counted, timed), counted))
    ifelse(over, 1.0, ifelse(in_since >= 0.0, evidence, 0.0))
end

# Whether learning has waited long enough for the chains outside the bulk: the time since the start (`in_since`, or
# the chains' last move if that came later) has doubled twice since the last mark (`since`), once for the evidence
# (`online_end_point`) and once more for them. A chain that cannot move, or that its own small step size keeps where
# it is, is then left to the stream, which counts a chain only once it has ended its warm-up in the bulk.
@traceable function online_outwaited(transitions, in_since, last_move, since)
    from = max(in_since, last_move)
    (since >= 0.0) & (in_since >= 0.0) & (transitions - from >= 4.0 * (since - from))
end

# ---------------------------------------------------------------- the stream

# The endings of warm-up at a barrier (`pooled_barrier!` in src/online/pooled.jl), as Float64 masks: with
# the pool settled, a warming chain in the bulk (`arrived`) that was pooled in the round the pool settled
# (`settled_pooled`), or whose own step size is at least a quarter of the shared one, ends its warm-up, as the pooled
# step size's method ends them in a round (`online_pooled_point`). The chains still warming.
@traceable function online_barrier_step(pooled, own_step, shared, reach)
    (pooled > 0.5) | (log(own_step) + shared <= reach)
end

@traceable function online_barrier_end(warming, settled_pooled, own_step, log_step, arrived, pool_settled, growth)
    C = length(warming)
    reach = 2.0 * log(growth)
    shared = 2.0 * log(exp(log_step))
    out = fill(0.0, C)
    for c in 1:C
        eligible = online_barrier_step(settled_pooled[c], own_step[c], shared, reach)
        ends = pool_settled & (warming[c] > 0.5) & (arrived[c] > 0.5) & eligible
        out[c] = ifelse(ends, 0.0, warming[c])
    end
    out
end

# The round in which each chain's trajectory ends, and the earliest of them.
# ---------------------------------------------------------------- chains in groups

# `C`, an entry's chain count, once `n`, the chains one of its inputs holds (its entries or columns), is `C`;
# `DimensionMismatch` otherwise, which an emitted entry returns as status 1 with no output written.
# `online_chains_checked` (online_entries.jl) chains one call an input.
@traceable function online_same_chains(C, n)
    n == C || throw(DimensionMismatch("an input holds another number of chains than the record"))
    C
end

@traceable function online_int_sum(v)
    s = 0
    for i in 1:length(v)
        s = s + v[i]
    end
    s
end
@traceable function online_add_counts(a, b)
    out = fill(0, length(a))
    for i in 1:length(a)
        out[i] = a[i] + b[i]
    end
    out
end

# Accumulate kept divergent draws from a batch's merged `kept_chain` and `kept_div` (first `kept_count` entries)
# into per-chain `kept_divergent` and return `(next_kept_divergent, added_total)`.
@traceable function online_add_kept_div(kept_divergent, kept_chain, kept_div, kept_count)
    out = copy(kept_divergent)
    added = 0
    for k in 1:kept_count
        if kept_div[k]
            c = kept_chain[k]
            out[c] = out[c] + 1
            added = added + 1
        end
    end
    (out, added)
end

# A group's records hold `width` entries a chain, chain `c`'s first `n[c]` in `(c - 1) width + 1 ..`, in the order of
# their rounds. The coordinator reads them in (round, chain) order.
#
# The warming chains' reports in round `round`: as the stream's round would hand them to the pooled step size, the
# reporting chains (1/0), their acceptance (0 elsewhere) and the step size each trajectory ran at (`step` elsewhere,
# which the pooled step size does not read there), whether any chain reported, and how many of each chain's reports are
# now used. `used` is that number before the round. The rounds are asked for in order and a chain ends at most one
# trajectory a round, so only a chain's next report can be this round's: a batch costs its rounds times the chains.
@traceable function online_reports_at(r_round, r_acc, r_step, r_n, used, width, round, step)
    C = length(r_n)
    mask = zeros(C)
    acc = zeros(C)
    at = copy(step)
    now_used = copy(used)
    any = false
    for c in 1:C
        if used[c] < r_n[c]
            k = (c - 1) * width + used[c] + 1
            if r_round[k] == round
                mask[c] = 1.0
                acc[c] = r_acc[k]
                at[c] = r_step[k]
                now_used[c] = used[c] + 1
                any = true
            end
        end
    end
    (mask, acc, at, any, now_used)
end

# The kept draws in (round, chain) order, rounds `first .. last`: their places in the groups' records and how many. As
# in `online_reports_at`, each chain's records are used once, in order.
@traceable function online_kept_order(g_round, g_n, width, first, last, B)
    C = length(g_n)
    order = fill(0, B)
    used = fill(0, C)
    count = 0
    for r in first:last
        for c in 1:C
            if used[c] < g_n[c]
                k = (c - 1) * width + used[c] + 1
                if g_round[k] == r
                    count = count + 1
                    order[count] = k
                    used[c] = used[c] + 1
                end
            end
        end
    end
    (order, count)
end

# The first `count` entries (`online_gather_columns`: columns) of `A` in `order`, the rest zero, `B` in all; into a
# copy of `old` (`online_gather_into`), the rest as in `old`; and the chain of each (`online_gather_chains`).
@traceable function online_gather_columns(A, order, count, B)
    out = zeros(size(A, 1), B)
    for j in 1:count
        for i in 1:size(A, 1)
            out[i, j] = A[i, order[j]]
        end
    end
    out
end
@traceable function online_gather_entries(v, order, count, B)
    out = zeros(B)
    for j in 1:count
        out[j] = v[order[j]]
    end
    out
end
@traceable function online_gather_into(old, v, order, count)
    out = copy(old)
    for j in 1:count
        out[j] = v[order[j]]
    end
    out
end
@traceable function online_gather_chains(old, order, count, width)
    out = copy(old)
    for j in 1:count
        out[j] = div(order[j] - 1, width) + 1
    end
    out
end

# The ended chains as 0/1 and their acceptance (0 where not finite or not ended).
@traceable function online_mask_float(mask)
    C = length(mask)
    out = zeros(C)
    for c in 1:C
        out[c] = ifelse(mask[c], 1.0, 0.0)
    end
    out
end
@traceable function online_ended_acceptance(ended, Pacc)
    C = length(ended)
    out = zeros(C)
    for c in 1:C
        out[c] = ifelse(ended[c] & isfinite(Pacc[c]), Pacc[c], 0.0)
    end
    out
end

# The pooled state's start (`PooledStep(log.(step))`): each chain's step size from its log step size, their logarithms,
# the mean of those, each chain's own `1 / step^2` and the median of its logarithm. Only the chains in the chart
# (`in_chart`) make the mean and the median: for the median, any other stands at the mean.
@traceable function online_pool_start(log_step, in_chart)
    C = length(log_step)
    step = zeros(C)
    logs = zeros(C)
    own = zeros(C)
    own_logs = zeros(C)
    total = 0.0
    members = 0
    for c in 1:C
        step[c] = exp(log_step[c])
        logs[c] = log(step[c])
        total = total + ifelse(in_chart[c], logs[c], 0.0)
        members = members + ifelse(in_chart[c], 1, 0)
        own[c] = exp(-2 * logs[c])
        own_logs[c] = log(own[c])
    end
    shared = total / max(members, 1)
    for c in 1:C
        own_logs[c] = ifelse(in_chart[c], own_logs[c], -2 * shared)
    end
    (step, shared, own, online_median(own_logs))
end

# ---------------------------------------------------------------- chains outside the chart (`in_chart` false)

# `v` if `keep`, else zeros: of a chart's control, the model's own coordinates; of a metric's directions, none.
@traceable function online_vector_if(v, keep)
    out = copy(v)
    for i in 1:length(v)
        out[i] = ifelse(keep, v[i], 0.0)
    end
    out
end
@traceable function online_matrix_if(A, keep)
    out = copy(A)
    for j in 1:size(A, 2)
        for i in 1:size(A, 1)
            out[i, j] = ifelse(keep, A[i, j], 0.0)
        end
    end
    out
end
# `a` if `keep`, else `b`; and the same chain by chain, `keep` a mask over the entries or the columns.
@traceable function online_pick(keep, a, b)
    out = copy(a)
    for i in 1:length(a)
        out[i] = ifelse(keep, a[i], b[i])
    end
    out
end
@traceable function online_pick_entries(keep, a, b)
    out = copy(a)
    for c in 1:length(a)
        out[c] = ifelse(keep[c], a[c], b[c])
    end
    out
end
@traceable function online_pick_columns(keep, A, B)
    out = copy(A)
    for c in 1:size(A, 2)
        for i in 1:size(A, 1)
            out[i, c] = ifelse(keep[c], A[i, c], B[i, c])
        end
    end
    out
end
# Whether a chart may be taken: some chain has a say (`asked`), and each that has sits in it.
@traceable function online_bulk_sits(sitting, asked)
    some = false
    ok = true
    for c in 1:length(asked)
        some = some | asked[c]
        ok = ok & (sitting[c] | !asked[c])
    end
    some & ok
end
# The starts in the bulk: a finite log density within `band` of the upper quartile of the starts' (`in_bulk`).
@traceable function online_start_bulk(LP, band)
    lp = copy(LP)
    for c in 1:length(LP)
        lp[c] = ifelse(isfinite(LP[c]), LP[c], -Inf)
    end
    edge = online_upper_quartile(lp) - band
    out = fill(false, length(LP))
    for c in 1:length(LP)
        out[c] = isfinite(lp[c]) & (lp[c] >= edge)
    end
    out
end
# The chains of `now` that were not in `before`.
@traceable function online_newly(before, now)
    C = length(now)
    out = fill(false, C)
    for c in 1:C
        out[c] = now[c] & !before[c]
    end
    out
end
# The log densities with every chain outside the chart at the lowest of those in it, so that only the latter say where
# the bulk is, however many are outside; and an arrival mask without the chains outside.
@traceable function online_lowest_outside(F, in_chart)
    lowest = Inf
    for c in 1:length(F)
        lowest = ifelse(in_chart[c], min(lowest, F[c]), lowest)
    end
    out = copy(F)
    for c in 1:length(F)
        out[c] = ifelse(in_chart[c], F[c], lowest)
    end
    out
end
@traceable function online_members_arrived(arrived, in_chart)
    out = copy(arrived)
    for c in 1:length(arrived)
        out[c] = ifelse(in_chart[c], arrived[c], 0.0)
    end
    out
end

# F outside the chart lacks its volume. Check membership before admitting new chains at the barrier.
@traceable function online_barrier_bulk(F, PF, in_chart, bulk_band)
    chart_F = online_lowest_outside(F, in_chart)
    arrived = online_arrived(chart_F, PF, online_bools(length(F), false), bulk_band)
    online_members_arrived(arrived, in_chart)
end

# The carried step sizes, which are for the chart: NaN, so searched, for a chain that starts outside it.
@traceable function online_carried_steps(log_step, in_chart)
    out = copy(log_step)
    for c in 1:length(log_step)
        out[c] = ifelse(in_chart[c], log_step[c], NaN)
    end
    out
end
@traceable function online_joined_steps(log_step, joined, shared)
    out = copy(log_step)
    for c in 1:length(log_step)
        out[c] = ifelse(joined[c], shared, log_step[c])
    end
    out
end

# The round in which the first chains' warm-up ended (0 if none has), and the most transitions any of them completed.
@traceable function online_pool_round(ended_round, completed)
    first = 0
    for c in 1:length(ended_round)
        r = ended_round[c]
        if r > 0
            first = ifelse(first == 0, r, min(first, r))
        end
    end
    most = 0.0
    for c in 1:length(ended_round)
        if (first > 0) & (ended_round[c] == first)
            most = max(most, completed[c])
        end
    end
    (first, most)
end

# The chains whose trajectory ended in the round while they were warming up.
@traceable function online_ended(done, was_warming)
    C = length(done)
    out = fill(false, C)
    for c in 1:C
        out[c] = done[c] & (was_warming[c] > 0.5)
    end
    out
end

# What every binding that needs the chart takes: the chart's control, where the effects and the shared values are,
# and the runtime model `data` record (opaque; `NamedTuple()` for a data-free target). The entries never read it; a
# chart family's bindings read the chart's numbers from `control` (online_family.jl) and give `data` to the model's
# kernels.
@traceable online_frame_control(control, effects, shared, form, data) = (; control, effects, shared, form, data)
# Its fields besides `control`, in order: what the model's kernels read, and what a family's `unpack` takes after it.
const FRAME_FIELDS = (:effects, :shared, :form, :data)

# Whether `control` holds a carried chart: non-zero flag, every entry finite, and a positive diagonal of `L`.
@traceable function online_control_valid(control, J, p)
    ok = isfinite(control[1]) & (control[1] != 0.0)
    for i in 2:length(control)
        ok = ok & isfinite(control[i])
    end
    o = 1 + 2 * J + J * p + p
    for k in 1:p
        ok = ok & (control[o + (k - 1) * p + k] > 0.0)
    end
    ok
end

# Which chains' log step sizes need a first-step search: non-finite, or whose `exp` overflows or underflows to 0.
@traceable function online_bad_log_step(log_step)
    C = length(log_step)
    out = fill(false, C)
    for c in 1:C
        l = log_step[c]
        s = exp(l)
        out[c] = !(isfinite(l) & isfinite(s) & (s > 0.0))
    end
    out
end

# A copy of `log_step` with every bad entry replaced by `fallback`.
@traceable function online_replace_bad_log_step(log_step, fallback)
    C = length(log_step)
    out = copy(log_step)
    for c in 1:C
        l = log_step[c]
        s = exp(l)
        if !(isfinite(l) & isfinite(s) & (s > 0.0))
            out[c] = fallback
        end
    end
    out
end

# A value as a new one (RKM assigns a local from a call), and the constants RKM cannot take as bare names.
@traceable online_copy(x) = copy(x)
@traceable online_first(v) = v[1]
@traceable online_nan(x) = NaN + 0.0 * x
@traceable online_nan_like(v) = fill(NaN, length(v))
@traceable online_nan_fill(n) = fill(NaN, n)
@traceable online_lowest_fill(n) = fill(-Inf, n)
