# The first stage: L-BFGS lanes to the pooled MALA level, then every step a draw, each lane ended at its stop, low
# lanes started again from fresh points. It is written once as ReactiveKernelMethods kernels and `@traceable`
# functions: run natively here, and emitted to JAX and to ReactiveKernels' portable C++.
#
# Everything here is written so that it can be emitted, as in online_methods.jl: helpers read and write single
# elements, loops are over unit ranges or `while`, and there is no `sort`, `clamp` or integer power.

# ---------------------------------------------------------------- the level

# Proposals before a level is fitted, proposals above the crossing before it is reported, and the bulk's width in log
# density, FIRST_BULK sqrt(d / 2).
const FIRST_MIN_POINTS = 64
const FIRST_MIN_ABOVE = 32
const FIRST_BULK = 10.0

first_bulk_width(d) = FIRST_BULK * sqrt(d / 2)

# The entries of `x` and `y` where `take` holds, in lane order, then put in order of `x` by a stable bottom-up merge
# sort (an equal `x` keeps the earlier entry first, as numpy's argsort with kind="stable"). Returns them in the first
# `m` places of two vectors as long as `x`, and m.
@traceable function first_sorted_batch(x, y, take)
    n = length(x)
    bx = zeros(n)
    by = zeros(n)
    m = 0
    for i in 1:n
        if take[i]
            m += 1
            bx[m] = x[i]
            by[m] = y[i]
        end
    end
    tx = zeros(n)
    ty = zeros(n)
    width = 1
    while width < m
        lo = 1
        while lo <= m
            mid = min(lo + width, m + 1)
            hi = min(lo + 2 * width, m + 1)
            a = lo
            b = mid
            for o in lo:hi-1
                left = false
                if a < mid
                    if b >= hi
                        left = true
                    else
                        left = bx[a] <= bx[b]
                    end
                end
                if left
                    tx[o] = bx[a]
                    ty[o] = by[a]
                    a += 1
                else
                    tx[o] = bx[b]
                    ty[o] = by[b]
                    b += 1
                end
            end
            lo = lo + 2 * width
        end
        for i in 1:m
            bx[i] = tx[i]
            by[i] = ty[i]
        end
        width = 2 * width
    end
    (bx, by, m)
end

# The pool (its first `pn` entries, in order of `px`) with the batch's first `m` entries (in order of `bx`) merged in:
# an entry of the pool goes before an equal one of the batch. The order is that of a stable sort of the proposals in
# the order they were added (Pooled's concatenation).
@traceable function first_pool_merge(px, py, pn, bx, by, m)
    nx = copy(px)
    ny = copy(py)
    i = pn
    j = m
    o = pn + m
    while j >= 1
        pool = false
        if i >= 1
            pool = px[i] > bx[j]
        end
        if pool
            nx[o] = px[i]
            ny[o] = py[i]
            i -= 1
        else
            nx[o] = bx[j]
            ny[o] = by[j]
            j -= 1
        end
        o -= 1
    end
    (nx, ny, pn + m)
end

# scipy.optimize.isotonic_regression(y, increasing=False).x for the first `pn` entries of `py`: SciPy's PAVA
# (Busing 2022, as scipy/optimize/_pava/pava_pybind.cpp, unit weights) on the reversed values, read back in order.
# The work arrays have the pool's capacity (a size JAX knows when it traces; `pn` is data), of which the first `pn`
# entries are used.
@traceable function first_decreasing_fit(py, pn)
    capacity = length(py)
    v = zeros(capacity)
    w = zeros(capacity)
    for i in 1:pn
        v[i] = py[pn+1-i]
        w[i] = 1.0
    end
    b = 1
    prev_v = v[1]
    prev_w = w[1]
    i = 2
    while i <= pn
        b += 1
        xb = v[i]
        wb = w[i]
        if prev_v >= xb
            b -= 1
            sb = prev_w * prev_v + wb * xb
            wb = wb + prev_w
            xb = sb / wb
            up = i < pn
            if up
                up = xb >= v[i+1]
            end
            while up
                i += 1
                sb = sb + w[i] * v[i]
                wb = wb + w[i]
                xb = sb / wb
                up = i < pn
                if up
                    up = xb >= v[i+1]
                end
            end
            down = b > 1
            if down
                down = v[b-1] >= xb
            end
            while down
                b -= 1
                sb = sb + w[b] * v[b]
                wb = wb + w[b]
                xb = sb / wb
                down = b > 1
                if down
                    down = v[b-1] >= xb
                end
            end
        end
        v[b] = xb
        prev_v = xb
        w[b] = wb
        prev_w = wb
        i += 1
    end
    # block k holds w[k] entries (unit weights add up exactly); the reversed fit is the blocks' values in order
    fit = zeros(capacity)
    pos = 1
    for k in 1:b
        c = 0.0
        while c < w[k]
            fit[pn+1-pos] = v[k]
            pos += 1
            c += 1.0
        end
    end
    fit
end

# level.crossing on the pool (in order of `px`): NaN with fewer than `min_above` fitted values below zero, -Inf when
# the fit is below zero from the lowest log density on, else the midpoint of the log densities on either side of its
# first value below zero.
@traceable function first_crossing(px, py, pn, min_above)
    fit = first_decreasing_fit(py, pn)
    count = 0
    first = 0
    for j in 1:pn
        if fit[j] < 0.0
            count += 1
            if first == 0
                first = j
            end
        end
    end
    level = NaN
    if count >= min_above
        if first == 1
            level = -Inf
        else
            level = 0.5 * (px[first-1] + px[first])
        end
    end
    level
end

# The level after the pool has grown to `pn` (Pooled.add): fitted again when `refit` holds and there are at least
# `min_points` proposals, else as it was.
@traceable function first_refit(px, py, pn, refit, level, min_points, min_above)
    out = level
    if refit & (pn >= min_points)
        out = first_crossing(px, py, pn, min_above)
    end
    out
end

# level.stopped_rising on a lane's own log densities since it began, the first `len` entries of `own`: whether they
# changed by less than `width` over the later half, and by more than it over the first half.
@traceable function first_stopped_rising(own, len, width)
    k = len - 1
    half = div(k, 2)
    flat = false
    risen = false
    if half >= 1
        flat = abs(own[len] - own[half+1]) < width
        risen = abs(own[half+1] - own[1]) > width
    end
    (flat, risen)
end

# One state k (counted from 0) of a stop at the level, for all lanes: the pooled stop, the two-sided one (`two_sided`)
# or a fixed level (`given`: the level is the one passed in and nothing is fitted). `lp` holds each lane's log density
# at k (a lane without a new state keeps its last), `shift` the proposals' shifts, `has` the lanes with a proposal
# at k; `last` says that no state follows. The pool (`pool_x`, `pool_y`: its first `pool_n` proposals, in order of log
# density), `level`, `added` (proposals the fit has not seen), `running`, `stop` (-1: not yet) and the two-sided stop's
# `lo` and `hi` are the stop's state. Masks are Float64 (1 or 0). The fit is redone at every state up to 512, then at
# every eighth and at `last`. Returns the next pool_x, pool_y, pool_n, level, added, lo, hi, stop and running.
@traceable function first_level_update(k, lp, shift, has, last, two_sided, given, running, stop, lo, hi, pool_x,
                                       pool_y, pool_n, level, added, min_points, min_above)
    n = length(lp)
    feed = fill(false, n)
    for i in 1:n
        feed[i] = (running[i] > 0.5) & (has[i] > 0.5) & ifelse(given, false, true)
    end
    batch = first_sorted_batch(lp, shift, feed)
    merged = first_pool_merge(pool_x, pool_y, pool_n, batch[1], batch[2], batch[3])
    now_added = added | (batch[3] > 0)
    refit = now_added & ((k < 512.0) | (k - 8.0 * floor(k / 8.0) == 0.0) | last)
    next_level = first_refit(merged[1], merged[2], merged[3], refit, level, min_points, min_above)
    next_added = now_added & ifelse(refit, false, true)
    fitted = ifelse(isnan(next_level), false, true)
    next_lo = copy(lo)
    next_hi = copy(hi)
    next_stop = copy(stop)
    next_running = copy(running)
    for i in 1:n
        if (running[i] > 0.5) & (has[i] > 0.5) & two_sided
            next_lo[i] = min(lo[i], lp[i])
            next_hi[i] = max(hi[i], lp[i])
        end
        reached = two_sided ? (next_lo[i] < next_level) & (next_hi[i] >= next_level) : lp[i] >= next_level
        if (running[i] > 0.5) & reached & fitted
            next_stop[i] = k
            next_running[i] = 0.0
        end
    end
    (merged[1], merged[2], merged[3], next_level, next_added, next_lo, next_hi, next_stop, next_running)
end

# The same as a method of its own (first_level, first_level_over).
@kernel first_level_point(k, lp, shift, has, last, two_sided, given, running, stop, lo, hi, pool_x, pool_y, pool_n,
                          level, added, min_points, min_above) = begin
    up = first_level_update(k, lp, shift, has, last, two_sided, given, running, stop, lo, hi, pool_x, pool_y, pool_n,
                            level, added, min_points, min_above)
    next_pool_x = up[1]
    next_pool_y = up[2]
    next_pool_n = up[3]
    next_level = up[4]
    next_added = up[5]
    next_lo = up[6]
    next_hi = up[7]
    next_stop = up[8]
    next_running = up[9]
end

const FIRST_LEVEL_OUTPUTS = (:next_pool_x, :next_pool_y, :next_pool_n, :next_level, :next_added, :next_lo, :next_hi,
                             :next_stop, :next_running)

@kernel first_evaluate!(s) = begin
end

"""
    FirstLevel

The stop at the level as a ReactiveKernelMethods method for `lanes` lanes and a pool of at most `capacity`
proposals: `first_level(lanes, capacity)`. `first_level_over(m, lp, shift, has; rule, level)` applies it to stored
lanes, arrays (lane, state), with the pooled stop (`rule = :pooled`), the two-sided one (`:two_sided`) or a fixed
`level` (`:fixed`).
"""
struct FirstLevel{S,P}
    method::S
    prepared::P
    lanes::Int
    capacity::Int
end

function first_level(lanes::Integer, capacity::Integer)
    n, P = Int(lanes), Int(capacity)
    v = zeros(n)
    method = compile_state_transition(first_level_point, first_evaluate!,
        (; k = 0.0, lp = v, shift = v, has = v, last = false, two_sided = false, given = false, running = ones(n),
           stop = fill(-1.0, n), lo = fill(Inf, n), hi = fill(-Inf, n), pool_x = zeros(P), pool_y = zeros(P), pool_n = 0,
           level = NaN, added = false, min_points = FIRST_MIN_POINTS, min_above = FIRST_MIN_ABOVE);
        hints = (; up = (zeros(P), zeros(P), 0, 0.0, false, v, v, v, v)), outputs = FIRST_LEVEL_OUTPUTS)
    FirstLevel(method, prepare_julia(method), n, P)
end

# The state of a stop before its first state.
first_level_state(m::FirstLevel; level = NaN) =
    (; running = ones(m.lanes), stop = fill(-1.0, m.lanes), lo = fill(Inf, m.lanes), hi = fill(-Inf, m.lanes),
       pool_x = zeros(m.capacity), pool_y = zeros(m.capacity), pool_n = 0, level = Float64(level), added = false)

# One state of the stop: returns the next state.
function first_level_at(m::FirstLevel, s, k, lp, shift, has; last = false, rule = :pooled)
    out = transition!(m.prepared; k = Float64(k), lp = collect(Float64, lp), shift = collect(Float64, shift),
                      has = Float64.(has), last = Bool(last), two_sided = rule === :two_sided, given = rule === :fixed,
                      s.running, s.stop, s.lo, s.hi, s.pool_x, s.pool_y, s.pool_n, s.level, s.added)
    (; running = copy(out.next_running), stop = copy(out.next_stop), lo = copy(out.next_lo), hi = copy(out.next_hi),
     pool_x = copy(out.next_pool_x), pool_y = copy(out.next_pool_y), pool_n = Int(out.next_pool_n),
     level = Float64(out.next_level), added = Bool(out.next_added))
end

function first_level_over(m::FirstLevel, lp::AbstractMatrix, shift::AbstractMatrix, has::AbstractMatrix;
                          rule::Symbol = :pooled, level = NaN)
    rule in (:pooled, :two_sided, :fixed) || throw(ArgumentError("unknown rule $rule"))
    T = size(lp, 2)
    s = first_level_state(m; level = rule === :fixed ? level : NaN)
    trace = Float64[]
    for k in 0:T-1
        s = first_level_at(m, s, k, lp[:, k+1], shift[:, k+1], has[:, k+1]; last = k == T - 1, rule)
        push!(trace, s.level)
        any(>(0.5), s.running) || break
    end
    stop = round.(Int, s.stop)
    stop, vcat(trace, fill(trace[end], T - length(trace)))
end

# ---------------------------------------------------------------- the MALA probe

# The curvature pairs kept for the probe's diagonal; `first_pair_count()` gives it inside a kernel as a
# literal (a size JAX knows when it traces).
const FIRST_PAIRS = 6
@traceable first_pair_count() = 6

# The curvature memory (alpha, S, Z; S and Z hold one pair per row, the newest last) with the pair of the lane's step
# from (xp, gp) to (xk, gk) added, if `take` and the pair gives a finite positive diagonal (BlackJAX's
# lbfgs_recover_alpha: Pathfinder's diagonal recursion). Gradients are of the log density.
@traceable function first_with_pair(alpha, S, Z, xp, gp, xk, gk, take)
    J = size(S, 1)
    d = length(alpha)
    s = zeros(d)
    z = zeros(d)
    sz = 0.0
    zz = 0.0
    for i in 1:d
        s[i] = xk[i] - xp[i]
        z[i] = -(gk[i] - gp[i])
        sz = sz + s[i] * z[i]
        zz = zz + z[i] * z[i]
    end
    pred = sz > 1e-12 * sqrt(zz)
    new_alpha = copy(alpha)
    if pred
        a = 0.0
        b = 0.0
        c = 0.0
        for i in 1:d
            a = a + alpha[i] * (z[i] * z[i])
            b = b + z[i] * s[i]
            c = c + (s[i] * s[i]) / alpha[i]
        end
        for i in 1:d
            inv_alpha = a / (b * alpha[i]) + (z[i] * z[i]) / b - (a * (s[i] * s[i])) / (b * c * (alpha[i] * alpha[i]))
            new_alpha[i] = 1.0 / inv_alpha
        end
    end
    ok = take & pred
    for i in 1:d
        ok = ok & isfinite(new_alpha[i]) & (new_alpha[i] > 0.0)
    end
    nalpha = copy(alpha)
    nS = copy(S)
    nZ = copy(Z)
    if ok
        for j in 1:J-1
            for i in 1:d
                nS[j, i] = S[j+1, i]
                nZ[j, i] = Z[j+1, i]
            end
        end
        for i in 1:d
            nS[J, i] = s[i]
            nZ[J, i] = z[i]
            nalpha[i] = new_alpha[i]
        end
    end
    (nalpha, nS, nZ)
end

# Upper triangular R: its inverse, by back substitution column by column.
@traceable function first_upper_inverse(R)
    J = size(R, 1)
    X = zeros(J, J)
    for c in 1:J
        for rr in 1:J
            r = J + 1 - rr
            v = r == c ? 1.0 : 0.0
            for l in r+1:J
                v = v - R[r, l] * X[l, c]
            end
            X[r, c] = v / R[r, r]
        end
    end
    X
end

# BlackJAX's lbfgs_inverse_hessian_factors(S', Z', alpha): beta (d x 2J: alpha z_j, then s_j) and gamma (2J x 2J), so
# that the L-BFGS inverse Hessian is diag(alpha) + beta gamma beta'.
@traceable function first_factors(alpha, S, Z)
    J = size(S, 1)
    d = length(alpha)
    StZ = zeros(J, J)
    for i in 1:J
        for j in 1:J
            v = 0.0
            for l in 1:d
                v = v + S[i, l] * Z[j, l]
            end
            StZ[i, j] = v
        end
    end
    R = zeros(J, J)
    for i in 1:J
        for j in i:J
            R[i, j] = StZ[i, j]
        end
        R[i, i] = R[i, i] + 2.220446049250313e-16
    end
    Rinv = first_upper_inverse(R)
    minvR = zeros(J, J)
    for i in 1:J
        for j in 1:J
            minvR[i, j] = -Rinv[i, j]
        end
    end
    # A = (sqrt(alpha) Z')' (sqrt(alpha) Z') + diag(eta)
    A = zeros(J, J)
    for i in 1:J
        for j in 1:J
            v = 0.0
            for l in 1:d
                ra = sqrt(alpha[l])
                v = v + (ra * Z[i, l]) * (ra * Z[j, l])
            end
            A[i, j] = v
        end
        A[i, i] = A[i, i] + StZ[i, i]
    end
    AM = zeros(J, J)
    for i in 1:J
        for j in 1:J
            v = 0.0
            for l in 1:J
                v = v + A[i, l] * minvR[l, j]
            end
            AM[i, j] = v
        end
    end
    D = zeros(J, J)
    for i in 1:J
        for j in 1:J
            v = 0.0
            for l in 1:J
                v = v + minvR[l, i] * AM[l, j]
            end
            D[i, j] = v
        end
    end
    beta = zeros(d, 2 * J)
    for l in 1:d
        for j in 1:J
            beta[l, j] = alpha[l] * Z[j, l]
            beta[l, J+j] = S[j, l]
        end
    end
    gamma = zeros(2 * J, 2 * J)
    for i in 1:J
        for j in 1:J
            gamma[i, J+j] = minvR[i, j]
            gamma[J+i, j] = minvR[j, i]
            gamma[J+i, J+j] = D[i, j]
        end
    end
    (beta, gamma)
end

# _diagonal: the diagonal of the L-BFGS inverse Hessian, alpha where it is not finite and positive.
@traceable function first_diagonal(alpha, S, Z)
    f = first_factors(alpha, S, Z)
    beta = f[1]
    gamma = f[2]
    d = length(alpha)
    K = size(gamma, 1)
    a = zeros(d)
    for i in 1:d
        q = 0.0
        for j in 1:K
            v = 0.0
            for k in 1:K
                v = v + gamma[j, k] * beta[i, k]
            end
            q = q + beta[i, j] * v
        end
        ai = alpha[i] + q
        a[i] = (isfinite(ai) & (ai > 0.0)) ? ai : alpha[i]
    end
    a
end

# The MALA proposal from x: x + (h/2) a g + sqrt(h a) xi.
@traceable function first_mala_point(x, g, a, h, xi)
    d = length(x)
    xq = zeros(d)
    for i in 1:d
        mf = x[i] + 0.5 * h * a[i] * g[i]
        xq[i] = mf + sqrt(h * a[i]) * xi[i]
    end
    xq
end

# The weighing of the proposal xq (log density lpq, gradient gq): its Metropolis acceptance probability times the
# log-density shift, and times the change of each coordinate in `pop`; zero where the proposal is not finite.
@traceable function first_mala_weigh(x, lp, g, a, h, xq, lpq, gq, pop)
    d = length(x)
    fin = isfinite(lpq)
    for i in 1:d
        fin = fin & isfinite(gq[i])
    end
    s1 = 0.0
    s2 = 0.0
    for i in 1:d
        ha = h * a[i]
        mf = x[i] + 0.5 * h * a[i] * g[i]
        mb = xq[i] + 0.5 * h * a[i] * gq[i]
        u = x[i] - mb
        v = xq[i] - mf
        s1 = s1 + (u * u) / ha
        s2 = s2 + (v * v) / ha
    end
    logr = lpq - lp - 0.5 * s1 + 0.5 * s2
    acc = (fin & isfinite(logr)) ? exp(min(logr, 0.0)) : 0.0
    shift = fin ? acc * (lpq - lp) : 0.0
    change = zeros(length(pop))
    for j in 1:length(pop)
        change[j] = acc * (fin ? xq[pop[j]] - x[pop[j]] : 0.0)
    end
    (shift, change)
end

# One probe of one lane at its iterate xk (log density lpk, gradient gk) reached from (xp, gp): the memory with that
# step's pair (`take`: there was a step), the diagonal, the proposal with the noise `xi`, the model there (`density`,
# bound: x -> (lp, gradient)), and the proposal's shift and coordinate changes. One gradient.
@kernel first_probe_point(alpha, S, Z, xp, gp, xk, lpk, gk, take, xi, h, pop, density) = begin
    memory = first_with_pair(alpha, S, Z, xp, gp, xk, gk, take)
    next_alpha = memory[1]
    next_S = memory[2]
    next_Z = memory[3]
    a = first_diagonal(next_alpha, next_S, next_Z)
    xq = first_mala_point(xk, gk, a, h, xi)
    model = density(xq)
    weighed = first_mala_weigh(xk, lpk, gk, a, h, xq, model[1], model[2], pop)
    shift = weighed[1]
    change = weighed[2]
end

const FIRST_PROBE_OUTPUTS = (:next_alpha, :next_S, :next_Z, :a, :xq, :shift, :change)

# The probe as a method for dimension d, the coordinates `pop` (1-based) and a model `density(x) -> (lp, gradient)`.
function first_probe(d::Integer, pop::AbstractVector{<:Integer}, density)
    v, J = zeros(d), FIRST_PAIRS
    method = compile_state_transition(first_probe_point, first_evaluate!,
        (; alpha = ones(d), S = zeros(J, d), Z = zeros(J, d), xp = v, gp = v, xk = v, lpk = 0.0, gk = v, take = false,
           xi = v, h = Float64(d)^(-1.0 / 3.0), pop = collect(Int, pop));
        bindings = (; density), hints = (; memory = (v, zeros(J, d), zeros(J, d)), a = v, xq = v, model = (0.0, v),
                                          weighed = (0.0, zeros(length(pop)))),
        outputs = FIRST_PROBE_OUTPUTS)
    (; method, prepared = prepare_julia(method))
end

# ---------------------------------------------------------------- every step a draw

# Thin QR of the d x K matrix A by Householder reflections (LAPACK's geqr2 and org2r): Q (d x k) and R (k x K), with
# k = min(d, K). A column that is zero gives no reflection. The draws use Q (L - I) Q' and R gamma R', which do not
# depend on the signs QR picks.
@traceable function first_qr(A)
    d = size(A, 1)
    K = size(A, 2)
    k = min(d, K)
    Rf = copy(A)
    V = zeros(d, k)
    tau = zeros(k)
    for j in 1:k
        alpha = Rf[j, j]
        xx = 0.0
        for i in j+1:d
            xx = xx + Rf[i, j] * Rf[i, j]
        end
        V[j, j] = 1.0
        if xx > 0.0
            norm = sqrt(alpha * alpha + xx)
            beta = alpha >= 0.0 ? -norm : norm
            tau[j] = (beta - alpha) / beta
            scale = 1.0 / (alpha - beta)
            for i in j+1:d
                V[i, j] = Rf[i, j] * scale
                Rf[i, j] = 0.0
            end
            Rf[j, j] = beta
            for l in j+1:K
                w = 0.0
                for i in j:d
                    w = w + V[i, j] * Rf[i, l]
                end
                for i in j:d
                    Rf[i, l] = Rf[i, l] - tau[j] * V[i, j] * w
                end
            end
        end
    end
    Q = zeros(d, k)
    for i in 1:k
        Q[i, i] = 1.0
    end
    for jj in 1:k
        j = k + 1 - jj
        if tau[j] != 0.0
            for l in 1:k
                w = 0.0
                for i in j:d
                    w = w + V[i, j] * Q[i, l]
                end
                for i in j:d
                    Q[i, l] = Q[i, l] - tau[j] * V[i, j] * w
                end
            end
        end
    end
    R = zeros(k, K)
    for i in 1:k
        for l in i:K
            R[i, l] = Rf[i, l]
        end
    end
    (Q, R)
end

# A draw's metric: the L-BFGS inverse Hessian diag(alpha) + beta gamma beta' and its square root
# sqrt(alpha) (I + Q (L - I) Q'), with Q R the QR of beta / sqrt(alpha) and L the Cholesky factor of I + R gamma R'.
# Where that is not finite (`ok` false) the metric is diag(alpha).
@traceable function first_draw_metric(alpha, S, Z)
    f = first_factors(alpha, S, Z)
    beta = f[1]
    gamma = f[2]
    d = length(alpha)
    K = size(beta, 2)
    ra = zeros(d)
    B = zeros(d, K)
    for i in 1:d
        ra[i] = sqrt(alpha[i])
        for j in 1:K
            B[i, j] = beta[i, j] / ra[i]
        end
    end
    qr = first_qr(B)
    Q = qr[1]
    R = qr[2]
    k = size(R, 1)
    RG = zeros(k, K)
    for i in 1:k
        for j in 1:K
            v = 0.0
            for l in 1:K
                v = v + R[i, l] * gamma[l, j]
            end
            RG[i, j] = v
        end
    end
    M = zeros(k, k)
    for i in 1:k
        for j in 1:k
            v = 0.0
            for l in 1:K
                v = v + RG[i, l] * R[j, l]
            end
            M[i, j] = (i == j ? 1.0 : 0.0) + v
        end
    end
    Ms = zeros(k, k)
    for i in 1:k
        for j in 1:k
            Ms[i, j] = 0.5 * (M[i, j] + M[j, i])
        end
    end
    Lc = online_cholesky(Ms)
    ok = true
    for i in 1:k
        for j in 1:k
            ok = ok & isfinite(Lc[i, j])
        end
    end
    for i in 1:d
        for j in 1:k
            ok = ok & isfinite(Q[i, j])
        end
    end
    Qo = zeros(d, k)
    Lo = zeros(k, k)
    for j in 1:k
        for i in 1:d
            Qo[i, j] = ok ? Q[i, j] : 0.0
        end
        for i in 1:k
            Lo[i, j] = ok ? Lc[i, j] : (i == j ? 1.0 : 0.0)
        end
    end
    (beta, gamma, ra, Qo, Lo, ok)
end

# The probe's diagonal under the draws' metric: alpha plus the diagonal of beta gamma beta' where the metric is
# finite, alpha where the sum is not finite and positive.
@traceable function first_draw_diagonal(alpha, beta, gamma, ok)
    d = length(alpha)
    K = size(gamma, 1)
    a = zeros(d)
    for i in 1:d
        q = 0.0
        for j in 1:K
            v = 0.0
            for k in 1:K
                v = v + gamma[j, k] * beta[i, k]
            end
            q = q + beta[i, j] * v
        end
        ai = alpha[i] + (ok ? q : 0.0)
        a[i] = (isfinite(ai) & (ai > 0.0)) ? ai : alpha[i]
    end
    a
end

# The draw from x: x + t H g + sqrt(t) H^(1/2) xi under the metric.
@traceable function first_draw_proposal(x, g, alpha, beta, gamma, ra, Q, Lc, ok, t, xi)
    d = length(x)
    K = size(beta, 2)
    k = size(Q, 2)
    bg = zeros(K)
    for j in 1:K
        v = 0.0
        for i in 1:d
            v = v + beta[i, j] * g[i]
        end
        bg[j] = v
    end
    gb = zeros(K)
    for j in 1:K
        v = 0.0
        for l in 1:K
            v = v + gamma[j, l] * bg[l]
        end
        gb[j] = v
    end
    qu = zeros(k)
    for j in 1:k
        v = 0.0
        for i in 1:d
            v = v + Q[i, j] * xi[i]
        end
        qu[j] = v
    end
    lq = zeros(k)
    for i in 1:k
        v = 0.0
        for j in 1:k
            v = v + (Lc[i, j] - (i == j ? 1.0 : 0.0)) * qu[j]
        end
        lq[i] = v
    end
    xp = zeros(d)
    st = sqrt(t)
    for i in 1:d
        bgb = 0.0
        for j in 1:K
            bgb = bgb + beta[i, j] * gb[j]
        end
        qq = 0.0
        for j in 1:k
            qq = qq + Q[i, j] * lq[j]
        end
        hg = alpha[i] * g[i] + (ok ? bgb : 0.0)
        sh = ra[i] * (xi[i] + qq)
        xp[i] = x[i] + t * hg + st * sh
    end
    xp
end

# The draw taken or refused: refused (`wild`) when the model is not finite there or the log density falls by more than
# `loss` (3 d); then t is quartered, else doubled back towards 1, and the step's pair joins the memory as in the probe.
@traceable function first_draw_after(x, lp, g, alpha, S, Z, t, xp, lpp, gp, loss)
    d = length(x)
    fin = isfinite(lpp)
    for i in 1:d
        fin = fin & isfinite(gp[i])
    end
    wild = ifelse(fin, false, true) | (lpp < lp - loss)
    move = ifelse(wild, false, true)
    memory = first_with_pair(alpha, S, Z, x, g, xp, gp, move)
    nx = zeros(d)
    ng = zeros(d)
    for i in 1:d
        nx[i] = move ? xp[i] : x[i]
        ng[i] = move ? gp[i] : g[i]
    end
    nlp = move ? lpp : lp
    nt = wild ? t / 4.0 : min(1.0, 2.0 * t)
    (nx, nlp, ng, memory[1], memory[2], memory[3], nt, wild)
end

# One state of a draws lane (draw_runner's step): from the state (x, lp, g, curvature memory alpha, S, Z, step factor t)
# its MALA probe with the noise `xi_q`, then its draw with the noise `xi_z`. Two gradients.
@kernel first_draw_point(x, lp, g, alpha, S, Z, t, xi_q, xi_z, h, pop, loss, density) = begin
    metric = first_draw_metric(alpha, S, Z)
    a = first_draw_diagonal(alpha, metric[1], metric[2], metric[6])
    xq = first_mala_point(x, g, a, h, xi_q)
    probed = density(xq)
    weighed = first_mala_weigh(x, lp, g, a, h, xq, probed[1], probed[2], pop)
    shift = weighed[1]
    change = weighed[2]
    xp = first_draw_proposal(x, g, alpha, metric[1], metric[2], metric[3], metric[4], metric[5], metric[6], t, xi_z)
    drawn = density(xp)
    after = first_draw_after(x, lp, g, alpha, S, Z, t, xp, drawn[1], drawn[2], loss)
    next_x = after[1]
    next_lp = after[2]
    next_g = after[3]
    next_alpha = after[4]
    next_S = after[5]
    next_Z = after[6]
    next_t = after[7]
    wild = after[8]
end

const FIRST_DRAW_OUTPUTS = (:next_x, :next_lp, :next_g, :next_alpha, :next_S, :next_Z, :next_t, :wild, :a, :shift, :change)

# A draws lane's first state at x with log density lp and gradient g, without curvature memory: the first metric
# 1 / |g| between 1e-8 and 100.
@traceable function first_draw_alpha(g)
    d = length(g)
    alpha = zeros(d)
    for i in 1:d
        alpha[i] = min(max(1.0 / abs(g[i]), 1e-8), 1e2)
    end
    alpha
end

# The draws step as a method for dimension d, the coordinates `pop` (1-based) and a model `density(x) -> (lp, gradient)`.
function first_draws(d::Integer, pop::AbstractVector{<:Integer}, density)
    v, J = zeros(d), FIRST_PAIRS
    K = 2 * J
    k = min(d, K)
    method = compile_state_transition(first_draw_point, first_evaluate!,
        (; x = v, lp = 0.0, g = v, alpha = ones(d), S = zeros(J, d), Z = zeros(J, d), t = 1.0, xi_q = v, xi_z = v,
           h = Float64(d)^(-1.0 / 3.0), pop = collect(Int, pop), loss = 3.0 * d);
        bindings = (; density),
        hints = (; metric = (zeros(d, K), zeros(K, K), v, zeros(d, k), zeros(k, k), false), a = v, xq = v,
                   probed = (0.0, v), weighed = (0.0, zeros(length(pop))), xp = v, drawn = (0.0, v),
                   after = (v, 0.0, v, v, zeros(J, d), zeros(J, d), 0.0, false)),
        outputs = FIRST_DRAW_OUTPUTS)
    (; method, prepared = prepare_julia(method))
end

# ---------------------------------------------------------------- the L-BFGS lane (SciPy's L-BFGS-B)
#
# SciPy 1.18's L-BFGS-B (scipy/optimize/src/lbfgsb.c) without bounds, as `minimize(method="L-BFGS-B")` drives it with
# maxcor 10, ftol 2.2204460492503131e-09, gtol 1e-5 and maxls 20, on minus the log density. Without bounds its step is
# the L-BFGS step: the generalized Cauchy point is x - g / theta (theta = 1 while there are no pairs) and the subspace
# minimization over all variables gives z = x - H g with H the inverse of its compact L-BFGS matrix (theta I and the
# pairs). H g is computed here by the two-loop recursion, which is the same H in exact arithmetic; lnsrlb, dcsrch and
# dcstep (the Moré–Thuente line search, ftol 1e-3, gtol 0.9, xtol 0.1, first step 1 / |d| on the first iteration) are
# line for line. A trial point without a finite log density and gradient is given a stand-in value and gradient: a
# parabola from the iterate the line search started at with its minimum at 1/4 of the step.
#
# One lane is a vector of numbers `ls` (positions below), the vectors x (the point: the iterate, or the trial point
# that awaits its evaluation), g (the minimized function's gradient there), t and r (the iterate the line search
# started at and its gradient; after an iterate, r is the gradient change), dv (the direction), z (the point of a
# full step) and glp (the model's gradient at the last point evaluated), and the memory: WS and WY (one pair per row,
# a ring of FIRST_MEMORY rows from `head`) with SY (each pair's s'y as L-BFGS-B keeps it).
#
#  1 mode: 0 a direction is next, 1 a trial point awaits its evaluation, 2 at an iterate, 3 ended
#  2 status: -1 running, 0 converged, 1 at the iteration bound, 2 abnormal end (SciPy's 0, 1, 2), 3 halted by its caller
#  3 f  4 fold  5 stp  6 dnorm  7 dtd  8 stpmx  9 gd  10 gdold  11 theta  12 col  13 head  14 iter  15 ifun  16 iback
#  17 nfgv  18 sbgnrm  19 nit (iterations the driver counted)  20 maxiter
#  21-35 dcsrch's: brackt, stage, ginit, gtest, gx, gy, finit, fx, fy, stx, sty, stmin, stmax, width, width1
#  36 evaluations (the starting point's included)  37 trial points without a finite value  38 iterates recorded at the
#  last of those  39 unasked (an iterate at such a point, evaluated again when it is recorded)  40 the model's log
#  density at the last iterate  41 whether it and its gradient are finite  42 itail  43 iupdat  44 nskip
#  45 iterates recorded  46 the model's log density at the last point evaluated  47 that point was refused
#  48 an iterate was just reached

const FIRST_MEMORY = 10
const FIRST_LANE_SCALARS = 48
const FIRST_MAXLS = 20

# MINPACK-2's dcstep (lbfgsb.c): the safeguarded step of the Moré–Thuente line search. Returns stx, fx, dx, sty, fy,
# dy, the new step and brackt.
@traceable function first_dcstep(stx, fx, dx, sty, fy, dy, stp, fp, dp, brackt, stpmin, stpmax)
    sgnd = dp * (dx / abs(dx))
    stpf = 0.0
    nbrackt = brackt
    if fp > fx
        theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp
        s = max(abs(theta), max(abs(dx), abs(dp)))
        gamma = s * sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s))
        if stp < stx
            gamma = -gamma
        end
        p = (gamma - dx) + theta
        q = ((gamma - dx) + gamma) + dp
        r = p / q
        stpc = stx + r * (stp - stx)
        stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx)
        if abs(stpc - stx) < abs(stpq - stx)
            stpf = stpc
        else
            stpf = stpc + (stpq - stpc) / 2.0
        end
        nbrackt = true
    elseif sgnd < 0.0
        theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp
        s = max(abs(theta), max(abs(dx), abs(dp)))
        gamma = s * sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s))
        if stp > stx
            gamma = -gamma
        end
        p = (gamma - dp) + theta
        q = ((gamma - dp) + gamma) + dx
        r = p / q
        stpc = stp + r * (stx - stp)
        stpq = stp + (dp / (dp - dx)) * (stx - stp)
        if abs(stpc - stp) > abs(stpq - stp)
            stpf = stpc
        else
            stpf = stpq
        end
        nbrackt = true
    elseif abs(dp) < abs(dx)
        theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp
        s = max(abs(theta), max(abs(dx), abs(dp)))
        gamma = s * sqrt(max(0.0, (theta / s) * (theta / s) - (dx / s) * (dp / s)))
        if stp > stx
            gamma = -gamma
        end
        p = (gamma - dp) + theta
        q = (gamma + (dx - dp)) + gamma
        r = p / q
        stpc = 0.0
        if (r < 0.0) & (gamma != 0.0)
            stpc = stp + r * (stx - stp)
        elseif stp > stx
            stpc = stpmax
        else
            stpc = stpmin
        end
        stpq = stp + (dp / (dp - dx)) * (stx - stp)
        if brackt
            if abs(stpc - stp) < abs(stpq - stp)
                stpf = stpc
            else
                stpf = stpq
            end
            if stp > stx
                stpf = min(stp + 0.66 * (sty - stp), stpf)
            else
                stpf = max(stp + 0.66 * (sty - stp), stpf)
            end
        else
            if abs(stpc - stp) > abs(stpq - stp)
                stpf = stpc
            else
                stpf = stpq
            end
            stpf = min(stpmax, stpf)
            stpf = max(stpmin, stpf)
        end
    else
        if brackt
            theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp
            s = max(abs(theta), max(abs(dy), abs(dp)))
            gamma = s * sqrt((theta / s) * (theta / s) - (dy / s) * (dp / s))
            if stp > sty
                gamma = -gamma
            end
            p = (gamma - dp) + theta
            q = ((gamma - dp) + gamma) + dy
            r = p / q
            stpc = stp + r * (sty - stp)
            stpf = stpc
        elseif stp > stx
            stpf = stpmax
        else
            stpf = stpmin
        end
    end
    nstx = stx
    nfx = fx
    ndx = dx
    nsty = sty
    nfy = fy
    ndy = dy
    if fp > fx
        nsty = stp
        nfy = fp
        ndy = dp
    else
        if sgnd < 0.0
            nsty = stx
            nfy = fx
            ndy = dx
        end
        nstx = stp
        nfx = fp
        ndx = dp
    end
    (nstx, nfx, ndx, nsty, nfy, ndy, stpf, nbrackt)
end

# MINPACK-2's dcsrch after its start (lbfgsb.c; ftol 1e-3, gtol 0.9, xtol 0.1, stpmin 0): from the value f and slope g
# at the step `stp` and the search's numbers `ls[21:35]`, whether the search has ended (convergence or a warning:
# the point at `stp` is the next iterate), else the next step. Returns (ended, stp, the search's numbers).
@traceable function first_dcsrch(f, g, stp, stpmax, s)
    ftol = 1e-3
    gtol = 0.9
    xtol = 0.1
    stpmin = 0.0
    brackt = s[21] > 0.5
    stage = s[22]
    ginit = s[23]
    gtest = s[24]
    gx = s[25]
    gy = s[26]
    finit = s[27]
    fx = s[28]
    fy = s[29]
    stx = s[30]
    sty = s[31]
    stmin = s[32]
    stmax = s[33]
    width = s[34]
    width1 = s[35]
    ftest = finit + stp * gtest
    if (stage == 1.0) & (f <= ftest) & (g >= 0.0)
        stage = 2.0
    end
    ended = false
    if brackt & ((stp <= stmin) | (stp >= stmax))
        ended = true
    end
    if brackt & ((stmax - stmin) <= xtol * stmax)
        ended = true
    end
    if (stp == stpmax) & (f <= ftest) & (g <= gtest)
        ended = true
    end
    if (stp == stpmin) & ((f > ftest) | (g >= gtest))
        ended = true
    end
    if (f <= ftest) & (abs(g) <= gtol * (-ginit))
        ended = true
    end
    nstp = stp
    if ifelse(ended, false, true)
        if (stage == 1.0) & (f <= fx) & (f > ftest)
            fm = f - stp * gtest
            fxm = fx - stx * gtest
            fym = fy - sty * gtest
            gm = g - gtest
            gxm = gx - gtest
            gym = gy - gtest
            st = first_dcstep(stx, fxm, gxm, sty, fym, gym, stp, fm, gm, brackt, stmin, stmax)
            stx = st[1]
            fxm = st[2]
            gxm = st[3]
            sty = st[4]
            fym = st[5]
            gym = st[6]
            nstp = st[7]
            brackt = st[8]
            fx = fxm + stx * gtest
            fy = fym + sty * gtest
            gx = gxm + gtest
            gy = gym + gtest
        else
            st = first_dcstep(stx, fx, gx, sty, fy, gy, stp, f, g, brackt, stmin, stmax)
            stx = st[1]
            fx = st[2]
            gx = st[3]
            sty = st[4]
            fy = st[5]
            gy = st[6]
            nstp = st[7]
            brackt = st[8]
        end
        if brackt
            if abs(sty - stx) >= 0.66 * width1
                nstp = stx + 0.5 * (sty - stx)
            end
            width1 = width
            width = abs(sty - stx)
        end
        if brackt
            stmin = min(stx, sty)
            stmax = max(stx, sty)
        else
            stmin = nstp + 1.1 * (nstp - stx)
            stmax = nstp + 4.0 * (nstp - stx)
        end
        nstp = max(nstp, stpmin)
        nstp = min(nstp, stpmax)
        if (brackt & ((nstp <= stmin) | (nstp >= stmax))) | (brackt & (stmax - stmin <= xtol * stmax))
            nstp = stx
        end
    end
    out = copy(s)
    out[21] = brackt ? 1.0 : 0.0
    out[22] = stage
    out[25] = gx
    out[26] = gy
    out[28] = fx
    out[29] = fy
    out[30] = stx
    out[31] = sty
    out[32] = stmin
    out[33] = stmax
    out[34] = width
    out[35] = width1
    (ended, nstp, out)
end

# The largest |g_i| (projgr without bounds); NaN if an entry is NaN.
@traceable function first_projgr(g)
    out = 0.0
    bad = false
    for i in 1:length(g)
        bad = bad | isnan(g[i])
        out = max(out, abs(g[i]))
    end
    bad ? first_nan() : out
end

@traceable first_nan() = NaN

# A lane's start at x0 with the model's log density lp0 and gradient glp0 there (iterate 0, recorded): `maxiter` is
# minimize's maxiter (the lane's max_steps). Returns the lane's numbers and vectors as `first_lbfgs_advance` takes them.
@traceable function first_lbfgs_start(x0, lp0, glp0, maxiter)
    d = length(x0)
    m = 10
    ls = zeros(48)
    fin = isfinite(lp0)
    for i in 1:d
        fin = fin & isfinite(glp0[i])
    end
    g = zeros(d)
    f = 1e30
    if fin
        f = -lp0
        for i in 1:d
            g[i] = -glp0[i]
        end
    end
    sbgnrm = first_projgr(g)
    ls[1] = sbgnrm <= 1e-5 ? 3.0 : 0.0
    ls[2] = sbgnrm <= 1e-5 ? 0.0 : -1.0
    ls[3] = f
    ls[11] = 1.0
    ls[17] = 1.0
    ls[18] = sbgnrm
    ls[20] = maxiter
    ls[36] = 1.0
    ls[38] = -1.0
    ls[40] = lp0
    ls[41] = fin ? 1.0 : 0.0
    ls[45] = 1.0
    ls[46] = lp0
    ls[48] = 1.0
    (ls, copy(x0), g, copy(x0), copy(g), zeros(d), copy(x0), zeros(m, d), zeros(m, d), zeros(m), copy(glp0))
end

# The two-loop recursion: z = x - H g for the compact L-BFGS matrix of the `col` pairs from `head` and theta.
@traceable function first_lbfgs_point(x, g, WS, WY, SY, col, head, theta)
    d = length(x)
    m = size(WS, 1)
    q = copy(g)
    al = zeros(m)
    for jj in 1:col
        j = head + col - jj
        if j >= m
            j = j - m
        end
        sq = 0.0
        for i in 1:d
            sq = sq + WS[j+1, i] * q[i]
        end
        a = sq / SY[j+1]
        al[j+1] = a
        for i in 1:d
            q[i] = q[i] - a * WY[j+1, i]
        end
    end
    r = zeros(d)
    for i in 1:d
        r[i] = q[i] / theta
    end
    for jj in 1:col
        j = head + jj - 1
        if j >= m
            j = j - m
        end
        yr = 0.0
        for i in 1:d
            yr = yr + WY[j+1, i] * r[i]
        end
        b = yr / SY[j+1]
        for i in 1:d
            r[i] = r[i] + WS[j+1, i] * (al[j+1] - b)
        end
    end
    z = zeros(d)
    for i in 1:d
        z[i] = x[i] + (-r[i])
    end
    z
end

# One move of a lane: the evaluation `lp_e`, `glp_e` of the trial point it awaited taken in (mode 1), or the tests and
# the memory update after an iterate (mode 2), then on until the lane needs its next evaluation (mode 1: the point is
# x), reaches an iterate (mode 2; ls[48] = 1) or ends (mode 3). A lane in mode 0 goes straight to its next direction.
@traceable function first_lbfgs_advance(ls_in, x_in, g_in, t_in, r_in, dv_in, z_in, WS_in, WY_in, SY_in, glp_in, lp_e, glp_e)
    d = length(x_in)
    m = size(WS_in, 1)
    ls = copy(ls_in)
    x = copy(x_in)
    g = copy(g_in)
    t = copy(t_in)
    r = copy(r_in)
    dv = copy(dv_in)
    z = copy(z_in)
    WS = copy(WS_in)
    WY = copy(WY_in)
    SY = copy(SY_in)
    glp = copy(glp_in)
    mode = ls[1]
    ls[48] = 0.0
    # -------- the evaluation of the trial point (with the stand-in where it is not finite)
    if mode == 1.0
        ls[36] = ls[36] + 1.0
        fin = isfinite(lp_e)
        for i in 1:d
            fin = fin & isfinite(glp_e[i])
            glp[i] = glp_e[i]
        end
        ls[46] = lp_e
        ls[47] = fin ? 0.0 : 1.0
        if fin
            ls[3] = -lp_e
            for i in 1:d
                g[i] = -glp_e[i]
            end
        else
            ls[37] = ls[37] + 1.0
            ls[38] = ls[45]
            fr = 1e30
            ok = false
            delta = zeros(d)
            if ls[41] > 0.5
                slope = 0.0
                dd = 0.0
                for i in 1:d
                    delta[i] = x[i] - t[i]
                    slope = slope + (-r[i]) * delta[i]
                    dd = dd + delta[i] * delta[i]
                end
                slope = abs(slope)
                if slope == 0.0
                    slope = 1.0
                end
                fr = -ls[40] + (0.5 * 4.0 - 1.0) * slope
                coef = (4.0 - 1.0) * slope / dd
                ok = isfinite(fr)
                for i in 1:d
                    delta[i] = coef * delta[i]
                    ok = ok & isfinite(delta[i])
                end
            end
            if ok
                ls[3] = fr
                for i in 1:d
                    g[i] = delta[i]
                end
            else
                ls[3] = 1e30
                for i in 1:d
                    g[i] = 0.0
                end
            end
        end
        # lnsrlb after an evaluation
        gd = 0.0
        for i in 1:d
            gd = gd + g[i] * dv[i]
        end
        ls[9] = gd
        srch = first_dcsrch(ls[3], gd, ls[5], ls[8], ls)
        ls = srch[3]
        ls[5] = srch[2]
        if srch[1]
            # NEW_X: an iterate; the driver counts it and stops at maxiter
            ls[14] = ls[14] + 1.0
            ls[18] = first_projgr(g)
            ls[19] = ls[19] + 1.0
            ls[45] = ls[45] + 1.0
            ls[40] = lp_e
            ls[41] = fin ? 1.0 : 0.0
            if ifelse(fin, false, true)
                ls[39] = ls[39] + 1.0
            end
            ls[48] = 1.0
            mode = 2.0
            if ls[19] >= ls[20]
                ls[2] = 1.0
                mode = 3.0
            end
        else
            ls[15] = ls[15] + 1.0
            ls[17] = ls[17] + 1.0
            ls[16] = ls[15] - 1.0
            if ls[16] >= 20.0
                # the line search failed: back to its iterate; L-BFGS-B ends there without pairs, else forgets them
                for i in 1:d
                    x[i] = t[i]
                    g[i] = r[i]
                end
                ls[3] = ls[4]
                if ls[12] == 0.0
                    ls[2] = 2.0
                    ls[14] = ls[14] + 1.0
                    mode = 3.0
                else
                    ls[17] = ls[17] - 1.0
                    ls[12] = 0.0
                    ls[13] = 0.0
                    ls[11] = 1.0
                    ls[43] = 0.0
                    mode = 0.0
                end
            else
                for i in 1:d
                    x[i] = ls[5] == 1.0 ? z[i] : ls[5] * dv[i] + t[i]
                end
            end
        end
    elseif mode == 2.0
        # -------- after an iterate: convergence, then the pair of the step that led there
        fold = ls[4]
        f = ls[3]
        ddum = max(max(abs(fold), abs(f)), 1.0)
        tol = (2.2204460492503131e-09 / 2.220446049250313e-16) * 2.220446049250313e-16
        if ls[18] <= 1e-5
            ls[2] = 0.0
            mode = 3.0
        elseif (fold - f) <= tol * ddum
            ls[2] = 0.0
            mode = 3.0
        else
            rr = 0.0
            for i in 1:d
                r[i] = g[i] - r[i]
                rr = rr + r[i] * r[i]
            end
            nr = sqrt(rr)
            rr = nr * nr
            stp = ls[5]
            dr = 0.0
            ddum = 0.0
            if stp == 1.0
                dr = ls[9] - ls[10]
                ddum = -ls[10]
            else
                dr = (ls[9] - ls[10]) * stp
                for i in 1:d
                    dv[i] = stp * dv[i]
                end
                ddum = -ls[10] * stp
            end
            if dr <= 2.220446049250313e-16 * ddum
                ls[44] = ls[44] + 1.0
            else
                # matupd
                ls[43] = ls[43] + 1.0
                iupdat = ls[43]
                head = ls[13]
                itail = ls[42]
                if iupdat <= m
                    ls[12] = iupdat
                    itail = head + iupdat - 1.0
                    if itail >= m
                        itail = itail - m
                    end
                else
                    itail = itail + 1.0
                    if itail >= m
                        itail = itail - m
                    end
                    head = head + 1.0
                    if head >= m
                        head = head - m
                    end
                end
                ls[13] = head
                ls[42] = itail
                for jj in 1:m
                    if jj - 1.0 == itail
                        for i in 1:d
                            WS[jj, i] = dv[i]
                            WY[jj, i] = r[i]
                        end
                        SY[jj] = dr
                    end
                end
                ls[11] = rr / dr
            end
            mode = 0.0
        end
    end
    # -------- the next direction and the line search's first trial point
    while mode == 0.0
        col = ls[12]
        if col == 0.0
            if ls[18] <= 0.0
                for i in 1:d
                    z[i] = x[i]
                end
            else
                f1 = 0.0
                for i in 1:d
                    f1 = f1 - g[i] * g[i]
                end
                f2 = -ls[11] * f1
                dtm = -f1 / f2
                if dtm <= 0.0
                    dtm = 0.0
                end
                for i in 1:d
                    z[i] = x[i] + dtm * (-g[i])
                end
            end
        else
            zz = first_lbfgs_point(x, g, WS, WY, SY, Int(col), Int(ls[13]), ls[11])
            for i in 1:d
                z[i] = zz[i]
            end
        end
        dd = 0.0
        for i in 1:d
            dv[i] = z[i] - x[i]
            dd = dd + dv[i] * dv[i]
        end
        dnorm = sqrt(dd)
        ls[6] = dnorm
        ls[7] = dnorm * dnorm
        ls[8] = 1e10
        ls[5] = ls[14] == 0.0 ? min(1.0 / dnorm, 1e10) : 1.0
        for i in 1:d
            t[i] = x[i]
            r[i] = g[i]
        end
        ls[4] = ls[3]
        ls[15] = 0.0
        ls[16] = 0.0
        gd = 0.0
        for i in 1:d
            gd = gd + g[i] * dv[i]
        end
        ls[9] = gd
        ls[10] = gd
        if gd >= 0.0
            # no descent: L-BFGS-B ends there without pairs, else forgets them and starts again
            if col == 0.0
                ls[2] = 2.0
                ls[14] = ls[14] + 1.0
                mode = 3.0
            else
                ls[12] = 0.0
                ls[13] = 0.0
                ls[11] = 1.0
                ls[43] = 0.0
            end
        else
            # dcsrch's start
            stp = ls[5]
            ls[21] = 0.0
            ls[22] = 1.0
            ls[23] = gd
            ls[24] = 1e-3 * gd
            ls[34] = 1e10 - 0.0
            ls[35] = ls[34] / 0.5
            ls[30] = 0.0
            ls[28] = ls[3]
            ls[25] = gd
            ls[31] = 0.0
            ls[29] = ls[3]
            ls[26] = gd
            ls[27] = ls[3]
            ls[32] = 0.0
            ls[33] = stp + 4.0 * stp
            ls[15] = 1.0
            ls[17] = ls[17] + 1.0
            ls[16] = 0.0
            for i in 1:d
                x[i] = stp == 1.0 ? z[i] : stp * dv[i] + t[i]
            end
            mode = 1.0
        end
    end
    ls[1] = mode
    if (mode == 3.0) & (ls[2] < 0.0)
        ls[2] = 2.0
    end
    (ls, x, g, t, r, dv, z, WS, WY, SY, glp)
end

# ---------------------------------------------------------------- the stage's resumable entries

include("first_stage_entries.jl")
