# The first stage's resumable entries (optimizer lanes then draws lanes, in lockstep, low lanes judged and started
# again from fresh points) as two ReactiveKernelMethods methods with the model bound as
# `density(x, data) -> (log density, gradient)`, where `data` is the entries' input of that name: the model's runtime
# data (`NamedTuple()` for a data-free target), as the online entries take it, so that one compiled module serves
# several datasets. For a `Target` the binding is online_methods.jl's `online_bindings(t).density`:
#
#   first_start   every lane's log density and gradient at its starting point, and an L-BFGS lane there;
#   first_step    one state of the lanes in lockstep, from the state the last call returned. Called until `finished`.
#
# The random numbers are drawn inside, counter-based as the online entries draw theirs (`PreWarmupHMC.OnlineSeeds`):
# lane c's k-th number is number k of `seeds[c]` (k = 0, 1, ...; `next_t` holds each lane's next), read through the
# bound `variates(seed, number, count, dim, depth)`, of which a proposal or a draw uses the `dim` normals. Bound to
# ReactiveKernelMethods' `nuts_variates` (natively, or `nuts_variates_kernel()` when emitted), a host passes the
# seeds only, and a run is the same however it is cut into calls (`rounds` states a call). A caller may bind other
# normals instead, in the order each lane reads them: the same code, another binding.
#
# New starting points are the host's: the columns of `pool` (dim x size), taken in order as lanes start again
# (`taken`). A judged lane that would start again when the pool is used up is ended where it is instead. A browser
# host fills the pool from the model's prior: the model's emitted JAX or C++ draws its parameters from their priors,
# maps them to the unconstrained coordinates the
# density takes, and keeps the draws whose log density and gradient are finite; not the (-2, 2) box.
#
# The phases (`phase`):
#   0  the optimizer lanes: every lane whose optimizer runs goes on to its next iterate and makes its MALA proposal
#      there; the pooled level stops lanes, and a stopped lane's optimizer is halted. When no
#      optimizer runs, the level is fitted a last time if it has proposals it has not seen, and every lane goes on as a
#      draws lane from its last iterate, with that iterate's log density, gradient and curvature memory.
#   1  every step a draw: every running lane makes its MALA proposal, the two-sided stop stops
#      lanes, a lane that has stopped rising below the level is judged and the others step on.
#      A judged lane starts again (its first new start always; a later one while a lane that has not started again
#      is still running), or is ended where it is (`left`).
#   2  lanes start again: each takes its column of `pool` (`pool_at`), evaluates it and becomes an optimizer lane
#      that stops at the level the first lanes fitted, at its first iterate.
#   3  those optimizer lanes go on, one iterate a call. When none runs, they go on as draws lanes from their last
#      iterates and the other lanes take the step of the state at which they were judged; then phase 1.
#   4  finished (`status` 1: the states or the pool outgrew the capacity given).
#
# Counted gradients (`computed`): an optimizer lane's evaluations, its unasked evaluations and one per proposal; a
# draws lane's proposals and steps. SciPy's minimize evaluates the starting point a second time; that evaluation is
# not made here, so SciPy's count is one more for every optimizer lane that went past its first iterate.

# ---------------------------------------------------------------- a lane as a column

# A lane's optimizer (first_lbfgs_start, first_lbfgs_advance) as one column: ls (48), x, g, t, r, dv, z (d each), WS
# and WY by rows (10 x d each), SY (10) and glp (d).
first_opt_rows(d) = FIRST_LANE_SCALARS + 7d + 2 * FIRST_MEMORY * d + FIRST_MEMORY

@traceable function first_opt_get(O, i, d)
    m = 10
    ls = zeros(48)
    for r in 1:48
        ls[r] = O[r, i]
    end
    x = zeros(d)
    g = zeros(d)
    t = zeros(d)
    rv = zeros(d)
    dv = zeros(d)
    z = zeros(d)
    glp = zeros(d)
    for r in 1:d
        x[r] = O[48+r, i]
        g[r] = O[48+d+r, i]
        t[r] = O[48+2*d+r, i]
        rv[r] = O[48+3*d+r, i]
        dv[r] = O[48+4*d+r, i]
        z[r] = O[48+5*d+r, i]
        glp[r] = O[58+26*d+r, i]
    end
    WS = zeros(m, d)
    WY = zeros(m, d)
    SY = zeros(m)
    for a in 1:m
        for b in 1:d
            WS[a, b] = O[48+6*d+(a-1)*d+b, i]
            WY[a, b] = O[48+16*d+(a-1)*d+b, i]
        end
        SY[a] = O[48+26*d+a, i]
    end
    (ls, x, g, t, rv, dv, z, WS, WY, SY, glp)
end

@traceable function first_opt_put(O, i, ls, x, g, t, rv, dv, z, WS, WY, SY, glp)
    B = copy(O)
    m = size(WS, 1)
    d = length(x)
    for r in 1:48
        B[r, i] = ls[r]
    end
    for r in 1:d
        B[48+r, i] = x[r]
        B[48+d+r, i] = g[r]
        B[48+2*d+r, i] = t[r]
        B[48+3*d+r, i] = rv[r]
        B[48+4*d+r, i] = dv[r]
        B[48+5*d+r, i] = z[r]
        B[58+26*d+r, i] = glp[r]
    end
    for a in 1:m
        for b in 1:d
            B[48+6*d+(a-1)*d+b, i] = WS[a, b]
            B[48+16*d+(a-1)*d+b, i] = WY[a, b]
        end
        B[48+26*d+a, i] = SY[a]
    end
    B
end

# The lane's optimizer halted by its caller: ended, status 3.
@traceable function first_opt_halt(O, i)
    B = copy(O)
    B[1, i] = 3.0
    B[2, i] = 3.0
    B
end

# The gradients the lane's optimizer computed: its evaluations, those it did not ask for, and one proposal per iterate.
@traceable first_opt_cost(O, i) = O[36, i] + O[39, i] + O[45, i]

# A lane's walker as one column: x (d), its log density, its gradient (d), the curvature memory alpha (d), S and Z
# (PAIRS x d each, by rows), the draws' step factor t and the iterates its optimizer has probed. An optimizer lane's
# walker is its last iterate with the memory of its proposals: what the lane goes on from as a draws lane.
first_walker_rows(d, J) = 3d + 2J * d + 3

@traceable function first_walker_get(W, i, d, J)
    x = zeros(d)
    g = zeros(d)
    alpha = zeros(d)
    for r in 1:d
        x[r] = W[r, i]
        g[r] = W[d+1+r, i]
        alpha[r] = W[2*d+1+r, i]
    end
    S = zeros(J, d)
    Z = zeros(J, d)
    for a in 1:J
        for b in 1:d
            S[a, b] = W[3*d+1+(a-1)*d+b, i]
            Z[a, b] = W[3*d+1+J*d+(a-1)*d+b, i]
        end
    end
    (x, W[d+1, i], g, alpha, S, Z, W[3*d+2*J*d+2, i], W[3*d+2*J*d+3, i])
end

@traceable function first_walker_put(W, i, x, lp, g, alpha, S, Z, t, its)
    B = copy(W)
    d = length(x)
    J = size(S, 1)
    for r in 1:d
        B[r, i] = x[r]
        B[d+1+r, i] = g[r]
        B[2*d+1+r, i] = alpha[r]
    end
    B[d+1, i] = lp
    for a in 1:J
        for b in 1:d
            B[3*d+1+(a-1)*d+b, i] = S[a, b]
            B[3*d+1+J*d+(a-1)*d+b, i] = Z[a, b]
        end
    end
    B[3*d+2*J*d+2, i] = t
    B[3*d+2*J*d+3, i] = its
    B
end

# Every lane's log density (the walkers'), and every lane's point (d x lanes).
@traceable function first_walker_lps(W, d)
    n = size(W, 2)
    v = zeros(n)
    for i in 1:n
        v[i] = W[d+1, i]
    end
    v
end
@traceable function first_walker_points(W, d)
    n = size(W, 2)
    X = zeros(d, n)
    for i in 1:n
        for r in 1:d
            X[r, i] = W[r, i]
        end
    end
    X
end

# ---------------------------------------------------------------- small pieces of the judge

@traceable first_inf() = Inf
@traceable first_inf_fill(n) = fill(Inf, n)
@traceable first_fixed_level(level) = isnan(level) ? Inf : level

# Whether any entry of the mask is set.
@traceable function first_any(mask)
    out = false
    for i in 1:length(mask)
        out = out | (mask[i] > 0.5)
    end
    out
end

# The running lanes that have not been at or above the level `cur` since they began and lie more
# than `width` below it.
@traceable function first_low(running, hi, lp, cur, width)
    n = length(lp)
    low = zeros(n)
    for i in 1:n
        if (running[i] > 0.5) & ifelse(hi[i] >= cur, false, true) & (lp[i] < cur - width)
            low[i] = 1.0
        end
    end
    low
end

# Whether every running lane is low and no other lane is (`low == running`).
@traceable function first_alone(low, running)
    out = true
    for i in 1:length(low)
        out = out & ((low[i] > 0.5) == (running[i] > 0.5))
    end
    out
end

# The most states a stopped lane needed to stop at the level since it began.
@traceable function first_needed(stop, begun)
    out = -1.0
    for i in 1:length(stop)
        if stop[i] >= 0.0
            out = max(out, stop[i] - begun[i] + 1.0)
        end
    end
    out
end

# Whether a running lane other than `i` has not started again.
@traceable function first_others(running, attempts, i)
    out = false
    for c in 1:length(running)
        if c != i
            out = out | ((running[c] > 0.5) & (attempts[c] == 0))
        end
    end
    out
end

# Each lane in `live`'s log density at state k, as the entry `k - begun + 1` of its column of H (its log densities
# since it began).
@traceable function first_history_push(H, k, begun, lps, live)
    B = copy(H)
    for i in 1:length(lps)
        if live[i] > 0.5
            B[k-begun[i]+1, i] = lps[i]
        end
    end
    B
end

# ---------------------------------------------------------------- the entries

@kernel first_start_phase(X0) = begin
    lanes = size(X0, 2)
end

# The sizes come from the inputs' shapes (so that JAX knows them when it traces): the dimension and the lanes from
# X0's, the states the history keeps from H's rows and the level pool's capacity from pool_x's length (their values
# are not read: the host gives the buffers, the start clears them).
@kernel first_start!(s, H0, pool_x0, max_steps, data) = begin
    starts = s.X0
    dim = size(starts, 1)
    n = size(starts, 2)
    pairs = first_pair_count()
    states = size(H0, 1)
    capacity = length(pool_x0)
    O = online_zeros_matrix(58 + 27 * dim, n)
    W = online_zeros_matrix(3 * dim + 2 * pairs * dim + 3, n)
    ones_d = online_fill(dim, 1.0)
    no_pairs = online_zeros_matrix(pairs, dim)
    for i in 1:n
        x0c = online_column(starts, i)
        at = density(x0c, data)
        lp0 = at[1] + 0.0
        g0 = online_copy(at[2])
        ost = first_lbfgs_start(x0c, lp0, g0, max_steps * 1.0)
        O = first_opt_put(O, i, ost[1], ost[2], ost[3], ost[4], ost[5], ost[6], ost[7], ost[8], ost[9], ost[10], ost[11])
        W = first_walker_put(W, i, x0c, lp0, g0, ones_d, no_pairs, no_pairs, 1.0, 0.0)
    end
    phase = 0
    k = 0
    j = 0
    status = 0
    live = online_fill(n, 1.0)
    rlive = online_zeros(n)
    shift = online_zeros(n)
    running = online_fill(n, 1.0)
    stop = online_fill(n, -1.0)
    lo = first_inf_fill(n)
    hi = online_lowest_fill(n)
    pool_x = online_zeros(capacity)
    pool_y = online_zeros(capacity)
    pool_n = 0
    level = first_nan()
    added = false
    opt_level = first_nan()
    opt_stop = online_fill(n, -1.0)
    opt_computed = online_zeros(n)
    computed = online_zeros(n)
    begun = online_int_zeros(n)
    attempts = online_int_zeros(n)
    wants = online_zeros(n)
    renewed = online_zeros(n)
    left = online_zeros(n)
    cost = online_zeros(n)
    H = online_zeros_matrix(states, n)
    next_t = online_int_zeros(n)
    taken = 0
    pool_at = online_int_zeros(n)
    ruled = false
    round_level = first_nan()
    round_has = online_zeros(n)
    round_lp = online_zeros(n)
    refit_last = false
    finished = false
    return phase, k, j, status, O, W, live, rlive, shift, running, stop, lo, hi, pool_x, pool_y, pool_n, level, added,
           opt_level, opt_stop, opt_computed, computed, begun, attempts, wants, renewed, left, cost, H, next_t,
           taken, pool_at, ruled, round_level, round_has, round_lp, refit_last, finished
end

@kernel first_step_point(
        # the same on every call
        pop, h, loss, width, judge, again, min_points, min_above, max_steps,
        # each lane's seed, the host's new starting points (the first `pool_size` columns of `pool`), how many
        # states the call makes at most, and the model's runtime data
        seeds, pool, pool_size, rounds, data,
        # the state
        phase, k, j, status, O, W, live, rlive, shift, running, stop, lo, hi, pool_x, pool_y, pool_n, level, added,
        opt_level, opt_stop, opt_computed, computed, begun, attempts, wants, renewed, left, cost, H, next_t, taken,
        pool_at,
        # what a call reports
        ruled, round_level, round_has, round_lp, refit_last, finished,
        # the model, and the counter-based random numbers
        density, variates) = begin

    # The sizes, from the inputs' shapes (sizes JAX knows when it traces), each written once: the dimension, the
    # lanes and the curvature pairs a walker keeps.
    dim = size(pool, 1)
    n = size(O, 2)
    J = div(size(W, 1) - 3 * dim - 3, 2 * dim)
    # Element writes take a named value; a lane reads one number at a time, of which it uses the normals.
    one_v = 1.0
    zero_v = 0.0
    one_count = 1
    no_depth = 0

    # The optimizer lanes in `mask` go on to their next iterate (as many evaluations as their line searches ask
    # for), and each that reaches one makes its MALA proposal there with its next number (the probe:
    # the pair of the step that led there, the diagonal, the proposal). `round_has` names those lanes.
    climb!(mask) = begin
        for i in 1:n
            hit_it = false
            if mask[i] > 0.5
                ost_now = first_opt_get(O, i, dim)
                ols = online_copy(ost_now[1])
                ox = online_copy(ost_now[2])
                og = online_copy(ost_now[3])
                ot = online_copy(ost_now[4])
                orv = online_copy(ost_now[5])
                odv = online_copy(ost_now[6])
                oz = online_copy(ost_now[7])
                ows = online_copy(ost_now[8])
                owy = online_copy(ost_now[9])
                osy = online_copy(ost_now[10])
                oglp = online_copy(ost_now[11])
                while (ols[1] != 3.0) & (ols[48] != 1.0)
                    if ols[1] == 1.0
                        ev = density(ox, data)
                        lp_e = ev[1] + 0.0
                        glp_e = online_copy(ev[2])
                    else
                        lp_e = first_nan()
                        glp_e = online_nan_fill(dim)
                    end
                    adv = first_lbfgs_advance(ols, ox, og, ot, orv, odv, oz, ows, owy, osy, oglp, lp_e, glp_e)
                    ols = online_copy(adv[1])
                    ox = online_copy(adv[2])
                    og = online_copy(adv[3])
                    ot = online_copy(adv[4])
                    orv = online_copy(adv[5])
                    odv = online_copy(adv[6])
                    oz = online_copy(adv[7])
                    ows = online_copy(adv[8])
                    owy = online_copy(adv[9])
                    osy = online_copy(adv[10])
                    oglp = online_copy(adv[11])
                end
                if ols[48] == 1.0
                    wc = first_walker_get(W, i, dim, J)
                    lpk = ols[40] + 0.0
                    take_pair = wc[8] > 0.5
                    memory = first_with_pair(wc[4], wc[5], wc[6], wc[1], wc[3], ox, oglp, take_pair)
                    a = first_diagonal(memory[1], memory[2], memory[3])
                    seed_i = seeds[i]
                    first_i = next_t[i]
                    tape = variates(seed_i, first_i, one_count, dim, no_depth)
                    xi_i = online_column(tape[1], 1)
                    next_i = first_i + 1
                    next_t[i] = next_i
                    xq = first_mala_point(ox, oglp, a, h, xi_i)
                    probed = density(xq, data)
                    weighed = first_mala_weigh(ox, lpk, oglp, a, h, xq, probed[1], probed[2], pop)
                    its_now = wc[8] + 1.0
                    W = first_walker_put(W, i, ox, lpk, oglp, memory[1], memory[2], memory[3], 1.0, its_now)
                    new_shift = weighed[1] + 0.0
                    shift[i] = new_shift
                    hit_it = true
                    ols = online_with_entry(ols, 48, 0.0)
                end
                O = first_opt_put(O, i, ols, ox, og, ot, orv, odv, oz, ows, owy, osy, oglp)
            end
            has_now = ifelse(hit_it, 1.0, 0.0)
            round_has[i] = has_now
        end
    end

    # The level fitted a last time if it has proposals it has not seen, and every lane on as a draws lane from its
    # last iterate under the two-sided stop.
    optimizer_end!() = begin
        if added
            lps_end = first_walker_lps(W, dim)
            none = online_zeros(n)
            up_end = first_level_update(k * 1.0, lps_end, shift, none, true, false, false, running, stop, lo, hi,
                                        pool_x, pool_y, pool_n, level, added, min_points, min_above)
            pool_x = online_copy(up_end[1])
            pool_y = online_copy(up_end[2])
            pool_n = up_end[3] + 0
            level = up_end[4] + 0.0
            added = up_end[5]
            lo = online_copy(up_end[6])
            hi = online_copy(up_end[7])
            stop = online_copy(up_end[8])
            running = online_copy(up_end[9])
            refit_last = true
        end
        opt_level = level + 0.0
        opt_stop = online_copy(stop)
        for i in 1:n
            c_i = first_opt_cost(O, i)
            computed[i] = c_i
        end
        opt_computed = online_copy(computed)
        running = online_fill(n, 1.0)
        stop = online_fill(n, -1.0)
        lo = first_inf_fill(n)
        hi = online_lowest_fill(n)
        pool_n = 0
        level = first_nan()
        added = false
        begun = online_int_zeros(n)
        attempts = online_int_zeros(n)
        k = 0
        phase = 1
    end

    # One iterate of the optimizer lanes, and the pooled level at it.
    optimizer_round!() = begin
        climb!(live)
        any_has = first_any(round_has)
        if any_has & (pool_n + n > length(pool_x))
            status = 1
            phase = 4
        else
            if any_has
                lps = first_walker_lps(W, dim)
                round_lp = online_copy(lps)
                up = first_level_update(k * 1.0, lps, shift, round_has, false, false, false, running, stop, lo, hi,
                                        pool_x, pool_y, pool_n, level, added, min_points, min_above)
                pool_x = online_copy(up[1])
                pool_y = online_copy(up[2])
                pool_n = up[3] + 0
                level = up[4] + 0.0
                added = up[5]
                lo = online_copy(up[6])
                hi = online_copy(up[7])
                stop = online_copy(up[8])
                running = online_copy(up[9])
                ruled = true
                round_level = level + 0.0
                for i in 1:n
                    if live[i] > 0.5
                        if round_has[i] > 0.5
                            if stop[i] == k * 1.0
                                O = first_opt_halt(O, i)
                                live[i] = zero_v
                            end
                        else
                            live[i] = zero_v
                        end
                    end
                end
                k = k + 1
            else
                live = online_zeros(n)
            end
            if first_any(live)
                phase = 0
            else
                optimizer_end!()
            end
        end
    end

    # The steps of state k: every running lane that did not start again at it takes its draw with its next number.
    move_on!() = begin
        for i in 1:n
            if (running[i] > 0.5) & (renewed[i] < 0.5)
                wm = first_walker_get(W, i, dim, J)
                mmetric = first_draw_metric(wm[4], wm[5], wm[6])
                seed_i = seeds[i]
                first_i = next_t[i]
                tape = variates(seed_i, first_i, one_count, dim, no_depth)
                xiz_i = online_column(tape[1], 1)
                next_i = first_i + 1
                next_t[i] = next_i
                mxp = first_draw_proposal(wm[1], wm[3], wm[4], mmetric[1], mmetric[2], mmetric[3], mmetric[4],
                                          mmetric[5], mmetric[6], wm[7], xiz_i)
                drawn = density(mxp, data)
                after = first_draw_after(wm[1], wm[2], wm[3], wm[4], wm[5], wm[6], wm[7], mxp, drawn[1], drawn[2], loss)
                W = first_walker_put(W, i, after[1], after[2], after[3], after[4], after[5], after[6], after[7], wm[8])
                moved = computed[i] + 1.0
                computed[i] = moved
            end
        end
        renewed = online_zeros(n)
        k = k + 1
        if first_any(running)
            phase = 1
        else
            phase = 4
        end
    end

    # The judge of the lanes that lie low, at state k with the lanes' log densities `lps`.
    judge!(lps) = begin
        cur = level + 0.0
        any_stopped = false
        for i in 1:n
            any_stopped = any_stopped | (stop[i] >= 0.0)
        end
        if judge & isfinite(cur) & any_stopped
            low = first_low(running, hi, lps, cur, width)
            alone = first_alone(low, running)
            needed = first_needed(stop, begun)
            for i in 1:n
                since = k - begun[i] + 1
                if (low[i] > 0.5) & (since > needed)
                    own = online_column(H, i)
                    sr = first_stopped_rising(own, since, width)
                    # A lane whose log density is not finite cannot move, and its own history reads as neither flat
                    # nor risen (-Inf minus -Inf is NaN): it starts again too (else lanes at -Inf
                    # would go on to the warm-up with the pool's spare starts unused).
                    lp_i = lps[i] + 0.0
                    if (sr[1] & (sr[2] | alone)) | !isfinite(lp_i)
                        others = first_others(running, attempts, i)
                        if again & ((attempts[i] == 0) | others) & (taken < pool_size)
                            new_attempts = attempts[i] + 1
                            attempts[i] = new_attempts
                            wants[i] = one_v
                            taken = taken + 1
                            pool_at[i] = taken
                        else
                            running[i] = zero_v
                            left[i] = one_v
                        end
                    end
                end
            end
        end
    end

    # One state of every step a draw: the proposals (each lane's next number), the two-sided stop, the judge, the steps.
    draws_round!() = begin
        if (k + 1 > size(H, 1)) | (pool_n + n > length(pool_x))
            status = 1
            phase = 4
        else
            live_now = online_copy(running)
            for i in 1:n
                has_i = 0.0
                if live_now[i] > 0.5
                    wd = first_walker_get(W, i, dim, J)
                    dmetric = first_draw_metric(wd[4], wd[5], wd[6])
                    da = first_draw_diagonal(wd[4], dmetric[1], dmetric[2], dmetric[6])
                    seed_i = seeds[i]
                    first_i = next_t[i]
                    tape = variates(seed_i, first_i, one_count, dim, no_depth)
                    xiq_i = online_column(tape[1], 1)
                    next_i = first_i + 1
                    next_t[i] = next_i
                    dxq = first_mala_point(wd[1], wd[3], da, h, xiq_i)
                    dprobed = density(dxq, data)
                    dweighed = first_mala_weigh(wd[1], wd[2], wd[3], da, h, dxq, dprobed[1], dprobed[2], pop)
                    new_shift = dweighed[1] + 0.0
                    shift[i] = new_shift
                    probed_count = computed[i] + 1.0
                    computed[i] = probed_count
                    has_i = 1.0
                end
                round_has[i] = has_i
            end
            lps = first_walker_lps(W, dim)
            round_lp = online_copy(lps)
            H = first_history_push(H, k, begun, lps, live_now)
            up = first_level_update(k * 1.0, lps, shift, live_now, false, true, false, running, stop, lo, hi, pool_x,
                                    pool_y, pool_n, level, added, min_points, min_above)
            pool_x = online_copy(up[1])
            pool_y = online_copy(up[2])
            pool_n = up[3] + 0
            level = up[4] + 0.0
            added = up[5]
            lo = online_copy(up[6])
            hi = online_copy(up[7])
            stop = online_copy(up[8])
            running = online_copy(up[9])
            ruled = true
            round_level = level + 0.0
            judge!(lps)
            if first_any(wants)
                phase = 2
                j = 0
            else
                move_on!()
            end
        end
    end

    # The lanes that start again are done: each goes on as a draws lane from its optimizer's last iterate, from the
    # next state on, and the other lanes take the steps of this state.
    restart_end!() = begin
        for i in 1:n
            if wants[i] > 0.5
                c_i = first_opt_cost(O, i)
                cost[i] = c_i
                with_cost = computed[i] + c_i
                computed[i] = with_cost
                next_begun = k + 1
                begun[i] = next_begun
                lo_i = first_inf()
                lo[i] = lo_i
                hi_i = 0.0 - lo_i
                hi[i] = hi_i
                renewed[i] = one_v
                wants[i] = zero_v
            end
        end
        move_on!()
    end

    # One iterate of the optimizer lanes of the lanes that start again, each stopped at the level the first lanes
    # fitted (a fixed level: its first iterate at or above it; none if they fitted none).
    restart_round!() = begin
        climb!(rlive)
        fixed = first_fixed_level(opt_level)
        lps_r = first_walker_lps(W, dim)
        for i in 1:n
            if rlive[i] > 0.5
                if round_has[i] > 0.5
                    if lps_r[i] >= fixed
                        O = first_opt_halt(O, i)
                        rlive[i] = zero_v
                    end
                else
                    rlive[i] = zero_v
                end
            end
        end
        j = j + 1
        if first_any(rlive)
            phase = 3
        else
            restart_end!()
        end
    end

    # The new points of the lanes that start again, each the start of an optimizer lane, and its first iterate.
    restart_start!() = begin
        ones_d = online_fill(dim, 1.0)
        no_pairs = online_zeros_matrix(J, dim)
        for i in 1:n
            if wants[i] > 0.5
                x_new = online_column(pool, pool_at[i])
                at = density(x_new, data)
                lp_new = at[1] + 0.0
                g_new = online_copy(at[2])
                ost = first_lbfgs_start(x_new, lp_new, g_new, max_steps * 1.0)
                O = first_opt_put(O, i, ost[1], ost[2], ost[3], ost[4], ost[5], ost[6], ost[7], ost[8], ost[9], ost[10],
                                  ost[11])
                W = first_walker_put(W, i, x_new, lp_new, g_new, ones_d, no_pairs, no_pairs, 1.0, 0.0)
                rlive[i] = one_v
            end
        end
        restart_round!()
    end

    # Up to `rounds` states (the reports are the last one's; `cost` holds the new starts that ended in the call).
    step!() = begin
        cost = online_zeros(n)
        left_rounds = rounds + 0
        while (left_rounds > 0) & (phase != 4)
            ruled = false
            refit_last = false
            round_level = first_nan()
            round_has = online_zeros(n)
            if phase == 0
                optimizer_round!()
            else
                if phase == 1
                    draws_round!()
                else
                    if phase == 2
                        restart_start!()
                    else
                        if phase == 3
                            restart_round!()
                        end
                    end
                end
            end
            left_rounds = left_rounds - 1
        end
        finished = phase == 4
    end
end

const FIRST_STATE = (:phase, :k, :j, :status, :O, :W, :live, :rlive, :shift, :running, :stop, :lo, :hi, :pool_x,
                     :pool_y, :pool_n, :level, :added, :opt_level, :opt_stop, :opt_computed, :computed, :begun,
                     :attempts, :wants, :renewed, :left, :cost, :H, :next_t, :taken, :pool_at)
const FIRST_REPORTS = (:ruled, :round_level, :round_has, :round_lp, :refit_last, :finished)

# Exemplars of every value a helper or the model computes in the entries, by the name they hold it under.
function first_entry_hints(d, n, J, P, K, npop)
    v, w = zeros(d), zeros(n)
    m = FIRST_MEMORY
    opt = (zeros(FIRST_LANE_SCALARS), v, v, v, v, v, v, zeros(m, d), zeros(m, d), zeros(m), v)
    walker = (v, 0.0, v, v, zeros(J, d), zeros(J, d), 0.0, 0.0)
    kk = min(d, 2J)
    metric = (zeros(d, 2J), zeros(2J, 2J), v, zeros(d, kk), zeros(kk, kk), false)
    up = (zeros(P), zeros(P), 0, 0.0, false, w, w, w, w)
    start = (; starts = zeros(d, n), O = zeros(first_opt_rows(d), n), W = zeros(first_walker_rows(d, J), n),
             ones_d = v, no_pairs = zeros(J, d), x0c = v, at = (0.0, v), lp0 = 0.0, g0 = v, ost = opt, live = w,
             rlive = w, shift = w, running = w, stop = w, lo = w, hi = w, pool_x = zeros(P), pool_y = zeros(P),
             level = 0.0, opt_level = 0.0, opt_stop = w, opt_computed = w, computed = w, begun = zeros(Int, n),
             attempts = zeros(Int, n), wants = w, renewed = w, left = w, cost = w, H = zeros(K, n), round_level = 0.0,
             round_has = w, round_lp = w, next_t = zeros(Int, n), pool_at = zeros(Int, n))
    step = (; hit_it = false, ost_now = opt, ols = zeros(FIRST_LANE_SCALARS), ox = v, og = v, ot = v,
            orv = v, odv = v, oz = v, ows = zeros(m, d), owy = zeros(m, d), osy = zeros(m), oglp = v, ev = (0.0, v),
            lp_e = 0.0, glp_e = v, adv = opt, wc = walker, lpk = 0.0, take_pair = false, memory = (v, zeros(J, d), zeros(J, d)),
            a = v, xi_i = v, xq = v, probed = (0.0, v), weighed = (0.0, zeros(npop)), its_now = 0.0, new_shift = 0.0,
            has_now = 0.0, lps_end = w, none = w, up_end = up, c_i = 0.0, any_has = false, lps = w, up,
            wm = walker, mmetric = metric, xiz_i = v, mxp = v, drawn = (0.0, v),
            after = (v, 0.0, v, v, zeros(J, d), zeros(J, d), 0.0, false), moved = 0.0, cur = 0.0, any_stopped = false,
            low = w, alone = false, needed = 0.0, since = 0, own = zeros(K), sr = (false, false), lp_i = 0.0, others = false,
            new_attempts = 0, live_now = w, has_i = 0.0, wd = walker, dmetric = metric, da = v, xiq_i = v, dxq = v,
            dprobed = (0.0, v), dweighed = (0.0, zeros(npop)), probed_count = 0.0,
            with_cost = 0.0, next_begun = 0, lo_i = 0.0, hi_i = 0.0, fixed = 0.0, lps_r = w, ones_d = v,
            no_pairs = zeros(J, d), x_new = v, at = (0.0, v), lp_new = 0.0, g_new = v, ost = opt, seed_i = Int64(0),
            first_i = 0, tape = (zeros(d, 1), fill(false, 0, 1), zeros(0, 1), zeros(0, 1)), next_i = 0, left_rounds = 0)
    (; start, step)
end

"""
    FirstStage

The first stage's entries compiled for `lanes` lanes of dimension `dim`, a model `density(x, data) -> (lp, gradient)`
and a pool of `pool` new starting points: `first_stage_entries(dim, lanes, pop, density; max_steps, states, pool,
data)`. `first_start(E, X0; data)` gives the state at the starting points (columns of X0), `first_step(E, state;
seeds, pool, rounds, data)` the state after up to `rounds` more states, and `first_stage_run(E, X0; seeds, pool,
data)` runs the stage to its end. `data` is the model's runtime data, an input of both entries (`E.data`, the one
they were made with, unless another is given). They are prepared with it declared the same for every call of a run
(ReactiveKernelMethods 0.1.55), so another dataset's `data` of the same type, also one of other array lengths, runs
without a new preparation. The random numbers are `variates(seed, number, count, dim, depth)`: ReactiveKernelMethods' counter-based
`nuts_variates` unless another is given (a caller's own).
"""
struct FirstStage{S,T,PS,PT,B}
    start::S
    step::T
    start_prepared::PS
    step_prepared::PT
    bindings::B
    settings::NamedTuple
    lanes::Int
    dim::Int
    states::Int
    capacity::Int
    pool::Int
    data::NamedTuple
end

first_counter_variates(seed, first, count, dim, depth) = ReactiveKernelMethods.nuts_variates(seed, first, count, dim, depth)

function first_stage_entries(dim::Integer, lanes::Integer, pop::AbstractVector{<:Integer}, density;
                             variates = first_counter_variates, max_steps::Integer = 1000, states::Integer = 4096,
                             pool::Integer = 2lanes, judge::Bool = true, again::Bool = true,
                             data::NamedTuple = NamedTuple(), bindings = (; density, variates))
    d, n, J, K, M = Int(dim), Int(lanes), FIRST_PAIRS, Int(states), Int(pool)
    P = n * max(Int(max_steps) + 2, K)
    hints = first_entry_hints(d, n, J, P, K, length(pop))
    start_inputs = (; X0 = zeros(d, n), H0 = zeros(K, n), pool_x0 = zeros(P), max_steps = Int(max_steps), data)
    start = compile_state_transition(first_start_phase, first_start!, start_inputs; bindings = (; bindings.density),
                                     hints = hints.start, outputs = (FIRST_STATE..., FIRST_REPORTS...))
    start_prepared = prepare_with_data(start)
    state0 = first_outputs(transition!(start_prepared; X0 = zeros(d, n), data))
    settings = (; pop = collect(Int, pop), h = Float64(d)^(-1.0 / 3.0), loss = 3.0 * d,
                width = first_bulk_width(d), judge, again, min_points = FIRST_MIN_POINTS, min_above = FIRST_MIN_ABOVE,
                max_steps = Int(max_steps))
    calls = (; seeds = collect(Int64, 1:n), pool = zeros(d, M), pool_size = 0, rounds = 1, data)
    step = compile_state_transition(first_step_point, :step!, merge(settings, calls, state0); bindings,
                                    hints = hints.step, outputs = (FIRST_STATE..., FIRST_REPORTS...))
    FirstStage(start, step, start_prepared, prepare_with_data(step), bindings, settings, n, d, K, P, M, data)
end

first_outputs(out) = NamedTuple{(FIRST_STATE..., FIRST_REPORTS...)}(map(k -> (x = getproperty(out, k); x isa AbstractArray ? copy(x) : x),
                                                                        (FIRST_STATE..., FIRST_REPORTS...)))

first_start_inputs(E::FirstStage, X0::AbstractMatrix; data::NamedTuple = E.data) =
    (; X0 = collect(Float64, X0), H0 = zeros(E.states, E.lanes), pool_x0 = zeros(E.capacity), max_steps = E.settings.max_steps,
     data)
first_start(E::FirstStage, X0::AbstractMatrix; data::NamedTuple = E.data) =
    first_outputs(transition!(E.start_prepared; first_start_inputs(E, X0; data)...))

# The inputs of a step call: the settings, each lane's seed, the pool (padded with zeros to the size the entries were
# made for; only the given columns are taken), the number of states, the model's data and the state.
function first_step_inputs(E::FirstStage, state; seeds, pool = zeros(E.dim, 0), rounds::Integer = 1,
                           data::NamedTuple = E.data)
    length(seeds) == E.lanes || throw(ArgumentError("one seed per lane: $(E.lanes)"))
    size(pool, 1) == E.dim && size(pool, 2) <= E.pool || throw(ArgumentError("a pool of at most $(E.pool) points of dimension $(E.dim)"))
    padded = zeros(E.dim, E.pool)
    padded[:, 1:size(pool, 2)] .= pool
    merge(E.settings, (; seeds = collect(Int64, seeds), pool = padded, pool_size = size(pool, 2), rounds = Int(rounds), data),
          NamedTuple{(FIRST_STATE..., FIRST_REPORTS...)}(map(k -> getproperty(state, k), (FIRST_STATE..., FIRST_REPORTS...))))
end

first_step(E::FirstStage, state; seeds, pool = zeros(E.dim, 0), rounds::Integer = 1, data::NamedTuple = E.data) =
    first_outputs(transition!(E.step_prepared; first_step_inputs(E, state; seeds, pool, rounds, data)...))

"""
    first_stage_run(E, X0; seeds = 1:lanes, pool = zeros(dim, 0), rounds = 1, seconds = Inf, data = E.data,
                    each = nothing) -> NamedTuple

The stage from the points X0 (columns) to its end, `rounds` states a call, under the model's runtime `data`;
`each(state)` after every call. A lane
that would start again once the pool's columns are used up is ended where it is. `seconds` bounds the draws part
(phases 1 to 3), counted from its first call, as stage.run's does: when it has passed, the lanes still running are
returned where they are (`timed`). Returns the end points `x` (columns), the last state, the number of calls, the
gradients by lane and whether the time bound ended it.
"""
function first_stage_run(E::FirstStage, X0::AbstractMatrix; seeds = 1:E.lanes, pool = zeros(E.dim, 0),
                         rounds::Integer = 1, seconds::Real = Inf, data::NamedTuple = E.data, each = nothing)
    s = first_start(E, X0; data)
    calls = 0
    began = nothing
    timed = false
    while !s.finished
        s.phase != 0 && began === nothing && (began = time())
        s = first_step(E, s; seeds, pool, rounds, data)
        calls += 1
        each === nothing || each(s)
        if began !== nothing && !s.finished && time() - began > seconds
            timed = true
            break
        end
    end
    (; x = first_walker_points(s.W, E.dim), state = s, calls, gradients = copy(s.computed), timed)
end

# ---------------------------------------------------------------- the package's entries (src/PreWarmupHMC.jl)

# A Target's log density and gradient enter as the online entries bind them (`online_bindings(t).density`), so one
# source defines that binding.
# The lanes handed on below the level: those the stage ended below it (`left`), those whose log density
# is not finite, and those still running that have not been at or above the level since they (re)started (no stop,
# `hi` below it). A lane that stopped at the level draws around it, so its end point may lie below it and it is not
# counted here.
first_below(lp, level, left, stop, hi) =
    findall(i -> left[i] > 0.5 || !isfinite(lp[i]) || (stop[i] < 0 && !(hi[i] >= level)), eachindex(lp))

# Stopping a draws lane requires two log densities on opposite sides of its
# level. Its endpoint can be on either side. An optimizer stop never updates
# lo and hi. Exclude lanes still travelling, left behind, or with a nonfinite
# endpoint. Read each gradient from the same walker as its position.
@traceable function first_endpoint_metric(W, stop, lo, hi, left, omega, k, threshold)
    d = size(omega, 1)
    n = length(stop)
    X = zeros(n, d)
    GX = zeros(n, d)
    lp = first_walker_lps(W, d)
    w = zeros(n)
    for i in 1:n
        for r in 1:d
            X[i, r] = W[r, i]
            GX[i, r] = W[d+1+r, i]
        end
        reached = (stop[i] >= 0.0) & (lo[i] < hi[i]) & (left[i] < 0.5)
        w[i] = ifelse(reached & online_row_finite(X, GX, lp, i), 1.0, 0.0)
    end
    online_metric_fit(X, GX, w, omega, k, threshold)
end

function first_metric(s, d, k)
    omega = few_omega(d, online_metric_width(d, k))
    fit = first_endpoint_metric(s.W, s.stop, s.lo, s.hi, s.left, omega, k, log(1.5))
    (; centre = fit[1], inverse_mass = fit[2], directions = fit[3], variances = fit[4], rows = fit[5])
end

PreWarmupHMC.prewarmup(t::Target, pool::AbstractMatrix; kwargs...) = run_prewarmup(nothing, t, pool; kwargs...)

# The chart completion driver can observe the existing first_stage_run loop without exposing its state to callers.
function run_prewarmup(each, t::Target, pool::AbstractMatrix; chains::Integer = 16, seeds = 1:chains,
                       seconds::Real = 600, max_steps::Integer = 1000, states::Integer = 4096,
                       rounds::Integer = 64, data::NamedTuple = NamedTuple(), entries = nothing,
                       metric_rank::Integer = 8)
    d, n = dimension(t), Int(chains)
    metric_rank >= 0 || throw(ArgumentError("metric_rank must be nonnegative"))
    size(pool, 1) == d || throw(ArgumentError("the pool's points have $(size(pool, 1)) coordinates, the model $d"))
    size(pool, 2) >= n || throw(ArgumentError("$n chains start from the pool's first $n points; it has $(size(pool, 2))"))
    length(seeds) == n || throw(ArgumentError("one seed per chain: $n"))
    X0, spare = collect(Float64, pool[:, 1:n]), collect(Float64, pool[:, n+1:end])
    E = entries === nothing ?
        first_stage_entries(d, n, t.shared, online_bindings(t).density; max_steps, states, pool = max(size(spare, 2), 1),
                            data) :
        entries
    E.dim == d && E.lanes == n && E.pool >= size(spare, 2) ||
        throw(ArgumentError("the entries were made for $(E.lanes) lanes of dimension $(E.dim) and a pool of $(E.pool)"))
    took = @elapsed begin
        r = first_stage_run(E, X0; seeds = collect(Int64, seeds), pool = spare, rounds, seconds, data, each)
        metric = first_metric(r.state, d, Int(min(metric_rank, d)))
    end
    s = r.state
    lp = first_walker_lps(s.W, d)
    (; x = r.x, gradients = Int(sum(s.computed)), gradients_by_lane = Int.(s.computed), new_starts = Int(sum(s.attempts)),
     left_below = findall(>(0.5), s.left), below = first_below(lp, s.level, s.left, s.stop, s.hi), level = s.level,
     optimizer_level = s.opt_level, timed = r.timed, status = s.status, calls = r.calls, seconds = took, lp,
     state = s, entries = E, metric)
end

function PreWarmupHMC.prewarmup_warmup(t::Target, pool::AbstractMatrix, nuts, rng;
                                       settings::PreWarmupHMC.OnlineSettings = PreWarmupHMC.OnlineSettings(),
                                       seconds::Real = 600, seeds = 1:settings.chains, on_round = nothing,
                                       on_batch = nothing, kwargs...)
    stage = PreWarmupHMC.prewarmup(t, pool; chains = settings.chains, seeds, seconds, kwargs...)
    took = @elapsed warmup = PreWarmupHMC.online_warmup(t, stage.x, nuts, rng; settings, on_round, on_batch)
    (; stage, warmup, warmup_seconds = took)
end
