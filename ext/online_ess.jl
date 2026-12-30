# The end of the kept draws on evidence, for the resumable entries (online_entries.jl). At a look the smallest bulk ESS
# and the smallest tail ESS over all coordinates of the chains that count, and the largest rank-normalized R-hat, are
# computed by ReactiveKernelMethods' `worst_ess_rhat`. Bulk and tail ESS use MCMCDiagnosticTools' split-chain rule
# with all available lags. Fewer than ten stored draws per counted chain give NaN for both. The standard end needs
# both ESS targets and agreement on R-hat, including the second check on chains with at least eight kept draws.
#
# The kept draws the look reads are held in the state, `capacity` a chain (`online_store_push`): every `stride`-th kept
# draw of a chain, the stride doubling (every chain keeping every other stored draw) when a chain's store is full. Up
# to the first doubling these are all the kept draws.
#
# Every array has a size fixed by the store's (JAX has no array whose length depends on data): a helper reads the first
# entries of its vectors.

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
            got = coordinate_ess_rhat(V, m, n)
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
    normal_quantile(1.0 - upper, upper)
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

# A write is indexed by the draw's position in this batch, not by a slot in
# the (usually much larger) store. Zero skips a draw. Compact *before* that
# write: one batch can cross several thresholds and move its own earlier draws.
@traceable function online_store_writes(stored, stride, kept, kept_chain, count, columns)
    C = length(stored)
    capacity = div(columns, C)
    dest = fill(0, length(kept_chain))
    compact = fill(false, length(kept_chain))
    st = copy(stored)
    s = stride
    seen = copy(kept)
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
                compact[i] = true
                for cc in 1:C
                    st[cc] = div(st[cc] + 1, 2)
                end
                s = 2 * s
            end
            if (k - 1) % s == 0
                st[c] = st[c] + 1
                dest[i] = (c - 1) * capacity + st[c]
            end
        end
    end
    (dest, compact, st, s)
end

# Only the host's exclusively owned store is writable. Move odd slots in
# increasing order, never touching the tail (including now-unused slots).
function online_store_apply!(KS, KF, stored, dest, compact, X, F, order, kept_chain, count)
    capacity = div(size(KS, 2), length(stored))
    live = copy(stored)
    d = size(KS, 1)
    for i in 1:count
        if compact[i]
            for c in eachindex(live)
                offset = (c - 1) * capacity
                live[c] = cld(live[c], 2)
                for q in 2:live[c]
                    copyto!(KS, (offset + q - 1) * d + 1, KS, (offset + 2q - 2) * d + 1, d)
                    KF[offset + q] = KF[offset + 2q - 1]
                end
            end
        end
        col = dest[i]
        if col > 0
            copyto!(KS, (col - 1) * d + 1, X, (order[i] - 1) * d + 1, d)
            KF[col] = F[order[i]]
            live[kept_chain[i]] += 1
        end
    end
    nothing
end

# The pure, single-call entry needs the final source of every slot. Expand
# the same batch instructions only for that entry, including unused slots.
@traceable function online_store_places(stored, stride, kept, kept_chain, count, columns)
    plan = online_store_writes(stored, stride, kept, kept_chain, count, columns)
    dest = plan[1]
    compact = plan[2]
    C = length(stored)
    capacity = div(columns, C)
    source = fill(0, columns)
    for q in 1:columns
        source[q] = q
    end
    live = copy(stored)
    for i in 1:count
        if compact[i]
            for c in 1:C
                offset = (c - 1) * capacity
                live[c] = div(live[c] + 1, 2)
                for q in 2:live[c]
                    source[offset + q] = source[offset + 2 * q - 1]
                end
            end
        end
        if dest[i] > 0
            c = kept_chain[i]
            source[dest[i]] = columns + i
            live[c] = live[c] + 1
        end
    end
    (source, plan[3], plan[4])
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

# The same instructions for the draws' log densities.
@traceable function online_store_fill_entries(KF, source, kept_F)
    S = copy(KF)
    columns = length(KF)
    for q in 1:columns
        from = source[q]
        if from > columns
            S[q] = kept_F[from - columns]
        else
            S[q] = KF[from]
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
    med = floor(median(v))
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
# search's and the chart's model evaluations.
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
