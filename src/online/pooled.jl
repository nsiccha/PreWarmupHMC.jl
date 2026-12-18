# The step size once the chart is learned, without a budget: batched-nuts' PooledStreaming with the metric fixed, in
# the frozen chart. The source is src/batched_nuts/warmup.py of
# batched-nuts 0.1.26: `_implied_inverse_step`, `_start_stream`, `_forget`, `_pool_stream`, `_update_stream`,
# `_own_sums`, `_cluster_error`, `_standard_error`, `_lane_median`, `_drop_step_evidence`, `_own_clocks` and the stop in
# `_stream_step`. Its defaults are DiagonalAdaptation's evidence "nuts" (one unit of evidence per trajectory end), mean
# tree acceptance, the target 0.8 (here a caller's `target`, 0.8 by default), tolerance 1.1, no jitter and no
# synchronization.
#
# 0.1.23 changed three things from 0.1.22 (67ff260). Each warming chain runs its own step size. Only the chains whose
# own step size is within POOLED_STEP_GROWTH of the chains' median feed the pool, and all step-size evidence is
# dropped when that median moves by the factor from where it was. Once the pool has settled it stays, and warm-up ends
# chain by chain: a chain whose own step size is below a quarter of the shared one warms on and joins when it no longer
# is.
#
# 0.1.24 counts each chain's doubling on its estimate's own clock. The metric's
# evidence is never dropped, so its count is the chain's total completed transitions. The step size's evidence starts
# again at a restart, and so does its count: from the chain's total then (`own_start`). Under 0.1.23 every restart asked
# every pooled chain to double its total, and with a few chains whose acceptance is noisy the next restart could come
# first, for good.
#
# 0.1.25 takes only finite values in the median (PreWarmupHMC 0.1.11 carried it first). 0.1.26: a chain that leaves
# keeps the step-size evidence it gave while inside, and adds none until it is back. Until then a chain that left took
# its evidence with it while the step-size clock kept counting that evidence, so the pool held a small part of what the
# clock asked to double. At a target of 0.95 one trajectory rejected outright divides a chain's own step size by 3.9,
# out of the factor-four range, and chains left often: on a 65-coordinate model with two random walks 99.5% of 362,272
# reports had been dropped, the step size last moved at report 361,991, and no chain ever ended its warm-up.
#
# batched-nuts runs every chain at once, one leapfrog step per chain in each round. Here a chain's trajectory is run
# whole when it starts, and the rounds are replayed from the trajectories' lengths in leapfrog steps
# ([`pooled_step_warmup!`](@ref)). A round in which no warming chain's trajectory ends changes nothing in batched-nuts,
# so only rounds with reports are replayed.
#
# Chains that keep different best step sizes for good (not one stationary posterior) need not end: the standard error
# of the log step size, with chains as clusters, then does not fall below the tolerance.
#
# One addition to batched-nuts: in the stream, a chain's warm-up ends only while it is in the bulk
# (`bulk_band`, as [`in_bulk`](@ref) has it). The pool settles as before, but a chain still on its way in from far out
# warms on and keeps no draws from there. On dyes, five of 15 chains were still 30 to 85 nats below the bulk when the
# pool settled, and kept their first ~1,000 draws there.

"""
    POOLED_STEP_GROWTH

However completely a trajectory was accepted, it implies a step size at most this many times its own (batched-nuts'
`_STEP_GROWTH`). Full acceptance would imply an infinite one, and the first trajectories of chains that start far
out are accepted in full.
"""
const POOLED_STEP_GROWTH = 4.0

"""
    POOLED_OWN_GAIN

A warming chain's own step size is a running average of the `1 / step^2` its trajectories implied, in which the latest
counts this much (batched-nuts' `_OWN_GAIN`). Full acceptance multiplies the step by about 1.84. Rejection
multiplies it by 0.5 at target 0.8 and about 0.26 at target 0.95.
"""
const POOLED_OWN_GAIN = 0.75

"""
    implied_inverse_step(acceptance, step, target)

`1 / step^2` at which a trajectory run at `step` would have met the `target` acceptance, taking `1 - acceptance` to
grow with the square of the step size: `max(1 - acceptance, (1 - target) / POOLED_STEP_GROWTH^2) / ((1 - target)
step^2)`. The implied step size is at most [`POOLED_STEP_GROWTH`](@ref) times `step`.
"""
implied_inverse_step(acceptance, step, target) = online_implied(acceptance, step, target, POOLED_STEP_GROWTH)

"""
    PooledStep(log_steps; tolerance = 1.1, target = ONLINE_TARGET)

The pooled estimate of one step size for all chains, aimed at the mean acceptance `target` (strictly between 0 and 1,
[`online_target`](@ref)), and the evidence that it has settled. It starts at the mean of
the chains' log step sizes `log_steps`, and [`pooled_round!`](@ref) updates it once per round with the trajectories
that ended in that round. The metric is fixed at the unit metric. Its evidence clock (batched-nuts' `count` and
`metric_since`) still enters the test that the evidence has doubled.
"""
mutable struct PooledStep
    tolerance::Float64
    target::Float64
    count::Float64                  # the metric's evidence clock: trajectory ends received
    metric_since::Float64           # that clock when the metric last moved (with the metric fixed: its first evidence)
    step_count::Float64             # trajectory ends received: the step size's clock
    step_weight::Float64            # their weight after forgetting
    inverse_step::Float64           # pooled estimate of 1 / step^2 at the target acceptance
    log_step::Float64               # the pooled log step size to install
    step_lag::Float64               # log_step smoothed on the logarithm of its clock
    step_since::Float64             # the clock when the step size last moved by the tolerance or more
    own_reports::Vector{Float64}    # per chain: its trajectory ends after forgetting
    own_steps::Vector{Float64}      # its weighted contributions to inverse_step
    own_metric_since::Vector{Int}   # its completed transitions when the metric last moved
    own_step_since::Vector{Int}     # and when the step size did
    own_start::Vector{Int}          # and when the step-size evidence last began: the zero of its step-size count
    completed::Vector{Int}          # its completed transitions
    change::Float64                 # the last round's change of the log step size from its lagged value
    error::Float64                  # and the standard error of the log step size (chains as clusters)
    own_step::Vector{Float64}       # each chain's running estimate of 1 / step^2
    anchor::Float64                 # median log own_step when this pool's step evidence began
    pool_settled::Bool              # the shared estimates are frozen
    warming::Vector{Bool}           # chains not yet using the frozen shared step
end

function PooledStep(log_steps::AbstractVector{<:Real}; tolerance::Real = 1.1, target::Real = ONLINE_TARGET,
                    member::AbstractVector{Bool} = trues(length(log_steps)))
    C = length(log_steps)
    C >= 2 || throw(ArgumentError("the pooled step size needs at least two chains for its standard error; got $C"))
    isfinite(tolerance) && tolerance > 1 || throw(ArgumentError("tolerance must be finite and greater than one"))
    target = online_target(target)
    start = sum(log_steps[member]) / max(count(member), 1)
    own_logs = log.(exp.(-2 .* log_steps))
    own_logs[.!member] .= -2 * start                        # a chain outside the chart says nothing about the median
    PooledStep(tolerance, target, 0.0, 0.0, 0.0, 0.0, 0.0, start, start, 0.0, zeros(C), zeros(C), zeros(Int, C),
               zeros(Int, C), zeros(Int, C), zeros(Int, C), NaN, NaN, exp.(-2 .* log_steps), median(own_logs), false, fill(true, C))
end

# The source uses 32 bisections over lanes, returning the lower middle when even.
# Keep that arithmetic (including its finite precision) for round-by-round parity.
# Only finite values take part (also in `online_lane_median` in ext/online_methods.jl): an
# infinite own 1 / step^2 (a chain whose step size underflowed, as one stuck at a non-finite log density) would keep
# `high` infinite, so that no chain agreed with the median and none ever ended its warm-up.
function pooled_lane_median(values, take)
    low, high, n = floatmax(Float64), -floatmax(Float64), 0
    for c in eachindex(values)
        if take[c] && isfinite(values[c])
            low, high = min(low, values[c]), max(high, values[c])
            n += 1
        end
    end
    for _ in 1:32
        middle = 0.5 * (low + high)
        below = count(c -> take[c] && isfinite(values[c]) && values[c] <= middle, eachindex(values))
        if below >= 0.5 * n
            high = middle
        else
            low = middle
        end
    end
    high
end

# A median move drops all step evidence and its clock; the estimate stays until new evidence arrives. A chain that
# leaves keeps what it gave (batched-nuts 0.1.26). The metric clock stays, as in batched-nuts, even when the metric is
# fixed.
function drop_step_evidence!(P::PooledStep, restart)
    restart || return P
    P.step_weight = 0.0
    P.step_count = 0.0
    P.own_reports .= 0.0
    P.own_steps .= 0.0
    P
end

# Cluster standard error of the log step size, also evaluated after the pool freezes.
function pooled_step_error(P::PooledStep)
    squares, clusters = 0.0, 0
    for c in eachindex(P.own_reports)
        r = P.own_reports[c]
        if r > 0
            squares += ((P.own_steps[c] - r * P.inverse_step) / (P.step_weight * P.inverse_step))^2
            clusters += 1
        end
    end
    0.5 * (clusters > 1 ? sqrt(clusters / max(clusters - 1, 1) * squares) : NaN)
end

"""
    pooled_round!(P, ended, acceptance, step) -> settled::Bool

Process trajectory reports for the chains still warming. Each chain averages its own
implied inverse squared step with gain 0.75. The pool takes reports from chains within a factor four
of the median step; a chain outside adds nothing until it is back and keeps what it gave, and a median
move by that factor restarts the step evidence.

The pool settles once its estimates and cluster standard errors are within `tolerance`
while the evidence doubled, including each participating chain's transitions on each
estimate's own clock ([`own_clocks!`](@ref)).
It then stays fixed. Participating chains, and chains whose own step is at least a
quarter of the shared step, finish in that round if they are in the bulk (`arrived`, every chain by default, as in
batched-nuts). Others warm on at their own steps. A chain that is no `member` (one outside the chart the others sample
in) adapts its own step size, gives the pool nothing and does not finish.
`P.warming` records which remain; the return value is true when none remain.
"""
function pooled_round!(P::PooledStep, ended::AbstractVector{Bool}, acceptance::AbstractVector{<:Real},
                       step::AbstractVector{<:Real}; arrived::AbstractVector{Bool} = trues(length(ended)),
                       ending::Bool = true, settled_pooled::Union{Nothing,AbstractVector{Bool}} = nothing,
                       member::AbstractVector{Bool} = trues(length(ended)))
    C = length(P.completed)
    length(ended) == length(acceptance) == length(step) == length(arrived) == C ||
        throw(DimensionMismatch("one entry per chain"))
    limit, reach = log(P.tolerance), 2 * log(POOLED_STEP_GROWTH)
    reports = ended .& P.warming
    done = copy(P.completed)                       # each chain's completed transitions before this round
    implied = [reports[c] ? implied_inverse_step(acceptance[c], step[c], P.target) : 0.0 for c in 1:C]
    for c in 1:C
        P.own_step[c] = online_own_next(P.own_step[c], implied[c], reports[c], POOLED_OWN_GAIN)
        P.completed[c] += reports[c]
    end
    log_own = log.(P.own_step)
    pooling = P.warming .& member .& !P.pool_settled
    middle = pooled_lane_median(log_own, pooling)
    agree = abs.(log_own .- middle) .<= reach
    pooled = pooling .& agree
    stable = P.pool_settled
    if !P.pool_settled
        old_metric_since, old_step_since = P.metric_since, P.step_since
        restart = abs(middle - P.anchor) > reach
        restart && (P.anchor = middle)
        drop_step_evidence!(P, restart)
        reports .&= pooled
        implied = ifelse.(reports, implied, 0.0)
        n = Float64(count(reports))
        old_count = P.count
        P.count += n
        n > 0 && old_count == 0 && (P.metric_since = P.count)
        old_step_count = P.step_count
        P.step_count += n
        keep = n > 0 ? old_step_count / P.step_count : 1.0
        step_weight = keep * P.step_weight + n
        n > 0 && (P.inverse_step = (keep * P.step_weight * P.inverse_step + sum(implied)) / step_weight)
        P.step_weight = step_weight
        defined = P.inverse_step > 0 && isfinite(P.inverse_step)
        defined && (P.log_step = -0.5 * log(P.inverse_step))
        P.step_lag = keep * P.step_lag + (1 - keep) * P.log_step
        change = abs(P.log_step - P.step_lag)
        moved = !(defined && change < limit) || old_step_count == 0
        if n > 0 && moved
            P.step_since = P.step_count
            P.step_lag = P.log_step
        end
        held = P.metric_since > 0 && P.step_since > 0 && P.count >= 2 * P.metric_since &&
               P.step_count >= 2 * P.step_since && isfinite(change) && change < limit
        for c in 1:C
            P.own_reports[c] = keep * P.own_reports[c] + reports[c]
            P.own_steps[c] = keep * P.own_steps[c] + implied[c]
        end
        error = pooled_step_error(P)
        statistic = max(change, 2 * error)
        behind = own_clocks!(P, done, P.metric_since != old_metric_since, P.step_since != old_step_since, restart, pooled)
        stable = held && isfinite(statistic) && statistic < limit && !behind
        P.change, P.error = change, error
    else
        P.change, P.error = abs(P.log_step - P.step_lag), pooled_step_error(P)
    end
    if stable
        if ending
            for c in 1:C
                if arrived[c] && member[c] && (pooled[c] || log_own[c] + 2 * log(exp(P.log_step)) <= reach)
                    P.warming[c] = false
                end
            end
        end
        settled_pooled === nothing || P.pool_settled || (settled_pooled .= pooled)
        P.pool_settled = true
    end
    !any(P.warming)
end

"""
    member_arrivals(lp, member, bulk_band) -> mask

The members within `bulk_band` of the upper quartile of the log densities `lp`, with every other chain counted at the
lowest member's: only the members say where the bulk is, and only they arrive.
"""
function member_arrivals(lp::AbstractVector, member::AbstractVector{Bool}, bulk_band::Real)
    lp = copy(lp)
    all(member) || (lp[.!member] .= minimum(lp[member]; init = Inf))
    (lp .>= numpy_quantile(lp, 0.75) - bulk_band) .& member
end

"""
    pooled_barrier!(P, settled_pooled, arrived) -> settled::Bool

The endings of warm-up at a barrier: with the pool settled, every warming chain in the bulk
(`arrived`) that was pooled in the round the pool settled (`settled_pooled`), or whose own step size is at least a
quarter of the shared one, ends its warm-up, as [`pooled_round!`](@ref) ends them in a round. Returns whether no chain
warms any more.
"""
function pooled_barrier!(P::PooledStep, settled_pooled::AbstractVector{Bool}, arrived::AbstractVector{Bool})
    P.pool_settled || return !any(P.warming)
    reach = 2 * log(POOLED_STEP_GROWTH)
    for c in eachindex(P.warming)
        if P.warming[c] && arrived[c] && (settled_pooled[c] || log(P.own_step[c]) + 2 * log(exp(P.log_step)) <= reach)
            P.warming[c] = false
        end
    end
    !any(P.warming)
end

"""
    own_clocks!(P, done, metric_moved, step_moved, restart, pooled) -> behind::Bool

batched-nuts' `_own_clocks`: each chain notes its completed transitions when an estimate moves (`metric_moved`,
`step_moved`), and its step-size count starts again from its completed transitions before the round (`done`) when the
round dropped all step-size evidence (`restart`). Warm-up waits while a `pooled` chain has yet to at least double (and
complete two) on either clock: its total since the start for the metric, its transitions since `own_start` for the
step size.
"""
function own_clocks!(P::PooledStep, done, metric_moved::Bool, step_moved::Bool, restart::Bool, pooled)
    behind = false
    for c in eachindex(P.completed)
        completed = P.completed[c]
        restart && (P.own_start[c] = done[c])
        metric_moved && (P.own_metric_since[c] = completed)
        step_moved && (P.own_step_since[c] = completed)
        start = P.own_start[c]
        short = completed < 2 * max(P.own_metric_since[c], 1) ||
                completed - start < 2 * max(P.own_step_since[c] - start, 1)
        behind |= pooled[c] && short
    end
    behind
end

"""
    StreamBatches(chains; buffer = 4 chains, rounds_per_batch = 64)

Where batched-nuts' `sample_batches` ends a batch (stream.py `_round_batches`, nuts.py `_loop`), for a stream of
`chains` chains whose record buffer holds `buffer` kept draws, looked at every `rounds_per_batch` rounds. The device
loop runs rounds until, before the next one,

- the rounds since the last batch reach the next multiple of `rounds_per_batch`;
- the buffer has no room for one more draw of every chain;
- a kept draw is waiting while none has been yielded yet (the first draw is yielded in the round that made it);
- or no chain warms up any more: the warm-up loop hands over to the sampling loop.

Then it yields a batch when draws are waiting or the round is a multiple of `rounds_per_batch`, and empties the
buffer. Warm-up events stop the loop too, but it resumes without yielding, so they move no batch. See
[`stream_round!`](@ref).
"""
mutable struct StreamBatches
    chains::Int
    buffer::Int
    rounds_per_batch::Int
    records::Int          # kept draws waiting in the buffer
    first::Bool           # no kept draw has been yielded yet
end
StreamBatches(chains::Integer; buffer::Integer = 4 * chains, rounds_per_batch::Integer = 64) =
    StreamBatches(chains, buffer, rounds_per_batch, 0, true)

"""
    stream_round!(B, round, records, warm_over) -> yielded

After round `round`, in which `records` kept draws were completed and, with `warm_over`, the last chains ended their
warm-up: whether the stream yields a batch now ([`StreamBatches`](@ref)). Rounds in which nothing happens need not be
passed, except that a multiple of `rounds_per_batch` yields an empty batch: [`next_batch_round`](@ref).
"""
function stream_round!(B::StreamBatches, round::Integer, records::Integer, warm_over::Bool)
    B.records += records
    returns = round % B.rounds_per_batch == 0 || B.records + B.chains > B.buffer || (B.first && B.records > 0) || warm_over
    returns || return false
    yielded = B.records > 0 || round % B.rounds_per_batch == 0
    B.records > 0 && (B.first = false)
    B.records = 0
    yielded
end

"""
    next_batch_round(B, rounds) -> round

The next round after `rounds` at which the stream yields even when nothing happens: the next multiple of
`rounds_per_batch`.
"""
next_batch_round(B::StreamBatches, rounds::Integer) = rounds + B.rounds_per_batch - rounds % B.rounds_per_batch

"""
    pooled_chains(counts) -> keep, n

Which chains count when chains have different numbers of kept draws: those with
at least half the median number, and 8 at least. Returns the mask and the number of draws each of them is cut to, the
smallest among them (0 if no chain counts).
"""
function pooled_chains(counts::AbstractVector{<:Integer})
    keep = counts .>= max(8, 0.5 * median(counts))
    keep, any(keep) ? minimum(counts[keep]) : 0
end

"""
    KeptDraw

A kept draw of the stream ([`pooled_stream!`](@ref)): the chain's position after the transition (in the coordinates
the transition runs in), the transition's mean acceptance, its leapfrog steps, whether it diverged, the round in
which it was completed, and the frame log density `f` and gradient `g` the transition ended with.
"""
struct KeptDraw
    r::Vector{Float64}
    acceptance::Float64
    steps::Int
    divergent::Bool
    round::Int
    f::Float64
    g::Vector{Float64}
end
KeptDraw(r::Vector{Float64}, acceptance::Float64, steps::Int, divergent::Bool, round::Int) =
    KeptDraw(r, acceptance, steps, divergent, round, NaN, Float64[])

"""
    pooled_stream!(chains, step, control, nuts, rng, counts; draws = nothing, stop_rule = nothing, tolerance = 1.1,
                   target = ONLINE_TARGET, rounds_per_batch = 64, buffer = 4 length(chains), max_rounds = nothing,
                   bulk_band = Inf, on_round = nothing, on_batch = nothing)

batched-nuts' warm-up without a budget ([`PooledStep`](@ref)), from each chain's current state in `chains` (fields
`r`, `f`, `g`, updated in place) and its step size `step`, with the transition `nuts` at `control()`. The pooled step
size aims at the mean acceptance `target` (0.8 by default; strictly between 0 and 1), and so does each warming
chain's own step size. The rounds of
batched-nuts are replayed from each trajectory's length in leapfrog steps: a trajectory of `n` steps that starts in
round `s` ends in round `s + n - 1`, and the chain's next trajectory starts in the round after. A warming chain runs at
its own step size. When a chain's warm-up ends it takes the shared step size; if its trajectory is still running it
keeps that trajectory's starting state, as batched-nuts abandons the trajectory. A round in which no warming chain's
trajectory ends changes nothing in the warm-up, so only rounds with reports go to [`pooled_round!`](@ref).
A chain's warm-up ends only in a round in which its log density (its trajectory's end, if the trajectory ended then)
is within `bulk_band` of the upper quartile of the chains' ([`in_bulk`](@ref)); the default, `Inf`, is batched-nuts'
rule, and [`online_warmup`](@ref) passes `bulk * sqrt(d / 2)`.

- `draws = nothing`: batched-nuts' `warmup()`. A chain whose warm-up has ended waits, and the warm-up returns once every
  chain's has. `counts["nuts"]` gets the leapfrog steps batched-nuts takes, those of an abandoned trajectory up to its
  abandonment included. Returns `(step, P)`, `step` the shared step size for every chain.
- `draws = k`: one stream (`sample_batches` with PooledStreaming, the metric fixed), in which a chain samples from the
  round after its warm-up ended, the ends of its trajectories being kept draws ([`KeptDraw`](@ref)), while the others
  warm up on. The stream is looked at once per batch ([`StreamBatches`](@ref)) and stops after the batch in which the
  median chain (the median rounded toward zero) has `k` kept draws. A round is one leapfrog step of every chain, so
  the stream's gradients are `C` for the first evaluation and `C` a round; `counts["nuts"]` gets nothing here.
  Returns `(; step, P, kept, rounds, ended_round, stopped)`: the step size each chain runs at, the pooled state, per
  chain its kept draws, the rounds run, the round in which each chain's warm-up ended (0 while it warms up), and
  `:draws` (or `:rounds` at `max_rounds`, a bound for checks only).
- `stop_rule = rule`: the same stream, ended after the batch for which `rule(kept, round)` is true (`stopped = :rule`)
  instead of on a number of kept draws: how a check ends it as the resumable entries do, on the evidence
  ([`online_entries`](@ref)). `draws` and `stop_rule` are not given together.

With `barrier = true` (the stream only) a chain's warm-up ends only at a barrier, the end of a batch
every `rounds_per_batch` rounds, if it is then in the bulk and was pooled when the pool settled or runs a step size at
least a quarter of the shared one ([`pooled_barrier!`](@ref)); its pending trajectory is abandoned and it samples from
the round after. The pool's statistics take every report in round order as without, and a warming chain's own step
size only its own reports, so between barriers a chain reads nothing of the others: its chains can be stepped in
groups. The stream yields at every barrier and only there.

Either way `counts["divergent"]` gets the warm-up transitions that diverged, and a nonfinite acceptance counts as 0.
`on_round` (if given) gets each warm-up round's `(; round, ended, acceptance, step, settled, P)`, `on_batch` each
yielded batch's `(; round, kept, stop)` with `kept` the kept draws per chain so far, and copies of the stream's state
(`step`, `P`, `start`, `pending`, `ended_round`, `records`, `first`, `rounds`, `chains`, `counts`,
`settled_pooled`: with barriers, the chains pooled in the round the pool settled).
"""
function pooled_stream!(chains, step::AbstractVector{<:Real}, control, nuts, rng, counts; draws::Union{Nothing,Integer} = nothing,
                        stop_rule = nothing, tolerance::Real = 1.1, target::Real = ONLINE_TARGET,
                        rounds_per_batch::Integer = 64, buffer::Integer = 4 * length(chains),
                        max_rounds::Union{Nothing,Integer} = nothing, bulk_band::Real = Inf, on_round = nothing,
                        on_batch = nothing, barrier::Bool = false, outside = nothing)
    C = length(chains)
    member = outside === nothing ? trues(C) : outside.in_chart
    draws === nothing || stop_rule === nothing ||
        throw(ArgumentError("the stream ends either on `draws` or on `stop_rule`, not on both"))
    stream = draws !== nothing || stop_rule !== nothing
    barrier && !stream && throw(ArgumentError("barriers are the stream's: give `draws` or `stop_rule`"))
    ended_by = stop_rule === nothing ? :draws : :rule
    settled_pooled = falses(C)       # with barriers: the chains pooled in the round the pool settled
    step = collect(Float64, step)
    P = PooledStep(log.(step); tolerance, target, member)
    start = zeros(Int, C)                          # the round of the current trajectory's first leapfrog step
    pending = Vector{Any}(undef, C)
    function begin!(c, round)
        ch = chains[c]
        start[c] = round
        pending[c] = outside === nothing ? nuts(ch.r, ch.f, ch.g, step[c], control(), draw_key!(rng, c)) :
                     outside.move(c, step[c])
    end
    last_round(c) = start[c] + pending[c][5] - 1
    foreach(c -> begin!(c, 1), 1:C)
    ended_round = zeros(Int, C)
    kept = [KeptDraw[] for _ in 1:C]
    B = StreamBatches(C; buffer, rounds_per_batch)
    rounds = 0
    # the stream's state at a batch, for `on_batch`: what the resumable entries carry from one batch to the next
    state() = (; step = copy(step), P = deepcopy(P), start = copy(start), pending = deepcopy(pending),
               ended_round = copy(ended_round), records = B.records, first = B.first, rounds, chains = deepcopy(chains),
               counts = copy(counts), settled_pooled = copy(settled_pooled), in_chart = copy(member))
    # A yielded batch: the chains outside the chart whose point sits in it now join, each with a step size searched from
    # the shared one, and start afresh there; then the look.
    function at_batch!(b)
        if outside !== nothing && !all(member)
            joined = outside.join!()
            if any(joined)
                found = outside.search!(fill(P.log_step, C), joined)
                for c in findall(joined)
                    P.own_step[c] = exp(-2 * found[c])
                    step[c] = exp(found[c])
                    begin!(c, b + 1)
                end
            end
        end
        batch_stop(kept, draws, stop_rule, b, on_batch, state)
    end
    # With barriers, warm-up ends only at the end of a batch, every `rounds_per_batch` rounds, for the
    # chains then in the bulk; the pool's statistics take every report in round order as without, and a chain's own
    # step size only its own reports, so between barriers a chain reads nothing of the others. The stream yields at
    # every barrier and only there.
    function at_barrier!(b)
        if any(P.warming) && P.pool_settled
            arrived = member_arrivals([Float64(chains[c].f) for c in 1:C], member, bulk_band)
            was = copy(P.warming)
            pooled_barrier!(P, settled_pooled, arrived)
            for c in 1:C
                if was[c] && !P.warming[c]          # its pending trajectory is abandoned, as in a round
                    ended_round[c] = b
                    step[c] = exp(P.log_step)
                    begin!(c, b + 1)
                end
            end
        end
        B.records = 0
        any(!isempty, kept) && (B.first = false)
        at_batch!(b)
    end
    while true
        round = minimum(last_round(c) for c in 1:C if stream || P.warming[c])
        if barrier && round > next_batch_round(B, rounds)           # nothing ends before the barrier
            rounds = next_batch_round(B, rounds)
            max_rounds !== nothing && rounds > max_rounds && return (; step, P, kept, rounds, ended_round, stopped = :rounds)
            at_barrier!(rounds) && return (; step, P, kept, rounds, ended_round, stopped = ended_by)
            continue
        end
        if stream && round > next_batch_round(B, rounds)            # an empty stretch: the next batch is yielded anyway
            rounds = next_batch_round(B, rounds)
            max_rounds !== nothing && rounds > max_rounds && return (; step, P, kept, rounds, ended_round, stopped = :rounds)
            stream_round!(B, rounds, 0, false) && at_batch!(rounds) &&
                return (; step, P, kept, rounds, ended_round, stopped = ended_by)
            continue
        end
        rounds = round
        stream && max_rounds !== nothing && round > max_rounds && return (; step, P, kept, rounds, ended_round, stopped = :rounds)
        warming = copy(P.warming)
        finished = [(stream || warming[c]) && last_round(c) == round for c in 1:C]   # without the stream a chain done waits
        ended = finished .& warming
        settled = false
        if any(ended)
            acceptance = [ended[c] && isfinite(pending[c][4]) ? Float64(pending[c][4]) : 0.0 for c in 1:C]
            lp_now = [finished[c] ? Float64(pending[c][2]) : Float64(chains[c].f) for c in 1:C]
            arrived = member_arrivals(lp_now, member, bulk_band)
            settled = barrier ? pooled_round!(P, ended, acceptance, step; ending = false, settled_pooled, member) :
                                pooled_round!(P, ended, acceptance, step; arrived, member)
            on_round === nothing || on_round((; round, ended, acceptance, step = copy(step), settled, P))
        end
        records = 0
        for c in 1:C
            if finished[c]
                r, f, g, acc, nsteps, div = pending[c]
                chains[c].r, chains[c].f, chains[c].g = r, f, g
                if warming[c]
                    stream || (counts["nuts"] += nsteps)
                    counts["divergent"] += div
                else
                    push!(kept[c], KeptDraw(copy(r), acc, nsteps, div, round, Float64(f), copy(g)))
                    records += 1
                end
            elseif warming[c] && !P.warming[c] && !stream
                counts["nuts"] += round - start[c] + 1          # the leapfrog steps the abandoned trajectory had taken
            end
            warming[c] && !P.warming[c] && (ended_round[c] = round)
        end
        stream || (settled && return fill(exp(P.log_step), C), P)
        for c in 1:C
            if warming[c] && !P.warming[c]                     # its warm-up ended: in the stream it samples from the next round
                stream && (step[c] = exp(P.log_step); begin!(c, round + 1))
            elseif finished[c]
                warming[c] && (step[c] = 1 / sqrt(P.own_step[c]))
                begin!(c, round + 1)
            end
        end
        if barrier
            round % B.rounds_per_batch == 0 && at_barrier!(round) &&
                return (; step, P, kept, rounds, ended_round, stopped = ended_by)
        elseif stream
            warm_over = any(warming) && !any(P.warming)
            stream_round!(B, round, records, warm_over) && at_batch!(round) &&
                return (; step, P, kept, rounds, ended_round, stopped = ended_by)
        end
    end
end

# The look at a yielded batch: stop once the median chain has `draws` kept draws, or when `stop_rule(kept, round)`
# says so. `on_batch` also gets the stream's state (`state()`).
function batch_stop(kept, draws, stop_rule, round, on_batch, state = () -> NamedTuple())
    stop = stop_rule === nothing ? floor(Int, median(length.(kept))) >= draws : Bool(stop_rule(kept, round))
    on_batch === nothing || on_batch(merge((; round, kept, stop), state()))
    stop
end

"""
    pooled_step_warmup!(chains, step, control, nuts, rng, counts; tolerance = 1.1, target = ONLINE_TARGET,
                        on_round = nothing) -> step, P

batched-nuts' `warmup()` with PooledStreaming and the metric fixed: [`pooled_stream!`](@ref) without kept draws.
Returns the common step size for every chain and `P`, whose `completed` are each chain's completed transitions.
"""
pooled_step_warmup!(chains, step::AbstractVector{<:Real}, control, nuts, rng, counts; tolerance::Real = 1.1,
                    target::Real = ONLINE_TARGET, on_round = nothing) =
    pooled_stream!(chains, step, control, nuts, rng, counts; tolerance, target, on_round)
