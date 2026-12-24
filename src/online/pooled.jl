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
# The rule is written once, as `online_pooled_point` (ext/online_methods.jl), called once a round in which a warming
# chain's trajectory ended. This file holds its constants and the state it takes and gives.
#
# Chains that keep different best step sizes for good (not one stationary posterior) need not end: the standard error
# of the log step size, with chains as clusters, then does not fall below the tolerance.
#
# One addition to batched-nuts: in the stream, a chain's warm-up ends only while it is in the bulk
# (within `settings.bulk * sqrt(d / 2)` of the chains' upper quartile). The pool settles as before, but a chain still on its way in from far out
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
    PooledStep(log_steps; tolerance = 1.1, target = ONLINE_TARGET)

The pooled estimate of one step size for all chains, aimed at the mean acceptance `target` (strictly between 0 and 1,
[`online_target`](@ref)), and the evidence that it has settled. It starts at the mean of
the chains' log step sizes `log_steps`, and [`online_pooled`](@ref) gives the state after a round from the trajectories
that ended in it. The metric is fixed at the unit metric. Its evidence clock (batched-nuts' `count` and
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

