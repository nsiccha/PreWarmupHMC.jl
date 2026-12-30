# The settings of the warm-up that learns its chart, the record of the evidence that ends learning, and the frame density
# of the per-effect chart. The warm-up itself is the resumable entries (`online_entries`, ext/online_entries.jl).

"""
    OnlineSettings(; chains = 16, segment = 5, flat_segments = 8, flat_tol = 0.1, cap = 4000, bulk = 10.0,
                   learn = :bulk, tolerance = 1.1, keep = 0.5, forget = 1.0, levels = 4, metric_rank = 8, window = 0,
                   max_depth = 10, rounds_per_batch = 64, ess = 400.0, rhat = 1.01, look = 50, capacity = 1000,
                   target = ONLINE_TARGET, refit_growth = 0.1)

The settings of the warm-up, with their defaults. No warm-up count is set:

- learning ends when the loss on held-out draws levels off ([`online_ending`](@ref), `flat_segments`, `flat_tol`),
  shared positions and gradients are stable across chains, and every chain is in the bulk: within `bulk * sqrt(d / 2)`
  of the upper quartile of the chains' log densities. Or learning has waited for the others as long again as the
  evidence took: a chain that cannot move is then left to the stream, which counts a chain only once it has ended its
  warm-up in the bulk. The clock starts once more than half of the chains are in the bulk, or once fewer, but at
  least two, have been there for as long again as it took their number to form;
- then one stream of batched-nuts' warm-up without a budget settles one step size within a factor `tolerance`, ends
  warm-up chain by chain and yields the kept draws. The chains that count have at least half the median number, cut to
  the shortest of them. The stream is looked at every `rounds_per_batch` rounds;
- a chart still improving after `cap` transitions is frozen as it is, the run is reported as not settled, and the
  stream follows as always.

The chart learns from the draws at or above the learning edge: with `learn = :bulk` (the default) the edge of the
bulk, with `learn = :band` the arrival edge ([`arrival_band`](@ref) below the upper quartile).

`ending`, `warm`, `final` and `draws` have no effect. They belonged to a second warm-up loop that 0.1.79 removed. The
fields stay because a saved run (`checkpoint_dir`) holds this struct field by field, and could not be read without
them. [`online_entries`](@ref) accepts only `ending = :evidence`.

A draw is learned from while it is among the latest share `keep` of the transitions so far, with weight
`(s / now)^forget` for a draw made at transition `s`. Once more than half of the chains are in the bulk, draws made before that are no longer learned from. The newest segment is held out to score the fit.
`window` counts pooled rows across all chains. Each row keeps a position and gradient in every coordinate,
a chain identifier, a transition stamp and a log density. 0 requests 16,000 rows, which the resumable entries may
reduce to fit memory ([`chart_memory`](@ref)). A positive window stays fixed. Leave room for both training and
held-out draws. The separate diagnostic store uses `capacity` draws per chain.
`levels` zooms of the search for each effect's `rho`.

The chart is refitted once the transitions so far have grown by the share `refit_growth` since its last refit, and
after every segment while that share of them is less than a segment. A refit costs about what its weighted draws do,
and those grow with the transitions, so refits after every segment would cost learning time quadratic in its length;
on this schedule all of them together cost a fixed multiple of the last, and learning's own work stays linear in its
length. A segment without a refit scores the incumbent on its new draws for the evidence: the current chart, or
before the first chart the diagonal metric. `refit_growth = 0` refits after every segment, the
former rule.

In the resumable entries `metric_rank` bounds the number of directions on top of the diagonal
in each frame. Zero fits a diagonal alone. Metric updates use bulk rows even with `learn = :band`.

The resumable entries ([`online_entries`](@ref)) check the stream at batch boundaries every `look` kept draws of the
median chain. The standard rule requires the minimum bulk and tail effective sample sizes (ESS) across coordinates
of the counted chains to reach `ess`. Each chain is split in two for ESS, so at least ten stored draws per counted
chain are needed. The maximum rank-normalized R-hat must also fall below `rhat` for those chains,
then for all chains with at least eight kept draws. Lowering `ess` alone may save no draws. For a smoke test only,
`default_settings(t; chains = 4, ess = 40.0, rhat = 1.05)` accepts weaker agreement than the default 1.01.
Neither setting limits elapsed time. See [`online_step`](@ref) for stopping early.

The entries hold at most
`capacity` kept draws a chain for these looks (an even number, at least 16): when a chain's store is full, every chain
keeps every other stored draw, and from then on every second kept draw is stored (later every fourth, and so on). Up to
then the looks read every kept draw.

`target` (default [`ONLINE_TARGET`](@ref), 0.8; 0.95 from [`default_settings`](@ref) for a target with a coupled
cell; strictly between 0 and 1) is the mean acceptance every step-size rule
aims at: each chain's update after a segment, the
first-step searches' one-step acceptance, and the pooled step size of the stream ([`online_pooled`](@ref)).
"""
Base.@kwdef struct OnlineSettings
    chains::Int = 16
    segment::Int = 5
    ending::Symbol = :evidence
    flat_segments::Int = 8
    flat_tol::Float64 = 0.1
    cap::Int = 4000
    bulk::Float64 = 10.0
    learn::Symbol = :bulk
    tolerance::Float64 = 1.1
    warm::Int = 500
    final::Int = 100
    draws::Int = 500
    keep::Float64 = 0.5
    forget::Float64 = 1.0
    levels::Int = 4
    metric_rank::Int = 8
    window::Int = 0
    max_depth::Int = 10
    rounds_per_batch::Int = 64
    ess::Float64 = 400.0
    rhat::Float64 = 1.01
    look::Int = 50
    capacity::Int = 1000
    target::Float64 = ONLINE_TARGET
    refit_growth::Float64 = 0.1
end

# How many nats below the best chain the posterior mass a chain explores may lie before the chain is left out, by
# default: WarmupHMC's own default for `max_admitted_log_mass_gap`. Not a field of `OnlineSettings`, since a saved run
# holds that struct field by field.
const LOG_MASS_GAP = 25.0

function checked_log_mass_gap(gap)
    gap isa Real && !(gap isa Bool) && gap >= 0 || throw(ArgumentError(
        "`max_admitted_log_mass_gap` must be a number ≥ 0, in nats (Inf leaves no chain out for its mass); got $(repr(gap))"))
    Float64(gap)
end

window_size(s::OnlineSettings) = s.window > 0 ? s.window : 16_000

"""
    OnlineEnd(; flat_segments = 8, flat_tol = 0.1)

The evidence that ends learning, as [`online_ending`](@ref) takes it once per segment: the transition from which it counts
(`in_since`, `nothing` while too few chains are in the bulk), the watched losses since (`recent`), the last mark (`mark`,
`since`), and the transition at which the chains were last found to have moved (`last_move`, `nothing` while they have
not: [`online_learning_shift`](@ref), whose caller then empties `recent` and sets the mark to the segment's loss). `most`
says whether more than half of the chains were in the bulk after the last segment, `held` how many were, and `held_since`
from which transition that number has not changed.
"""
mutable struct OnlineEnd
    flat_segments::Int
    flat_tol::Float64
    in_since::Union{Nothing,Int}
    recent::Vector{Float64}
    mark::Union{Nothing,Float64}
    since::Union{Nothing,Int}
    learned::Bool
    last_move::Union{Nothing,Int}
    most::Bool
    held::Int
    held_since::Int
end
OnlineEnd(; flat_segments = 8, flat_tol = 0.1) =
    OnlineEnd(flat_segments, flat_tol, nothing, Float64[], nothing, nothing, false, nothing, false, 0, 0)

"""
    online_control_length(t) -> Int

The length of the per-effect chart's control, the sampler's density's runtime data: `[0; zeros]` for the model's own
coordinates, `[1; chart]` with the chart as a vector ([`chart_vector`](@ref)) otherwise. It is fixed for a model, so
that neither a new chart nor leaving the model's own coordinates compiles anything.
"""
online_control_length(t::Target) = 1 + chart_length(length(t.effects), length(t.shared))

"""
    frame_value_and_gradient(t, control, r) -> f, g, x, lp, gx

The sampler's log density at frame position `r` and its gradient, with the model point, the model's log density and
gradient there. `control` holds a chart or the model's own coordinates ([`online_control_length`](@ref)).
"""
function frame_value_and_gradient(t::Target, control::AbstractVector, r::AbstractVector)
    if control[1] == 0
        g = similar(r, Float64)
        lp = Float64(t.density(g, r))
        return lp, g, collect(Float64, r), lp, copy(g)
    end
    c = chart_from_vector(view(control, 2:length(control)), length(t.effects), length(t.shared))
    g = similar(r, Float64)
    f, x, lp, gx = frame_density!(g, t, c, r)
    f, g, x, lp, gx
end

