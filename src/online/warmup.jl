# The warm-up loop: NUTS in segments of a few transitions at a fixed chart, the chart refitted (once the transitions
# have grown by `refit_growth` since its last refit) on the latest draws of the chains that have arrived, a step size
# per chain; then dual averaging of the step size with the chart frozen, then the kept draws.
#
# Learning has no fixed length: the chart is learned until it has stopped improving ([`online_end`](@ref)). Its clock
# starts once more than half of the chains are in the posterior's bulk, or a smaller number of at least two has held for
# as long again as it took to form, and the loss it watches is on the new draws of those chains ([`in_bulk`](@ref));
# earlier versions waited for every chain to arrive. Then one stream of batched-nuts'
# warm-up without a budget ends warm-up chain by chain and yields the kept draws ([`pooled_stream!`](@ref)).
# `ending = :count` keeps the earlier rule, to reproduce stored runs.
#
# A chain carries its log density and gradient from transition to transition and into a new chart, and a learned
# draw's model gradient is the one its transition ended with (`model_gradient_from_frame`): the model is not evaluated
# again at the draws the chart learns from.

"""
    OnlineSettings(; chains = 16, segment = 5, ending = :evidence, flat_segments = 8, flat_tol = 0.1, cap = 4000,
                   bulk = 10.0, learn = :bulk, tolerance = 1.1, warm = 500, final = 100, draws = 500, keep = 0.5,
                   forget = 1.0, levels = 4, metric_rank = 8, window = 0, max_depth = 10, rounds_per_batch = 64,
                   ess = 400.0, rhat = 1.01, look = 50, capacity = 1000, refit_growth = 0.1)

The settings of the warm-up, with their defaults. The chart is learned in segments of
`segment` transitions per chain. With `ending = :evidence` no warm-up count is set:

- learning ends when the loss on held-out draws levels off ([`online_end`](@ref), `flat_segments`, `flat_tol`),
  shared positions and gradients are stable across chains, and every chain is in the bulk: within `bulk * sqrt(d / 2)`
  of the upper quartile of the chains' log densities ([`in_bulk`](@ref)), or learning has waited for the others as
  long again as the evidence took ([`outwaited`](@ref)). The clock starts once more than half of the chains are in
  the bulk, or once fewer, but at least two, have been there for as long again as it took their number to form;
- then one stream of batched-nuts' warm-up without a budget, which settles one step size within a factor `tolerance`,
  ends warm-up chain by chain and yields the kept draws until the median chain has `draws` of them; the chains that
  count have at least half the median number, cut to the shortest of them ([`pooled_stream!`](@ref),
  [`pooled_chains`](@ref)). The stream is looked at every `rounds_per_batch` rounds;
- a chart still improving after `cap` transitions is frozen as it is, the run is reported as not settled, and the
  stream follows as always.

`ending = :count` is the earlier rule, kept to reproduce stored runs. The first `warm - final` transitions learn the
chart, and the last `final` dual-average each chain's step size; then `draws` kept draws of every chain.

The chart learns from the draws at or above the learning edge ([`learning_edge`](@ref)): with `learn = :bulk` (the
default) the edge of the bulk, with `learn = :band` the arrival edge.

A draw is learned from while it is among the latest share `keep` of the transitions so far, with weight
`(s / now)^forget` for a draw made at transition `s`. With `ending = :evidence`, once more than half of the chains are
in the bulk, draws made before that are no longer learned from. The newest segment is held out to score the fit.
`window` counts pooled rows across all chains. Each row keeps a position and gradient in every coordinate,
a chain identifier, a transition stamp and a log density. With 0, `:count` holds the latest `keep` of the
learning part (whole segments) and `:evidence` requests 16,000. The resumable entries may reduce that default
to fit memory ([`chart_memory`](@ref)). A positive window stays fixed. Leave room for both training and
held-out draws. The separate diagnostic store uses `capacity` draws per chain.
`levels` zooms of the search for each effect's `rho`.

The chart is refitted once the transitions so far have grown by the share `refit_growth` since its last refit, and
after every segment while that share of them is less than a segment. A refit costs about what its weighted draws do,
and those grow with the transitions, so refits after every segment would cost learning time quadratic in its length;
on this schedule all of them together cost a fixed multiple of the last, and learning's own work stays linear in its
length. A segment without a refit scores the incumbent on its new draws for the evidence: the current chart, or
before the first chart the diagonal metric (`initial_diagonal`). `refit_growth = 0` refits after every segment, the
former rule.

In the resumable entries `metric_rank` bounds the number of directions on top of the diagonal
in each frame. Zero fits a diagonal alone. Metric updates use bulk rows even with `learn = :band`.

The resumable entries ([`online_entries`](@ref)) check the stream at batch boundaries every `look` kept draws of the
median chain. The standard rule requires the minimum bulk and tail effective sample sizes (ESS) across coordinates
of the counted chains to reach `ess`. The maximum rank-normalized R-hat must also fall below `rhat` for those chains,
then for all chains with at least eight kept draws. Lowering `ess` alone may save no draws. For a smoke test only,
`default_settings(t; chains = 4, ess = 40.0, rhat = 1.05)` accepts weaker agreement than the default 1.01.
Neither setting limits elapsed time. See [`online_step`](@ref) for stopping early.

The entries hold at most
`capacity` kept draws a chain for these looks (an even number, at least 16): when a chain's store is full, every chain
keeps every other stored draw, and from then on every second kept draw is stored (later every fourth, and so on). Up to
then the looks read every kept draw. `draws` is not read by the entries; this warm-up (`online_warmup`) still ends on
it.

`target` (default [`ONLINE_TARGET`](@ref), 0.8; 0.95 from [`default_settings`](@ref) for a target with a coupled
cell; strictly between 0 and 1) is the mean acceptance every step-size rule
aims at, here and in the resumable entries alike: each chain's update after a segment, the
first-step searches' one-step acceptance ([`first_step_size`](@ref)), the pooled step size of the stream
([`pooled_stream!`](@ref)) and, with `ending = :count`, the dual averaging ([`dual_step!`](@ref)).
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

window_size(s::OnlineSettings) =
    s.window > 0 ? s.window :
    s.ending === :evidence ? 16_000 : cld(floor(Int, s.keep * (s.warm - s.final)), s.segment) * s.segment * s.chains

"""
    OnlineEnd(; flat_segments = 8, flat_tol = 0.1)

The evidence that ends learning, updated once per segment by [`online_end`](@ref): the transition from which it counts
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
    online_end(E, transitions, most, n_in, loss) -> E

One segment's update of the evidence `E` ([`OnlineEnd`](@ref)): `n_in` how many chains are in the bulk after the segment
and `most` whether they are more than half ([`in_bulk`](@ref)), `loss` the chart's worst loss over the coordinates on
the new draws of the segment's chains in the bulk when a chart was taken in it (else `nothing`). The rule:

1. From the segment in which more than half of the chains are in the bulk (`in_since`), the loss is watched. Fewer, but
   at least two (a move is judged by paired chains, [`online_learning_shift`](@ref)), start it too once their number has
   not changed for as long again as it took to form: by then the others may never come. If neither holds any more,
   everything is forgotten, and a majority that forms forgets what fewer chains had gathered and starts afresh. So a run
   in which fewer never end learning runs as if they were not watched.
2. The loss watched is the median of the last `flat_segments` losses. Whenever it falls more than `flat_tol` below its
   value at the last mark, the mark moves to now.
3. Learning ends when at least `2 flat_segments` losses were seen and the time since the start has doubled since the
   last mark: no improvement beyond `flat_tol` during the later half of it. The start is `in_since`, or the last move of
   the chains if that came later: the losses before a move no longer count, so the time before it does not either. With
   the time counted from `in_since` throughout, a move late in learning would double its length.

A chain outside the bulk does not hold up this flag, but its caller does not end learning while there is one, until
it has waited for it as long again as the evidence took ([`outwaited`](@ref)): the stream's chart no longer changes,
and a chain that has not reached the bulk by then may never reach it (on `pilots`, two chains left 70 log-density
units below the others stayed there through 3.9 million gradients of the stream).
"""
function online_end(E::OnlineEnd, transitions::Integer, most::Bool, n_in::Integer, loss)
    if n_in != E.held
        E.held, E.held_since = Int(n_in), Int(transitions)
    end
    watching = most || (n_in >= 2 && transitions >= 2 * E.held_since)
    if most && !E.most                                                      # a majority has formed: it starts afresh
        E.in_since = nothing
        if E.last_move != transitions                                       # (after a move the caller already has)
            empty!(E.recent)
            E.mark = E.since = nothing
        end
    end
    E.most = most
    E.in_since = watching ? something(E.in_since, Int(transitions)) : nothing
    clean = loss !== nothing && E.in_since !== nothing && isfinite(loss)
    if E.in_since === nothing
        empty!(E.recent)
        E.mark = E.since = nothing
    elseif clean
        push!(E.recent, Float64(loss))
        if length(E.recent) >= E.flat_segments
            smooth = median(E.recent[end-E.flat_segments+1:end])
            if E.mark === nothing || smooth < (1.0 - E.flat_tol) * E.mark
                E.mark, E.since = smooth, Int(transitions)
            end
        end
    end
    E.learned = E.since !== nothing && length(E.recent) >= 2 * E.flat_segments &&
                (from = max(E.in_since, something(E.last_move, E.in_since));
                 transitions - from >= 2 * (E.since - from))
    E
end

"""
    outwaited(E, transitions) -> Bool

Whether learning has waited long enough for the chains outside the bulk ([`online_end`](@ref)'s caller): the time
since the start (`in_since`, or the chains' last move if that came later) has doubled twice since the last mark, once
for the evidence and once more for them. A chain that cannot move, or that its own small step size keeps where it is,
is then left to the stream, which counts a chain only once it has ended its warm-up in the bulk. Without the bound, one
chain of `pilots` (16 chains, 16 rounds a batch) held learning to the cap of 4,000 transitions, 50 log-density units
below the others; the stream then brought it in.
"""
outwaited(E::OnlineEnd, transitions::Integer) =
    E.since !== nothing && E.in_since !== nothing &&
    (from = max(E.in_since, something(E.last_move, E.in_since)); transitions - from >= 4 * (E.since - from))

"""
    learn_from(E, transitions, most) -> s

The first transition whose draws may still be learned from after this segment: once more than half of the chains are
in the bulk, nothing from before that (the segment from which they have been, `E.in_since` before this segment's
update, or this one); 0 while no more than half are. Evidence that fewer chains gather needs no such bound: it starts
after twice the transitions at which their number formed, and `keep = 0.5` already leaves out what came before that.
"""
learn_from(E::OnlineEnd, transitions::Integer, most::Bool) =
    most ? (E.most ? something(E.in_since, Int(transitions)) : Int(transitions)) : 0

"""
    in_bulk(lp, d, bulk = 10.0) -> (bulk mask, most)

Which chains are in the posterior's bulk: those whose current log density is within `bulk * sqrt(d / 2)` of the upper
quartile of the chains' current log densities `lp` (as `np.quantile`, [`numpy_quantile`](@ref)); and whether more than
half of the chains are. With d = 83 that is 64 nats, where a chain has arrived within 880 ([`arrival_band`](@ref)).
"""
function in_bulk(lp::AbstractVector, d::Integer, bulk::Real = 10.0)
    inside = lp .>= numpy_quantile(lp, 0.75) - bulk * sqrt(d / 2)
    inside, 2 * count(inside) > length(lp)
end

"""
    bulk_rows(use, inside, n) -> mask

The rows the stop rule watches: of a segment's new draws, in chain
order with `n` per chain, those learned from (`use`) whose chain is in the bulk (`inside`).
"""
bulk_rows(use::AbstractVector{Bool}, inside::AbstractVector{Bool}, n::Integer) = use .& repeat(inside; inner = n)

"""
    new_draw_losses(t, c, rows) -> per
    new_draw_loss(t, c, rows) -> (effects, shared)

The chart's loss on new draws: per frame coordinate, the mean over `rows` (model point and
the model's gradient) of `(g + r)^2`, with `r` the draw's frame position in chart `c` and `g` the frame density's
gradient there, from the model's gradient without evaluating the model. `new_draw_loss` gives its largest value over
the effects and over the shared values, `(NaN, NaN)` without rows.
"""
function new_draw_losses(t::Target, c::Chart, rows)
    per = zeros(length(t.names))
    n = 0
    for (x, gx) in rows
        q, P = chart_from_model(t, c, x)
        r = whiten(t, c, q)
        g = frame_gradient(t, c, chart_gradient(t, c, q, gx, P))
        per .+= (g .+ r) .^ 2
        n += 1
    end
    per ./ n
end
function new_draw_loss(t::Target, c::Chart, rows)
    isempty(rows) && return (NaN, NaN)
    per = new_draw_losses(t, c, rows)
    (maximum(per[t.effects]), maximum(per[t.shared]))
end

"""
    OnlineWindow(d, n)

The latest `n` learned draws, oldest overwritten first: model points `X` (rows), the model's gradients `GX`, the
transition each was made at `S`, its log density `LP` and its chain `C` (0 for none).
"""
mutable struct OnlineWindow
    X::Matrix{Float64}
    GX::Matrix{Float64}
    S::Vector{Float64}
    LP::Vector{Float64}
    C::Vector{Float64}
    next::Int
    filled::Int
end

OnlineWindow(d::Integer, n::Integer) = OnlineWindow(zeros(n, d), zeros(n, d), zeros(n), zeros(n), zeros(n), 0, 0)

function Base.push!(W::OnlineWindow, x::AbstractVector, gx::AbstractVector, s::Real, lp::Real, chain::Real = 0)
    n = length(W.S)
    i = W.next + 1
    W.X[i, :] .= x
    W.GX[i, :] .= gx
    W.S[i], W.LP[i], W.C[i] = s, lp, chain
    W.next = (W.next + 1) % n
    W.filled = min(n, W.filled + 1)
    W
end

"""
    learning_edge(lp, d, settings) -> edge

The log density below which a draw is not learned from, of the chains' current log densities `lp`: with
`settings.learn = :bulk` the edge of the bulk, `bulk * sqrt(d / 2)` below their upper quartile ([`in_bulk`](@ref));
with `:band` the arrival edge ([`arrival_edge`](@ref)).
"""
function learning_edge(lp::AbstractVector, d::Integer, s::OnlineSettings)
    s.learn === :band && return arrival_edge(lp, d)
    s.learn === :bulk || throw(ArgumentError("settings.learn is $(repr(s.learn)); :bulk or :band"))
    numpy_quantile(lp, 0.75) - s.bulk * sqrt(d / 2)
end

"""
    online_weights(W, now, edge, settings) -> w

A held draw's weight: `(s / now)^forget` while it is among the latest share `keep` of the `now` transitions so far
and its log density is at or above `edge` (the learning edge, [`learning_edge`](@ref)), else 0.
"""
online_weights(W::OnlineWindow, now::Real, edge::Real, s::OnlineSettings) =
    [(W.S[i] > (1.0 - s.keep) * now && W.LP[i] >= edge) ? (W.S[i] / now)^s.forget : 0.0 for i in eachindex(W.S)]

"""
    chart_sits(t, c, X) -> Bool

Whether every chain's model point (columns of `X`) maps into chart `c` and back: finite, and back within
`1e-6 (1 + max |x|)` (the test before a new chart is taken).
"""
function chart_sits(t::Target, c::Chart, X::AbstractMatrix)
    worst, top = 0.0, 0.0
    for k in axes(X, 2)
        x = view(X, :, k)
        r = model_to_frame(t, c, x)
        back = frame_to_model(t, c, r)
        (all(isfinite, r) && all(isfinite, back)) || return false
        worst = max(worst, maximum(abs.(back .- x)))
        top = max(top, maximum(abs.(x)))
    end
    worst <= 1e-6 * (1.0 + top)
end

"""
    online_control(t, chart) -> Vector

The sampler's density's runtime data: `[0; zeros]` for the model's own coordinates (`chart === nothing`), `[1; chart]`
with the chart as a vector ([`chart_vector`](@ref)) otherwise. Its length, [`online_control_length`](@ref), is fixed
for a model, so that neither a new chart nor leaving the model's own coordinates compiles anything.
"""
online_control_length(t::Target) = 1 + chart_length(length(t.effects), length(t.shared))
online_control(t::Target, ::Nothing) = zeros(online_control_length(t))
online_control(t::Target, c::Chart) = vcat(1.0, chart_vector(c))

"""
    frame_value_and_gradient(t, control, r) -> f, g, x, lp, gx

The sampler's log density at frame position `r` and its gradient, with the model point, the model's log density and
gradient there. `control` is [`online_control`](@ref) of a chart or of the model's own coordinates.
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

# A chain's state: where it is in the coordinates in use, its log density and gradient there, and its model point
# with the model's log density and gradient.
mutable struct OnlineChain
    r::Vector{Float64}
    f::Float64
    g::Vector{Float64}
    x::Vector{Float64}
    lp::Float64
    gx::Vector{Float64}
end

# Move a chain into a chart (or the model's own coordinates, `nothing`) from its model point and model gradient: no
# evaluation of the model.
function into!(ch::OnlineChain, t::Target, c::Union{Nothing,Chart})
    if c === nothing
        ch.r, ch.f, ch.g = copy(ch.x), ch.lp, copy(ch.gx)
        return ch
    end
    q, P = chart_from_model(t, c, ch.x)
    ch.r = whiten(t, c, q)
    ch.f = ch.lp + chart_log_volume(t, P)
    ch.g = frame_gradient(t, c, chart_gradient(t, c, q, ch.gx, P))
    ch
end

"""
    OnlineTransition

What the loop needs of one NUTS transition (from ReactiveKernelMethods' reactive NUTS, see the package extension):
`nuts(r, f, g, step, control, key)` returns the next position, its log density and gradient, the transition's mean
acceptance, its number of leapfrog steps (gradients) and whether it diverged. `control` is the chart as a vector, or
empty; `key` is the transition's randomness.
"""
abstract type OnlineTransition end

# Supplied by the segment transition, which can run with a non-unit inverse mass.
online_diagonal_rules(::OnlineTransition) =
    throw(ArgumentError("initial_diagonal requires segment_online_nuts with the per-effect chart"))

# Whether a candidate chart has the right dimensions, finite numbers and a positive diagonal of `L`.
function chart_valid(t::Target, c::Chart)
    J, p = length(t.effects), length(t.shared)
    length(c.d) == J && size(c.beta) == (J, p) && length(c.rho) == J &&
        length(c.m) == p && size(c.L) == (p, p) &&
        all(isfinite, c) && all(>(0.0), diag(c.L))
end

"""
    OnlineRun

The result of [`online_warmup`](@ref): the frozen sampling `chart`; `next_chart`, a chart refitted once from the
stream's kept draws at the end of an `ending = :evidence` run (falling back to `chart` if fewer than
`max(32, 2 (p + 1))` finite draws or the candidate fails [`chart_sits`](@ref); equal to `chart` for `ending = :count`);
`final_x`, every chain's final position in model coordinates (`d × C`); the chains that count (`counted`) with their
`step_size`; their kept `draws` (coordinates × draws × counted chains, model coordinates), cut to the same number; per
kept draw `steps` (leapfrog steps), `divergent`, `acceptance` and the stream's `round` in which it was completed
(draws × counted chains; 0 with `ending = :count`); every chain's number of kept draws (`kept`); the warm-up's `trace`
(one row per segment, then one for the sampler); and `counts` (gradients by kind).
"""
struct OnlineRun
    chart::Union{Nothing,Chart}
    next_chart::Union{Nothing,Chart}
    final_x::Matrix{Float64}
    counted::Vector{Int}
    step_size::Vector{Float64}
    draws::Array{Float64,3}
    steps::Matrix{Int}
    divergent::Matrix{Bool}
    acceptance::Matrix{Float64}
    round::Matrix{Int}
    kept::Vector{Int}
    trace::Vector{Dict{String,Any}}
    counts::Dict{String,Int}
end

"""
    online_warmup(t, x0, nuts, rng; settings = OnlineSettings(), chart = nothing, log_step = nothing,
                  on_segment = nothing, on_round = nothing, on_batch = nothing, on_report = nothing,
                  max_rounds = nothing, stop_rule = nothing, initial_diagonal = false) -> OnlineRun

The warm-up that learns its chart while it runs, from starting points `x0` (model coordinates, one column per chain),
then the kept draws. NUTS runs with the unit metric, in the model's coordinates and then in the chart's frame.
Unlike the resumable entries, this loop learns in segments of whole transitions, adapts no metric in the chart's frame
(`settings.metric_rank` is not read) and by default compares its first chart with no diagonal benchmark.
`nuts` is an [`OnlineTransition`](@ref); `rng` supplies every variate: an `AbstractRNG` (a
`UInt64` key per transition, standard normals for the step-size searches, in the loop's order) or
[`OnlineSeeds`](@ref) (counter-based, one seed per chain, as the resumable entries draw them).

By default this loop starts with unit inverse mass. For a diagonal one until the first chart, pass
`initial_diagonal = true` with `ending = :evidence` and the per-effect [`segment_online_nuts`](@ref)
transition with [`OnlineSeeds`](@ref). This fits an inverse mass from the starts and their gradients, refreshes it and searches
all step sizes at barriers with at least two usable rows until a full fit is possible, and requires
the first chart to match or improve on the diagonal's held-out loss. The chart and final refit then
need 32 training rows, using the entries' regularized fit below the usual threshold. `on_report`
also receives `uncharted_centre`, `uncharted_var` and `uncharted_rows`.

When a carried `chart` is supplied (for example a previous run's `next_chart`), it is checked for finite entries, a
positive diagonal of `L`, round-trip [`chart_sits`](@ref) on `x0`, and finite mapped frame states `(r, f, g)` for every
chain. If all checks pass, the learning loop is skipped and the run enters the frozen-chart stream directly (`ended =
"carried"`, `learned_at = 0`), starting from `log_step` (a per-chain vector, a shared scalar, or `nothing` / `NaN` for
any chain whose step size should be searched in the carried frame). If any check fails, the run falls back cleanly to a
cold start from the model's own coordinates.

`on_segment(state)` is called after each refit with the weights used to train its candidate.
`on_round` is called after every warm-up round of the stream and `on_batch` after every batch it yields
([`pooled_stream!`](@ref)), and `on_report` after every learning segment with all of the loop's state (the report points
of the resumable entries, [`online_entries`](@ref)), including the reference block (`learning_reference`) for the
stability check. `max_rounds` bounds the stream for checks.
`stop_rule(kept, round, model_point)`, for checks, ends the stream in place of `draws` ([`pooled_stream!`](@ref)), with
`model_point` mapping a kept draw's frame position to model coordinates: how a check ends it where the resumable
entries end it, on the evidence. `barrier = true` ends warm-up in the stream only at the ends of its batches
([`pooled_stream!`](@ref)), the rule for chains stepped in groups between barriers.

After each segment of `segment` transitions of every chain:

1. each new draw's model point, log density and gradient come from the state its transition ended in;
2. a chain has arrived when its log density is no more than `50 + 10 d` below the upper quartile of the chains'
   current log densities ([`arrival_edge`](@ref)). A chain is in the bulk within `bulk * sqrt(d / 2)` of that
   quartile ([`in_bulk`](@ref)): learning's clock and the loss it watches go by the chains in the bulk. Only draws at
   or above the learning edge are learned from and watched ([`learning_edge`](@ref): the bulk's edge with
   `learn = :bulk`, the arrival edge with `:band`). Every finite draw is held in the window and the edge of the
   segment in which it is weighed decides;
3. a draw is learned from while it is among the latest share `keep` of the transitions so far, with weight
   `(s / now)^forget` ([`online_weights`](@ref));
4. once at least `max(32, 2 (p + 1))` training draws have weight, the chart is refitted ([`refit_chart`](@ref)) when
   a refit is due (`refit_growth`, `online_refit_due`); otherwise the incumbent is scored on the watched draws.
   Every chain in the bulk must map into the candidate and back ([`chart_sits`](@ref)). Any other that does not goes on
   in the model's own coordinates, and joins at the end of the first segment or batch at which its point sits in the
   chart; outside it, it keeps no draws and does not count. With `ending = :evidence` the newest
   segment is excluded from training and the candidate must score a finite loss on its watched draws, at most
   the current chart's loss if that is finite. The selected chart supplies the loss even if the current chart wins.
   The trace's `window_used` includes the eligible held-out rows.
5. every chain searches again ([`first_step_size`](@ref)) when the first chart is taken. Otherwise only chains
   that have yet to arrive search again. Before the first chart and to start a search, use [`gain_step`](@ref).
   After a segment run in a chart, each chain between searches updates its own step as in the stream, once with
   its mean acceptance over the segment ([`implied_inverse_step`](@ref), [`POOLED_OWN_GAIN`](@ref)). No chain
   contributes to the pool during learning.

The first segments run in the model's own coordinates. With `ending = :evidence`, movement in shared positions or
gradients relative to a reference segment resets the loss history. Learning ends when [`online_end`](@ref) detects
a plateau on a scored, stable segment (at least two paired chains for shared coordinates), or at the cap
(`ended = "cap"`). With `ending = :count` learning ends after `warm - final` transitions. Then, with the chart frozen:

- `ending = :evidence`: one stream of batched-nuts' warm-up without a budget from every chain's state and step size
  ([`pooled_stream!`](@ref)) ends warm-up chain by chain and yields the kept draws, until the median chain has `draws`
  of them; the chains that count are those with at least half the median number, cut to the shortest of them
  ([`pooled_chains`](@ref)). The warm-up's gradients are the chart's, then `C` for the
  stream's first evaluation and `C` for each of its rounds until the first chains' warm-up ended (`pool_round`); the
  rounds after are the kept draws' (`counts["kept_nuts"]`), those of chains still warming up included.
- `ending = :count`: dual averaging of each chain's step size over the last `final` transitions
  ([`DualAveraging`](@ref)), then `draws` kept draws of every chain.
"""
function online_warmup(t::Target, x0::AbstractMatrix, nuts::OnlineTransition, rng;
                       settings::OnlineSettings = OnlineSettings(),
                       chart::Union{Nothing,Chart} = nothing,
                       log_step::Union{Nothing,Real,AbstractVector{<:Real}} = nothing,
                       on_segment = nothing, on_round = nothing,
                       on_batch = nothing, on_report = nothing, max_rounds = nothing, stop_rule = nothing,
                       barrier::Bool = false, initial_diagonal::Bool = false)
    s = settings
    d, C = size(x0)
    C == s.chains || throw(ArgumentError("x0 has $C columns; settings.chains is $(s.chains)"))
    target = online_target(s.target)
    if log_step isa AbstractVector && length(log_step) != C
        throw(ArgumentError("log_step has length $(length(log_step)); settings.chains is $(s.chains)"))
    end
    p = length(t.shared)
    initial_diagonal && s.ending !== :evidence &&
        throw(ArgumentError("initial_diagonal requires ending = :evidence"))
    initial_diagonal && !(rng isa OnlineSeeds) &&
        throw(ArgumentError("initial_diagonal requires OnlineSeeds for the segment transition"))
    rules = initial_diagonal ? online_diagonal_rules(nuts) : nothing
    inverse_mass = ones(d)
    transition = initial_diagonal ? ((args...) -> nuts(args...; inverse_mass)) : nuts
    usual_rows = max(32, 2 * (p + 1))
    min_rows = initial_diagonal ? rules.min_rows : usual_rows
    # Regularize only when the old threshold would have ruled out a fit.
    # Otherwise keep the plain loop's independent refit arithmetic.
    small_fit = Ref{Any}(nothing)
    function fit_window(window, weights, previous)
        if initial_diagonal && count(>(0), weights) < usual_rows
            if small_fit[] === nothing
                small_fit[] = online_methods(t; rows = window_size(s), levels = s.levels)
            end
            return online_refit(small_fit[], window.X, window.GX, weights, previous)
        end
        refit_chart(t, window.X, window.GX, weights, previous; levels = s.levels)
    end
    carried_chart = chart
    carried_log_step = log_step
    chart = nothing
    old = Chart(t)
    control() = online_control(t, chart)
    # A chain whose point a chart taken by the others does not hold goes on outside it: in the model's own coordinates,
    # on the diagonal fitted there (`model_mass`), until its point sits in the chart (`join!`).
    in_chart = trues(C)
    model_control, model_mass = online_control(t, nothing), ones(d)
    model_transition = initial_diagonal ? ((args...) -> nuts(args...; inverse_mass = model_mass)) : nuts
    counts = Dict("nuts" => 0, "first_step" => 0, "model_evaluations" => 0, "divergent" => 0)
    trace = Dict{String,Any}[]

    chains = OnlineChain[]
    for c in 1:C
        f, g, x, lp, gx = frame_value_and_gradient(t, online_control(t, nothing), x0[:, c])
        counts["model_evaluations"] += 1
        push!(chains, OnlineChain(collect(Float64, x0[:, c]), f, g, x, lp, gx))
    end
    diagonal = initial_diagonal ? rules.start(x0, [ch.lp for ch in chains], stack(ch -> ch.gx, chains)) : nothing
    function move(c, step)                                                  # chain `c`'s next transition
        ch = chains[c]
        in_chart[c] ? transition(ch.r, ch.f, ch.g, step, control(), draw_key!(rng, c)) :
                      model_transition(ch.r, ch.f, ch.g, step, model_control, draw_key!(rng, c))
    end
    function join!()                                                        # returns which chains joined
        joined = falses(C)
        chart === nothing && return joined
        for (c, ch) in enumerate(chains)
            if !in_chart[c] && chart_sits(t, chart, reshape(ch.r, d, 1))
                ch.x, ch.lp, ch.gx = copy(ch.r), ch.f, copy(ch.g)
                into!(ch, t, chart)
                in_chart[c] = joined[c] = true
            end
        end
        joined
    end
    vg(r, c) = online_value_and_gradient(nuts, t, in_chart[c] ? control() : model_control, r)
    function search!(log_step, todo)
        R = reduce(hcat, [ch.r for ch in chains])
        masses = stack(c -> in_chart[c] ? inverse_mass : model_mass, 1:C)
        steps, used = first_step_size(vg, R, masses, draw_normals!(rng, nuts, d, todo), exp.(log_step); todo,
                                      target)
        counts["first_step"] += used
        log.(steps)
    end

    evidence = s.ending === :evidence
    evidence || s.ending === :count || throw(ArgumentError("settings.ending is $(repr(s.ending)); :evidence or :count"))
    s.learn in (:bulk, :band) || throw(ArgumentError("settings.learn is $(repr(s.learn)); :bulk or :band"))
    carried = false
    if carried_chart !== nothing && chart_valid(t, carried_chart)
        # as at a refit: the chains in the bulk must all sit in it, any other that does not starts outside it
        start_lp = [isfinite(ch.lp) ? ch.lp : -Inf for ch in chains]
        inside = isfinite.(start_lp) .& first(in_bulk(start_lp, d, s.bulk))
        sitting = [all(isfinite, ch.x) && isfinite(ch.lp) && all(isfinite, ch.gx) &&
                   chart_sits(t, carried_chart, reshape(ch.x, d, 1)) for ch in chains]
        mapped = [sitting[c] ? into!(deepcopy(ch), t, carried_chart) : ch for (c, ch) in enumerate(chains)]
        sitting .&= [all(isfinite, ch.r) && isfinite(ch.f) && all(isfinite, ch.g) for ch in mapped]
        if any(inside) && all(sitting[inside])
            chart = copy(carried_chart)
            for c in findall(sitting)
                chains[c] = mapped[c]
            end
            in_chart .= sitting
            carried = true
        end
    end

    W = OnlineWindow(d, window_size(s))
    lp_now = fill(-Inf, C)
    learn_until = s.warm - s.final
    E = OnlineEnd(; s.flat_segments, s.flat_tol)
    learning_reference = evidence ? zeros(C, 4 * p + 1) : nothing
    refit_at = 0.0                                                          # the transitions at the last refit
    capped = false
    transitions = segments = 0
    if carried
        E.learned = true
        log_step = carried_log_step === nothing ? fill(NaN, C) :
                   carried_log_step isa Real ? fill(Float64(carried_log_step), C) :
                   collect(Float64, carried_log_step)
        log_step[.!in_chart] .= NaN                                         # it was for the chart: search
        bad = [!(isfinite(l) && isfinite(exp(l)) && exp(l) > 0.0) for l in log_step]
        if any(bad)
            log_step[bad] .= log(8.0 * d^-0.25)
            log_step = search!(log_step, bad)
        end
    else
        initial_diagonal && (copyto!(inverse_mass, diagonal[2]); copyto!(model_mass, diagonal[2]))
        log_step = search!(fill(log(8.0 * d^-0.25), C), trues(C))
    end
    while !carried && (evidence ? !(E.learned || capped) : transitions < learn_until)
        n = evidence ? s.segment : min(s.segment, learn_until - transitions)
        acceptance = zeros(C)
        steps_taken = zeros(Int, C)
        divergent = 0
        new_rows = Tuple{Vector{Float64},Vector{Float64},Float64}[]          # chain by chain
        for (c, ch) in enumerate(chains)
            for k in 1:n
                r, f, g, acc, nsteps, div = move(c, exp(log_step[c]))
                counts["nuts"] += nsteps
                steps_taken[c] += nsteps
                divergent += div
                acceptance[c] += isfinite(acc) ? acc : 0.0
                ch.r, ch.f, ch.g = r, f, g
                if chart === nothing || !in_chart[c]
                    ch.x, ch.lp, ch.gx = copy(r), f, copy(g)
                else
                    ch.x, ch.gx = model_gradient_from_frame(t, chart, r, g)
                    ch.lp = f - chart_log_volume(t, chart_parts(t, chart, ch.x))
                end
                push!(new_rows, (copy(ch.x), copy(ch.gx), ch.lp))
            end
        end
        counts["divergent"] += divergent
        acceptance ./= n
        transitions += n
        segments += 1
        for (c, ch) in enumerate(chains)
            isfinite(ch.lp) && all(isfinite, ch.x) && (lp_now[c] = ch.lp)
        end
        edge = arrival_edge(lp_now, d)
        learn_edge = learning_edge(lp_now, d, s)
        arrived = lp_now .>= edge
        inside, most = in_bulk(lp_now, d, s.bulk)
        use = falses(length(new_rows))                                      # the rows learned from
        for (i, (x, gx, lp)) in enumerate(new_rows)
            if all(isfinite, x) && isfinite(lp) && all(isfinite, gx)
                push!(W, x, gx, transitions, lp, div(i - 1, n) + 1)     # `new_rows` holds n rows a chain
                use[i] = lp >= learn_edge
            end
        end
        mask = bulk_rows(use, inside, n)
        watched = new_rows[mask]                                           # the rows the stop rule watches
        w = online_weights(W, transitions, learn_edge, s)
        if evidence                                                         # nothing from before most chains were in the bulk
            first_in = learn_from(E, transitions, most)
            w[W.S .< first_in] .= 0.0
        end
        row = Dict{String,Any}("transition" => transitions, "step_size_median" => exp(median(log_step)),
                               "step_size_min" => exp(minimum(log_step)), "step_size_max" => exp(maximum(log_step)),
                               "acceptance" => mean(acceptance), "steps_per_transition" => sum(steps_taken) / (n * C),
                               "divergent" => divergent, "nuts" => counts["nuts"], "chains_arrived" => count(arrived),
                               "chains_in_bulk" => count(inside), "rows_watched" => length(watched),
                               "window" => W.filled, "window_used" => count(>(0), w),
                               "log_density_best" => maximum(lp_now), "log_density_worst" => minimum(lp_now),
                               "edge" => edge)
        # window_used counts eligible rows. Only the older rows train an evidence-based candidate.
        train_w = evidence ? online_training_weights(w, W.S, transitions) : w
        found_anew = scored = false
        was_in = copy(in_chart)
        can_fit = count(>(0), train_w) >= min_rows
        due = online_refit_due(Float64(transitions), refit_at, s.refit_growth)
        if can_fit && !due && evidence && (chart !== nothing || initial_diagonal)
            # no refit due: the incumbent, the chart or before it the diagonal, scored on the new draws
            current = chart !== nothing ? new_draw_loss(t, chart, watched) :
                rules.loss(stack(first, new_rows; dims = 1), stack(r -> r[2], new_rows; dims = 1),
                           mask, diagonal[1], diagonal[2], t.effects, t.shared)
            _, scored, effect, population = online_select_chart(NaN, NaN, current...)
            if scored
                row["new_effect_loss_max"], row["new_population_loss_max"] = effect, population
            end
        elseif can_fit && due
            refit_at = Float64(transitions)
            previous = chart === nothing ? old : chart
            new_chart, info = fit_window(W, train_w, previous)
            # the chains in the bulk must all sit in it; one outside the bulk keeps no chart from the others
            sitting = [chart_sits(t, new_chart, reshape(ch.x, d, 1)) for ch in chains]
            taken = any(inside) && all(sitting[inside])
            if taken
                candidate = new_draw_loss(t, new_chart, watched)
                if evidence
                    current = if chart !== nothing
                        new_draw_loss(t, chart, watched)
                    elseif initial_diagonal
                        rules.loss(stack(first, new_rows; dims = 1), stack(r -> r[2], new_rows; dims = 1),
                                   mask, diagonal[1], diagonal[2], t.effects, t.shared)
                    else
                        (NaN, NaN)
                    end
                    taken, scored, effect, population = online_select_chart(candidate..., current...)
                else
                    scored = true
                    effect, population = candidate
                end
                if scored
                    row["new_effect_loss_max"], row["new_population_loss_max"] = effect, population
                end
            end
            row["effect_loss_max"] = maximum(info.effect_loss)
            row["effect_loss_median"] = median(info.effect_loss)
            row["population_loss_max"] = maximum(info.pop_loss)
            row["effects_kept"] = info.effects_kept
            row["gaussian_kept"] = info.gaussian_kept
            row["rho_min"], row["rho_max"] = extrema(new_chart.rho)
            row["chart_taken"] = taken
            if taken
                found_anew = chart === nothing
                found_anew && fill!(inverse_mass, 1.0)
                chart = new_chart
                for (c, ch) in enumerate(chains)
                    into!(ch, t, sitting[c] ? chart : nothing)
                end
                in_chart .= sitting
            end
            on_segment === nothing || on_segment((; segment = segments, transitions, window = W, weights = train_w, edge,
                                                  learn_edge, arrived, inside, most, previous, refit = new_chart, info,
                                                  taken, chart, chains, in_chart))
        end
        join!()
        joined = in_chart .& .!was_in
        row["chains_in_chart"] = count(in_chart)
        seed = gain_step.(log_step, acceptance, target)
        refit_diagonal = initial_diagonal && chart === nothing && !can_fit && row["window_used"] >= 2
        if refit_diagonal
            centre, variance = rules.fit(W.X, W.GX, w)
            diagonal = (centre, variance, row["window_used"])
            copyto!(inverse_mass, variance)
            copyto!(model_mass, variance)
        end
        again = (found_anew || refit_diagonal) ? trues(C) : .!arrived .| joined
        log_step = chart === nothing || found_anew ? seed :
            online_chart_steps(log_step, seed, again, acceptance, target, POOLED_STEP_GROWTH, POOLED_OWN_GAIN, log(1e-290))
        any(again) && (log_step = search!(log_step, again))
        row["step_sizes_searched"] = count(again)
        if evidence
            loss = scored ? max(row["new_effect_loss_max"], row["new_population_loss_max"]) : nothing
            moments = online_learning_moments(stack(first, new_rows; dims = 1), stack(r -> r[2], new_rows; dims = 1),
                                              mask, t.shared, n, C)
            shifted, tested = online_learning_shift(learning_reference, moments)
            if shifted
                learning_reference = moments
                E.last_move = transitions
                empty!(E.recent)
                E.mark = loss
                E.since = scored ? transitions : nothing
            end
            online_end(E, transitions, most, count(inside), tested ? loss : nothing)
            # no chain left outside the bulk, until learning has waited for it as long again as the evidence took
            E.learned &= tested && !shifted && scored && (all(inside) || outwaited(E, transitions))
            capped = transitions >= s.cap
            row["learn_from"], row["most_in_since"], row["losses_since_clean"] = first_in, E.in_since, length(E.recent)
            row["loss_mark"], row["loss_mark_at"], row["learned"] = E.mark, E.since, E.learned
        end
        push!(trace, row)
        if on_report !== nothing
            report = (; segment = segments, transitions, chains, in_chart, log_step, chart, window = W, lp_now,
                       evidence = E, learning_reference, refit_at, capped, counts, row)
            if initial_diagonal
                report = merge(report, (; uncharted_centre = diagonal[1], uncharted_var = diagonal[2],
                                          uncharted_rows = diagonal[3]))
            end
            on_report(report)
        end
    end
    learned_at = transitions
    ended = carried ? "carried" : !evidence ? "count" : E.learned ? "evidence" : "cap"
    model_point(r) = chart === nothing ? copy(r) : frame_to_model(t, chart, r)

    # the rest of warm-up, the chart frozen. Without a count: one stream of batched-nuts' warm-up without a budget,
    # which ends warm-up chain by chain and yields the kept draws (pooled.jl), at the cap too. With `ending = :count`:
    # dual averaging of each chain's step size over the remaining transitions, then the kept draws of every chain.
    step = exp.(log_step)
    if evidence
        rule = stop_rule === nothing ? nothing : (kept, round) -> stop_rule(kept, round, model_point)
        S = pooled_stream!(chains, step, control, transition, rng, counts; draws = rule === nothing ? s.draws : nothing,
                           stop_rule = rule, s.tolerance, target, s.rounds_per_batch, max_rounds,
                           bulk_band = s.bulk * sqrt(d / 2), on_round, on_batch, barrier,
                           outside = (; in_chart, move, join!, search!))
        S.stopped === :rounds && error(stop_rule === nothing ?
            "the stream was stopped after $(S.rounds) rounds (max_rounds), before the median chain had $(s.draws) kept draws" :
            "the stream was stopped after $(S.rounds) rounds (max_rounds), before stop_rule ended it")
        pool_round = minimum(r for r in S.ended_round if r > 0)        # the round in which the first chains' warm-up ended
        firsts = findall(==(pool_round), S.ended_round)
        transitions += maximum(S.P.completed[firsts])
        counts["nuts"] += C + C * pool_round
        counts["kept_nuts"] = C * (S.rounds - pool_round)
        kept = length.(S.kept)
        keep, n = pooled_chains(kept)
        (any(keep) && n >= 8) || error("the stream ended with $kept kept draws a chain: nothing to report")
        counted = findall(keep)
        draws = zeros(d, n, length(counted))
        steps, divergent, acceptance, completed = zeros(Int, n, length(counted)), falses(n, length(counted)),
                                                  zeros(n, length(counted)), zeros(Int, n, length(counted))
        for (j, c) in enumerate(counted), k in 1:n
            q = S.kept[c][k]
            draws[:, k, j] .= model_point(q.r)
            steps[k, j], divergent[k, j], acceptance[k, j], completed[k, j] = q.steps, q.divergent, q.acceptance, q.round
        end
        final_x = reduce(hcat, [in_chart[c] ? model_point(ch.r) : copy(ch.r) for (c, ch) in enumerate(chains)])
        Wk = OnlineWindow(d, window_size(s))
        all_kept = [(q.round, c, q) for c in 1:C for q in S.kept[c]]
        sort!(all_kept; by = item -> (item[1], item[2]))
        for (_, c, q) in all_kept
            if chart === nothing
                x, gx, lp = q.r, q.g, q.f
            else
                x, gx = model_gradient_from_frame(t, chart, q.r, q.g)
                lp = q.f - chart_log_volume(t, chart_parts(t, chart, x))
            end
            if all(isfinite, x) && isfinite(lp) && all(isfinite, gx)
                push!(Wk, x, gx, 1.0, lp, c)
            end
        end
        kw = Float64.(Wk.S .> 0)
        if count(>(0), kw) >= min_rows
            previous = chart === nothing ? old : chart
            cand, _ = fit_window(Wk, kw, previous)
            next_chart = all(c -> chart_sits(t, cand, final_x[:, [c]]), findall(in_chart)) ? cand : chart
        else
            next_chart = chart
        end
        step_size = S.step[counted]
        push!(trace, Dict{String,Any}("transition" => transitions, "phase" => "sampler", "ended" => ended,
                                      "learned_at" => learned_at, "most_in_since" => E.in_since,
                                      "sampler_transitions_min" => minimum(S.P.completed[firsts]),
                                      "sampler_transitions_max" => maximum(S.P.completed[firsts]),
                                      "rounds" => S.rounds, "pool_round" => pool_round,
                                      "chains_sampling" => count(>(0), S.ended_round), "chains_in_chart" => count(in_chart),
                                      "chains_counted" => length(counted),
                                      "draws_used" => n, "kept_draws" => kept, "ended_round" => S.ended_round,
                                      "transitions_per_chain" => S.P.completed, "step_size" => exp(S.P.log_step),
                                      "sampler_error" => S.P.error, "sampler_change" => S.P.change, "nuts" => counts["nuts"]))
    else
        duals = [DualAveraging(exp(log_step[c])) for c in 1:C]
        tuning = carried ? s.final : s.warm - transitions
        for (c, ch) in enumerate(chains), k in 1:tuning
            r, f, g, acc, nsteps, div = move(c, step[c])
            counts["nuts"] += nsteps
            counts["divergent"] += div
            ch.r, ch.f, ch.g = r, f, g
            step[c] = dual_step!(duals[c], isfinite(acc) ? acc : 0.0; target)
        end
        step = final_step.(duals)
        transitions += tuning
        push!(trace, Dict{String,Any}("transition" => transitions, "phase" => "step size", "ended" => ended,
                                      "learned_at" => learned_at, "step_size_median" => median(step),
                                      "step_size_min" => minimum(step), "step_size_max" => maximum(step),
                                      "chains_in_chart" => count(in_chart), "nuts" => counts["nuts"]))
        counted, n = findall(in_chart), s.draws                             # a chain outside the chart does not count
        K = length(counted)
        draws = zeros(d, n, K)
        steps, divergent, acceptance, completed = zeros(Int, n, K), falses(n, K), zeros(n, K), zeros(Int, n, K)
        for (j, c) in enumerate(counted), k in 1:n
            ch = chains[c]
            r, f, g, acc, nsteps, div = move(c, step[c])
            ch.r, ch.f, ch.g = r, f, g
            draws[:, k, j] .= model_point(r)
            steps[k, j], divergent[k, j], acceptance[k, j] = nsteps, div, acc
        end
        final_x = reduce(hcat, [in_chart[c] ? model_point(ch.r) : copy(ch.r) for (c, ch) in enumerate(chains)])
        next_chart = chart
        counts["kept_nuts"] = sum(steps)
        kept, step_size = [in_chart[c] ? n : 0 for c in 1:C], step[counted]
    end
    OnlineRun(chart, next_chart, final_x, counted, step_size, draws, steps, Matrix{Bool}(divergent), acceptance, completed, kept, trace, counts)
end
