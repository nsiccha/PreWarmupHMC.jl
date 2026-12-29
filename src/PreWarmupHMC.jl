"""
PreWarmupHMC finds a starting point for the initializer of a hierarchical model without any posterior draws.

Many optimizer lanes (L-BFGS, memory 7) start from different points and advance together, one step per lane and
round. They move in coordinates in which every effect is measured from where its prior and a Gaussian stand-in for
the data put it together, in units of how tightly the two hold it. The stand-ins are solved again before every round
from all lanes' stored points and gradients. Only first derivatives of the log density are used, and nothing is
stored or solved in the square of the full dimension.

A model enters as a ReactiveKernelsPPL model with its cells: see [`Target`](@ref). The lanes are [`lanes`](@ref).
"""
module PreWarmupHMC

using LinearAlgebra
using Statistics: mean, median, std, cov
using ADTypes: AutoEnzyme
import DifferentiationInterface   # loads ReactiveKernelsPPL's gradient preparation together with Enzyme
import Enzyme
import LineSearches
import ReactiveKernelsPPL
import ReactiveKernels
using Preferences: @load_preference

export Target, StandIns, LaneEnds, lanes, ended

# Whether the extension with ReactiveKernelMethods compiles the resumable entries for small models while its package
# image is built (ext/precompile_workload.jl), so a process does not compile that code again before its first draw.
# Off by default: the image then takes about half an hour and 15 GB to build instead of two minutes, again whenever
# PreWarmupHMC or a dependency changes. An environment that runs many fits turns it on with
# `[PreWarmupHMC] precompile_workload = true` in its LocalPreferences.toml (or `Preferences.set_preferences!(PreWarmupHMC,
# "precompile_workload" => true)`). Read here, in the package, because the preferences of an extension cannot be set:
# changing this one rebuilds the package and its extensions.
const PRECOMPILE_WORKLOAD = @load_preference("precompile_workload", false)::Bool

include("target.jl")
include("coordinates.jl")
include("standins.jl")
include("direction.jl")
include("lanes.jl")

# The warm-up that learns its chart while it runs: in files of their own, so that it can move.
include("online/chart.jl")
include("online/refit.jl")
include("online/stepsize.jl")
include("online/pooled.jl")
include("online/learning.jl")
include("online/warmup.jl")

"""
    reactive_lane_step(target; metric = :blocks)

The lane step ([`step!`](@ref) with its defaults) as a ReactiveKernelMethods method, prepared for `target`: the step
in the lane coordinates of the recipe's stand-ins. It exists once ReactiveKernelMethods and ReactiveKernels are
loaded. Take a step with [`reactive_step`](@ref).
"""
function reactive_lane_step end

"""
    reactive_lbfgs_step(value_and_gradient, d)

The same step as a ReactiveKernelMethods method in the coordinates of a function of `d` coordinates, without
stand-ins: `value_and_gradient(q)` returns the log density at `q` and its gradient. Everything in this method but
that function is written so that it can be emitted. It exists once ReactiveKernelMethods and ReactiveKernels are
loaded. Take a step with [`reactive_step`](@ref).
"""
function reactive_lbfgs_step end

"""
    reactive_step(method, X, GX, LP, count, standins)
    reactive_step(method, X, GX, LP, count)

One step of a lane with the method of [`reactive_lane_step`](@ref) (with the stand-ins) or of
[`reactive_lbfgs_step`](@ref) (without). The lane's stored points are the last `count` columns of `X` (newest
last; model coordinates for a method with stand-ins), with their gradients in `GX` and their log densities in
`LP`; the columns before them repeat the oldest stored point. Returns the three arrays and `count` after the step,
the lane's `status` (`:moving` when it goes on), the `gradients` of the model it took, the step length `alpha`,
which `direction` it went along (1: L-BFGS, 2: the gradient after a failed search), whether it `forgot` its stored
points, and what the last `search` did (`halvings` is -1 when the step was not halved).
"""
function reactive_step end

"""
    segment_online_nuts(t; max_depth = 10, rule = :dynamichmc, family = default_family(t))

ReactiveKernelMethods' NUTS segment (`nuts_segment_method`, one transition a call, the step size fixed) on the frame
density of the warm-up that learns its chart (of the chart family `family`, a [`ChartFamily`](@ref);
[`default_family`](@ref) by default), prepared natively for `t`, with counter-based variates
(`nuts_variates`, one seed per chain): every draw of a chain is a numbered transition of its seed, so the same numbers
come out however a run is cut into calls. These are the transitions and variates of the resumable entries ([`online_entries`](@ref)). It exists once ReactiveKernelMethods and
ReactiveKernels are loaded.
"""
function segment_online_nuts end

"""
    chart_memory(built, plan; cells, noise_log_scale = nothing, chains, ...)
    chart_memory(t::Target; chains, settings = default_settings(t; chains), family = default_family(t),
                 max_depth = settings.max_depth, rows = nothing, groups = false,
                 memory_limit_bytes = nothing, saved_rows = 0, refit_tasks = 1)

Estimate the sampler arrays for [`online_entries`](@ref) without building them. Load ReactiveKernelMethods.
The model form validates its layout and queries without preparing derivatives. To reuse that work,
build [`Target`](@ref) with its default `prepare = false` and pass it to both sizing and sampling.
For chart completion pass the number of RNGs as `chains`, `groups = min(chains, Threads.nthreads()) > 1`
and, for a saved fit, `saved_rows = size(D, 2)`. The estimate covers the entry buffers, per-chain pins,
diagnostic store, window, reports, refits and group workspaces. It excludes the model, compilation,
first-stage work, GC overhead and accumulated result draws. Actual resident memory varies.

The default budget is half the available memory, also respecting a job allowance when supplied. Available is what
no program holds: unused memory and cached files (MemAvailable on Linux), on macOS also purgeable memory.
`memory_limit_bytes` sets an explicit sampler budget in bytes. Inspect `fits`, `rows`, `estimated_bytes`
and `memory_limit_bytes`. The estimate is `fixed_bytes + rows * bytes_per_row`. Its breakdown is
`chart_bytes`, `store_bytes`, `workspace_bytes`, `window_bytes` and `refit_bytes`. Read `dominant` for the
largest component, `candidate_count` for the offered slots, `declared_width` for the largest declared count,
`active_width` for the most terms read per cell and `levels` for the dependency depth. `minimum_bytes`
prices `minimum_rows`. On refusal, `alternative` gives a checked new window with its cost if one fits,
otherwise `nothing`.

With `settings.window == 0` and no `rows`, the resumable entries take the largest feasible window up to
16,000 pooled draws. `minimum_rows` reserves the family's `min_rows` usable training draws plus a held-out
segment of up to `2 * settings.segment * chains` draws, and holds all supplied draws. Filtering can leave
fewer usable rows. `feasible_rows` is the maximum that the budget allows. Explicit `rows` or a positive
`settings.window` stays exact, even for a short scoring window. No sampler setting changes on resume, and a
`checkpoint_dir` run resumed without `memory_limit_bytes` is not refused by the default budget.
"""
function chart_memory end

"""
    online_entries(t; chains, settings = default_settings(t; chains), max_depth = settings.max_depth,
                   rows = nothing, memory_limit_bytes = nothing, family = default_family(t), nuts = nothing, bindings = nothing,
                   data = NamedTuple(), layout = nothing, prepare = true, groups = false, refit_tasks = 1)
    online_entries(model; chains, settings = default_settings(model; chains), max_depth = settings.max_depth,
                   rows = nothing, memory_limit_bytes = nothing, family = default_family(model), bindings = nothing,
                   data = get(model, :data, NamedTuple()), prepare = true, groups = false, refit_tasks = 1)

The warm-up that learns its chart and its kept draws as resumable ReactiveKernelMethods
entries over all chains: `start` (cold start from the chains' starting points to the first state), `carried` (carried
start from warm positions, a previous chart vector `control` and per-chain `log_step`, validating and entering the
stream directly or falling back to cold learning), and `step` (from a state to the next report point: a batch of
`settings.rounds_per_batch` rounds, in learning as in the stream). No number of transitions or draws is preset: learning ends on its evidence
(`settings.cap` ends learning that the evidence has not ended; then `learned` stays false), and the stream ends once
the smallest bulk ESS and the smallest tail ESS over every coordinate of the chains that count reach `settings.ess`
and the largest rank-normalized R-hat is below `settings.rhat` both for those chains and for all chains with at
least eight kept draws. Checks occur at batch boundaries after each `settings.look` kept draws of the median chain.
Either R-hat test can keep the stream running after both ESS targets pass. A counted chain in a region of negligible
posterior mass is left out of both ([`online_step`](@ref)). The looks read at most
`settings.capacity` kept draws a chain, thinned evenly once a chain has more ([`OnlineSettings`](@ref)).

The chart learned is of the chart family `family` (a [`ChartFamily`](@ref)). By default it is
[`default_family`](@ref)'s: the few-directions chart ([`FewChartFamily`](@ref)) when a cell is coupled (`coupled =
true` in [`Target`](@ref)'s `cells`), also used with zero effect directions for wide shared blocks or declared
centre features without coupling. Other targets use [`EffectChartFamily`](@ref). The default
`settings` are [`default_settings`](@ref)'s, whose target acceptance is 0.95 when a cell is coupled and 0.8
otherwise: the few-directions chart needs the smaller steps in a Gaussian process's tail.
The entries hold it only as its control, a vector of the family's fixed length, and read it only through the family's
bindings, so they are the same for every family.

`data::NamedTuple` is an opaque runtime model-data record threaded into `start`, `carried`, and `step`, carried in the
record every chart binding takes (`online_frame_control(control, effects, shared, form, data)`), and forwarded to the
model kernels (`density`, `prior`, `pullback`, `prior_rows`, `pullback_rows`); its type (never its values or lengths)
fixes the emitted C++/WASM ABI, so one compiled module serves any dataset of the same model. The natively prepared
entries take it the same way: they are prepared with `data` declared the same for every call of a run
(ReactiveKernelMethods 0.1.55), so entries prepared on one dataset run another dataset's `data` of the same type, also
one of other array lengths, without a new preparation; its `effects`, `shared` and `form` must be the exemplar's (for
another dimension or other cells, use the emitted module and `entry_inputs`). Use `prepare = false` for emit-only
C++/WASM builds to skip native `prepare_julia`.

With a native target `t` and `bindings = nothing`, the result caches the supporting functions on first use.
Pass `refit_tasks > 1` (default `1`) to split a native effects chart's refit into blocks of effects.
For a few-directions chart with automatic candidates and more than 16 centre columns, this also sets the maximum
number of Julia tasks for scoring cells and fitting effect regressions. Model queries stay on the calling task.
Keep `1` when chains or concurrent fits already use the threads.
[`draws_chart`](@ref) prepares the refit. The diagonal option and [`frame_draws`](@ref) also prepare the map and its validity check. Both
skip sampler setup. You can then sample with the same entries. A start needs the model density. The first step,
first use of `entries.groups` with `groups = true` or explicit read of `entries.bindings` builds the complete set,
including the NUTS (`nuts`, by default `segment_online_nuts(t; max_depth, family)`, which the entries advance one
leapfrog step a call), step-size search and bookkeeping. Their preparation time and any compilation errors occur
then. A supplied NUTS's control length is checked at construction, and its stopping rule must be `:dynamichmc`.

Supplied bindings are used as given. Pass [`online_closed_bindings`](@ref) for the same `family` or a closed
`model` record from [`online_rkppl_model`](@ref) to bind kernels throughout. These entries emit to C++
(`cpp_source(entries.step; bindings)`, `cpp_source(entries.start; bindings = (; bindings.vg_model))`, and
`cpp_source(entries.carried; bindings =
(; bindings.vg_model, bindings.frame_rows, bindings.sits))`, `cpp_source(entries.draws; bindings = (; bindings.refit))`,
`cpp_source(entries.scaled_draws; bindings = (; bindings.refit, bindings.frame_rows, bindings.sits))`,
`cpp_source(entries.frame; bindings = (; bindings.frame_rows, bindings.sits))`).
The result gives the compiled `start`, `carried`, `draws`, `scaled_draws` and `step`, their prepared native forms (`start_prepared`
and the like), the constant inputs (`inputs`, `start_inputs`, `carried_inputs`, `draws_inputs`), the report buffers
(`reports0`) and the empty state (`state0`). Run it with [`online_start`](@ref), [`carried_start`](@ref) or
[`draws_start`](@ref) and [`online_step`](@ref). It also gives `frame`, the entry that maps draws into a chart's frame
([`frame_draws`](@ref)), with its constant inputs `frame_inputs`, and the daily update's `weigh` and `result`
([`daily_weigh`](@ref), [`daily_result`](@ref)). Each entry is compiled, and prepared, on its first use (a call, or a
read of its field), once, and then kept: building the result compiles none of them, so it holds only the entries its
calls use. See the package extension. It exists once ReactiveKernelMethods and ReactiveKernels are loaded.

See [`chart_memory`](@ref) for sizing. The estimate is checked before preparing the entries. Read
`entries.rows` for the effective pooled window and `entries.memory` for the estimate. The budget covers a
sampling run even when the caller uses only the saved-draw scoring entries. In one state, positions and
gradients alone use `16 * dimension(t) * entries.rows` bytes. The separate kept-draw store uses
`8 * dimension(t) * chains * settings.capacity` bytes. The trees pin one chart per chain, independent of
the window. Several states and workspaces coexist.

With `groups = true` the result also holds, in `groups`, two entries that run the chains in groups:
[`online_group`](@ref) steps any of the chains from one barrier to the next, and [`online_coordinate`](@ref) does the
work at a barrier. Every grouping gives the draws `step` gives, bit for bit. The entries are `groups.group` and
`groups.coordinate`, emitted as `step` is (`cpp_source(entries.groups.group; bindings = (; bindings.variates,
bindings.advance_model, bindings.advance_frame, bindings.model_rows, bindings.frame_rows, bindings.sits))`,
`cpp_source(entries.groups.coordinate; bindings)`).

A group's entry takes and returns its own chains only, with the barrier's few values that all groups share, so what
the groups move at a barrier grows with the number of chains and not with its square; the window and the store stay
with the coordinator. `groups.per_chain` names the entry's `inputs` and `outputs` that hold something a chain. Each of
those arrays is one unbroken block a chain along its last axis (an emitted entry's memory, column-major, holds them one
after another), in chain order and all of one size: its length over the number of chains. So a host that runs emitted
entries cuts a group's blocks out of each input in `per_chain.inputs`, passes the others whole, and writes each
output's blocks back to the same chains' places in its record, as [`online_join`](@ref) does natively.

With the model's `layout` (a pure kernel `data -> (effects, shared, form)`; a `model` record's own, as
[`online_rkppl_model`](@ref) gives it) the result also holds `entry_inputs`, a fourth entry that gives a dataset's
inputs of the other three from its runtime `data` alone: `effects`, `shared`, `form`, the family's `default_control`
and `min_rows`, and `band`, `bulk_band` and `log_first_step` (what [`online_entry_inputs`](@ref) lists). It emits as
`cpp_source(entries.entry_inputs; bindings = entries.entry_inputs_bindings)`, or `cpp_entry(resolved_kernel(
entries.entry_inputs; bindings = entries.entry_inputs_bindings); want = :result, name = :online_inputs)` beside the
others, so one compiled module serves a dataset whose dimension, cells or layout differ from the exemplar's. It takes
`data` and the settings' `bulk` (`entries.entry_inputs.inputs` holds the exemplar's: the `bulk` the entries were built
with), so the module gives `bulk_band` for any `bulk`; the chart family's numbers are written into it. Without a
layout it is `nothing`.

Every numeric setting is an input of the emitted entries, not compiled into them: `start`, `carried`, `draws` and
`step` (and the group entries) take the chain count with their arrays, the step takes `target`, `max_depth`,
`segment` (`n_seg`), `rounds_per_batch` and the others (`entries.inputs`), the step and `draws` take `levels` (the
effects chart's refit; see `entries.inputs.levels`) and the inputs entry takes `bulk`. Natively the entries are
prepared for the settings they are built with.

The chain count of a call is the columns of `X0` for `start` and `carried`, of the state's `R` for the others. `seeds`,
`carried`'s `log_step` and every input that holds one entry or one column a chain (the state's `F`, `X`,
`in_chart`, `log_step`, `next_t`, `warming`, `kept` and the like) must hold as many, or the call throws
`DimensionMismatch`: an emitted entry, which takes arrays of any length, returns status 1 and writes no output.
"""
function online_entries end

"""
    online_start(entries, X0; metric = nothing, data = entries.start_inputs.data) -> state

The cold start entry of [`online_entries`](@ref): from the chains' starting points (columns of `X0`) under runtime
`data` to the first state (`phase = 0`), with the reports empty: the whole record the step entry takes.
Pass `metric = stage.metric` after [`prewarmup`](@ref). Use the same `metric_rank` in both stages.
Without a supplied estimate, the initial metric uses the finite starts and their model gradients.
"""
function online_start end

"""
    carried_start(entries, fit, log_step = fill(NaN, entries.chains); data = entries.carried_inputs.data) -> state
    carried_start(entries, X0, control, log_step = fill(NaN, entries.chains); data = entries.carried_inputs.data) -> state
    carried_start(entries, X0, chart, log_step = fill(NaN, entries.chains); data = entries.carried_inputs.data) -> state

The carried start entry of [`online_entries`](@ref): from starting points `X0` (columns in model coordinates), a
carried chart (`control` vector, a [`Chart`](@ref) for [`EffectChartFamily`](@ref), or `nothing` to fall back to cold
learning) and per-chain
`log_step` (a vector, a shared scalar, or `NaN` for chains whose step size should be searched in the carried frame at
the start of the stream) under runtime `data`.

Pass the whole [`draws_chart`](@ref) fit to keep its fixed diagonal. The fitting and sampling windows may differ.
Use the same model layout, family, runtime data and chain count. In an emitted host pass the fit's `inverse_mass`
and `metric_valid` as `saved_mass` and `saved_valid`. With a bare control or chart the inverse mass is all ones.
The state reports the chart frame's `inverse_mass` and how many valid coordinates it accepted (`metric_applied`).
A cold fallback discards the correction and fits its metric from the starts, as [`online_start`](@ref) does.

Validates finite model states at `X0`, the family's `sits` on `X0` (`control[1] != 0`, finite entries, the family's
own conditions such as a positive diagonal of `L`, and the round trip), and finite mapped frame states `(R, F, G)` via
`frame_rows` (using only the `C` model evaluations at `X0`). Every start in the bulk, within `bulk_band` of the upper
quartile of the starts' log densities, must pass; any other that does not starts outside the chart
(`state.in_chart`, see [`online_step`](@ref)) with a step size searched there. On success returns a
`phase = 2` state (`learned = true`, `learning = 1.0`, `control` installed) so [`online_step`](@ref) enters the
pooled step-size stream directly; on any failure falls back cleanly to the cold `phase = 0` state (`control = 0`,
`learned = false`, `learning = 0.0`).
"""
function carried_start end

"""
    draws_chart(entries, D, GD, logw = zeros(size(D, 2)); metric = :unit, data = entries.draws_inputs.data,
                tasks = default_refit_tasks(entries))

The `draws` entry of [`online_entries`](@ref): today's chart fitted from carried draws before the first transition.
`tasks` overrides the native refit task count set by `refit_tasks` on [`online_entries`](@ref) (default `1`).
`D` holds the draws (one a column, in today's model coordinates), `GD` the gradients at them (today's density's, or
yesterday's posterior's: the entry evaluates no density, so what they cost is the caller's to count) and `logw` a log
weight a draw (equal by default). The fit is the learning's own refit, from the family's default chart, on the draws
whose position, gradient and log weight are all finite, each weighted `exp(logw - maximum(logw))`; it uses every draw
passed. It takes 1 to `entries.rows` draws, the learning window's rows (up to 16,000 by default, as many as
16 chains store): a caller with more passes a subset of its choice, and what the gradients at them cost grows with
how many it passes. The emitted entry takes the window's shape, `D` and `GD` with `entries.rows` columns and `logw`
as long, of which the first `ndraws` (a runtime input) are draws and the rest padding it ignores; this function pads
for you. `X0` are the `entries.chains` draws the chains start
from: systematic resampling on the weights at the midpoints `(k - 1/2) / chains` (equal weights: draws evenly spaced
over their order). With fewer usable draws than the family's `min_rows`, `control` is all zeros. `numbers` are the
refit's seven trace numbers (`NaN` without a refit) and `used` the number of draws it weighed.

By default the result is `(; control, X0, numbers, used)`. With `metric = :diagonal` the `scaled_draws` entry
also maps the same weighted rows and their gradients into the fitted frame and returns the position sample
standard deviations `frame_sd`, a `metric_valid` mask, its count `metric_usable` and a diagonal `inverse_mass`,
all in frame order.
For weights normalized to sum to one let `u = sum(abs2, weights)`. With `u < 1` (effective sample size above one),
`frame_sd` is the square root of the weighted second central moment of frame positions divided by `1 - u`, and
`inverse_mass` is the gradient-aware balanced diagonal `sd(r) / sd(g)` (the square root of frame-position spread
over frame-gradient spread, matching the online diagonal rule without an additive variance floor; `1 - u` cancels
in the ratio). Coordinates without positive finite spread in both frame position and frame gradient leave one and
a false flag.
This reuses the chart map's frame gradients and needs no extra density evaluations or covariance matrix, even with
more coordinates than draws.
Use [`carried_start`](@ref)`(entries, fit, log_step)` to check and install the fit or [`draws_start`](@ref) to do both.
"""
function draws_chart end

function draws_metric(metric)
    metric === :diagonal || metric === :unit ||
        throw(ArgumentError("saved draws take metric = :diagonal or :unit, got $(repr(metric))"))
    metric
end

"""
    draws_start(entries, D, GD, logw = zeros(size(D, 2)); metric = :diagonal,
                log_step = fill(NaN, entries.chains), data = entries.draws_inputs.data,
                tasks = default_refit_tasks(entries)) -> state

[`draws_chart`](@ref) then [`carried_start`](@ref) from the whole fit. The native refit uses the same
`tasks` setting as [`draws_chart`](@ref). The diagonal inverse mass stays fixed
through step-size search, warm-up and sampling. Pass `metric = :unit` for chart-only trajectories.
Returns a `phase = 2` state
when the fitted chart holds the starts, the cold start from them otherwise. The model evaluations it spends are the
carried start's `C`, at the starts.
"""
function draws_start end

"""
    frame_draws(entries, control, D, GD; data = entries.frame_inputs.data) -> (; R, G, holds, loss)
    frame_draws(entries, fit::NamedTuple, D, GD; data = entries.frame_inputs.data) -> (; R, G, holds, loss)
    frame_draws(entries, control, D; data = entries.frame_inputs.data) -> (; R, holds, condition, diagonal_condition)

The `frame` entry of [`online_entries`](@ref): maps draws `D` (and with `GD`, the model's gradients at them; each
coordinates × draws, one draw per column) into the frame of the chart `control`, the coordinates the sampler runs in.
`control` is a chart of the entries' family as the entries give it: [`draws_chart`](@ref)'s `control`, a state's
`control` or `next_control`. The map is the family's own (`frame_rows`), so it serves every chart family, including
[`FewChartFamily`](@ref) with nonlinear `centre_features` and multiple levels. It evaluates no density.

With gradients `GD`:

- `R`, `G`: the draws and their frame-density gradients in the chart's own frame, one a column, in the model's
  coordinate order (`NaN` when `!holds`). Passing a `fit::NamedTuple` from [`draws_chart`](@ref) keeps `R` and `G` in
  the chart's frame (matching [`carried_start`](@ref)'s `state.R` and `state.G`) so they can be re-scored under other
  metrics with [`frame_loss`](@ref) without remapping.
- `holds`: whether the chart holds every draw, mapping each into its frame and back within the family's tolerance, as
  [`carried_start`](@ref) checks its starts.
- `loss`: per-coordinate standard score-matching loss from [`frame_loss`](@ref) (`mean((z_i + g_{z,i})^2)` in model
  coordinate order, `0` for an exact standard normal, `NaN` when `!holds`). With a bare `control`, scored under the
  unit metric (`frame_loss(R, G)`); with a `fit::NamedTuple` (e.g. from `draws_chart(entries, D, GD; metric = :diagonal)`),
  scored under the exact metric [`carried_start`](@ref)`(entries, fit)` installs (`frame_loss(R, G, fit)`). Does not
  compute condition-number SVDs.

The 3-argument positions-only form `frame_draws(entries, control, D)` remains for compatibility and returns `R`,
`holds`, `condition` ([`draws_condition`](@ref)`(R)`), and `diagonal_condition`
([`draws_condition`](@ref)`(D ./ std(D; dims = 2))`).

Any number of draws: the emitted entry takes the learning window's shape, `D` and `GD` with `entries.rows` columns
(returning `R`, `G`, and `holds`), and this function maps them that many at a time, padding the last batch with copies
of its last draw. The entry is prepared natively on its first call. A `control` whose flag (`control[1]`) is 0 holds no
chart, as [`draws_chart`](@ref) returns from too few usable draws, and is refused, as is one of another length than the
family's.
"""
function frame_draws end

"""
    DailySettings(; k_gate = 0.7, gate_share = 0.1, prune = 1e-3, chart_rows = 4.0, agree = 0.01)

The daily update's settings, each a runtime input of the weighing entry ([`daily_weigh`](@ref)):

- `k_gate`: the carried draws count for nothing that day when their Pareto shape `k̂` is above it, or not a number
  (0.7, Vehtari et al. 2024's limit for reliable PSIS with a few thousand draws);
- `gate_share`: nor when the effective size they would count for, yesterday's times their share, is below this share
  of the target ESS: `k̂` alone does not catch a collapsed day (0.53 at a share of 3% on a daily EpiNow2 model), and so
  few effective draws neither save much nor give rule B's carried estimate any precision;
- `prune`: a carried draw below `prune / n` of the weight is dropped (1e-3);
- `chart_rows`: today's chart is fitted from `chart_rows` times the target ESS rows resampled from the carried draws,
  or from as many as are kept (4);
- `agree`: rule B's family-wise level. With carried draws that count, the fresh draws end the run once their bulk
  and tail ESS reach the shortfall `ess - ess_carried` and, in every model coordinate, their mean minus the carried
  weighted mean over `sqrt(var_f / bulk ESS_f + sd_c^2 / ess_carried)` stays below `Phi^-1(1 - agree / (2 d))`
  (0.01; [`online_step`](@ref)'s `carried`).
"""
Base.@kwdef struct DailySettings
    k_gate::Float64 = 0.7
    gate_share::Float64 = 0.1
    prune::Float64 = 1e-3
    chart_rows::Float64 = 4.0
    agree::Float64 = 0.01
end

"""
    daily_weigh(entries, X, lw0, lp0, lp1; ess_prev, u = 0.5, daily = DailySettings(),
                ess_target = settings.ess) -> (; lw, khat, share, ess_carried, gated, enough, kept, dropped_weight,
                                                count, mean_c, sd_c)

The daily update's weighing: yesterday's result carried into today's coordinates, `X` (one draw a
column, at most the learning window's `entries.rows`), with its log weights `lw0`, the log density `lp0` each was drawn
from (yesterday's posterior times the prior of the day's new coordinates) and today's log density `lp1` at it, and
yesterday's effective size `ess_prev`. It evaluates no density: `lp1` is the host's (values only, no gradient).

- **PSIS:** the log ratios `lw0 + lp1 - lp0` are Pareto-smoothed (r_eff 1, as arviz-stats 1.3's `psislw`; a ratio
  that is not a number weighs 0) and normalized. `khat` is the Pareto shape; `share` the drop in Kish's effective size
  `1 / sum w^2` the day's weights cause.
- **The gate:** unless `khat > daily.k_gate` (or not a number) or `ess_prev * share < daily.gate_share * ess_target`
  (`gated`), the carried draws count for `ess_carried = ess_prev * share`; gated, for 0. Either way they still give
  today's chart and the chains' starts.
- **Pruning:** a draw below `daily.prune / n` of the weight is dropped; `lw` are the kept draws' normalized log
  weights (`-Inf` for the dropped), `kept` their number and `dropped_weight` the weight dropped.
- **`enough`:** the carried draws alone reach `ess_target`: the day's result is the weighted carried set, at no
  gradient.
- **Today's chart:** otherwise `count[i]` is how often draw `i` was taken by systematic resampling of
  `min(kept, ceil(daily.chart_rows * ess_target))` points at offset `u` (`0 <= u < 1`). Fit the chart with
  [`draws_chart`](@ref)`(entries, X[:, rows], GD, log.(count[rows]))` on the rows with `count > 0` and today's
  gradients `GD` at them; it also picks the chains' starts from them by weight.
- **`mean_c`, `sd_c`:** every coordinate's weighted mean and standard deviation over the kept draws, the carried
  estimate the fresh draws are tested against (rule B).
"""
function daily_weigh end

"""
    daily_result(entries, X, lp1, weighed, state = nothing) -> (; X, lw, lp, ess, fresh, fresh_wanted, cost)

The daily update's result: the carried draws `X` that kept
weight in [`daily_weigh`](@ref)'s `weighed`, with log weights `log(a) + weighed.lw`, then the fresh draws of the day's
run, every `stride`-th kept draw of each counted chain up to its cut, each `log(1 - a) - log(fresh)`, where
`a = ess_carried / (ess_carried + ess_fresh)` and `ess_fresh` is the smaller of the run's last bulk and tail ESS. The
stride keeps about `2 ess_fresh` fresh draws (`fresh_wanted`), or as many as the window's `rows` columns leave after
the carried draws (`fresh`). Build the entries with explicit `rows` at least the carried set plus `2 * settings.ess`.
Check the budget for that size with [`chart_memory`](@ref). `state` is the step entry's final state; without it, allowed only when the carried draws were
`enough` (`ArgumentError` otherwise), the result is the weighted carried set. On a gated day (`ess_carried = 0`) it is
the fresh draws alone.

`lp` is `lp1` at the carried draws and NaN at the fresh ones: tomorrow's weighing needs today's log density at every
draw, which for a fresh draw the host computes (one value, no gradient) or takes from the run. `ess` is
`ess_carried + ess_fresh`, tomorrow's `ess_prev`.

`cost` is the day's model work by stage: `weighing_evaluations`, one log density (no gradient) at each carried draw,
the `lp1` the weighing read; `chart_gradients`, one gradient at each of the chart's rows (the carried draws with a
positive `weighed.count`, which `draws_start` takes), 0 without a run (a day the carried draws are enough fits no
chart); `sampling_gradients`, the run's gradients to its end in lockstep (`chains` a round of the stream, as the look
that ended it counts them), 0 without a run.
"""
function daily_result end

"""
    online_step(entries, seeds, state; stop = false, defer_thinned = false, data = entries.inputs.data, carried = nothing,
                max_admitted_log_mass_gap = 25.0, min_counted = cld(chains, 2)) -> (state, reports)

The step entry of [`online_entries`](@ref): from `state` to the next report point, with one seed per chain and runtime
`data`. `reports` holds `finished`, `progress`, `learning`, the `trace` row of the learning segment that ended in the
call (NaN when none did), the kept draws
completed in the call and the call's look (`look_row`). `state` may carry reports (from [`online_start`](@ref),
[`carried_start`](@ref), or a call's merged in); without them the step takes empty ones.

Learning runs in rounds, as the stream does, so no chain waits for another. A round is one leapfrog step of every
chain; each chain runs its transitions one after another, and a trajectory still running at the end of a batch goes
on in the next. A learning segment ends with the first batch in which the chains have together ended
`settings.segment` transitions a chain since the last one; each chain's newest `2 settings.segment` of those are
its rows, and its acceptance over the segment sets its step size (a chain that ended none keeps its own). The chart
and the metric are refitted at the end of a segment once the transitions have grown by the share
`settings.refit_growth` since the last refit; a segment without a refit scores the current chart on its rows. The
refit takes a chart if the current points of the chains in the bulk sit in it (map into it and back). A trajectory still
running then finishes in the chart, metric and step size it started with; its draw then moves into the current chart,
and if it does not sit there the chain stays at its point, as if the transition had been rejected. When learning ends,
the stream starts every chain afresh, in the same call: that call keeps no draws and returns `phase = 3`, and the next
one runs the stream.

A chain outside the bulk may be at a point no chart can hold, for example where a scale overflows. It does not keep the
chart from the others: it goes on in the model's own coordinates, on the diagonal `state.uncharted_var` and with its own
step size (`state.in_chart` is false for it). Every barrier after that tests its point again. Once it sits in the chart
the chain joins the others there, with a step size searched anew. Outside the chart it gives nothing to the pooled step
size, stays in warm-up and keeps no draws, so a chain that never joins is not counted.

During learning, a candidate chart is fit without the newest segment's transitions and compared with the current
chart on them. Changes in shared positions or gradients reset the plateau clock, with uncertainty estimated across
independently seeded chains and spread changes compared as log ratios. At least two contributing chains are
needed for this check when there are shared coordinates. This learning diagnostic does not replace the retained
stream's convergence checks. Once that stream starts, its chart stays fixed.

NUTS and the step-size search use the same metric. Its inverse is
`sqrt(D) * (I + U * (S - I) * U') * sqrt(D)`, where `D` and `S` are diagonal matrices with entries
`state.inverse_mass` and `state.metric_variances`. The columns of `state.metric_directions` form `U`.
Inactive columns are zero with variance one. The default `settings.metric_rank = 8` allows up to eight
directions. Use zero for diagonal adaptation.

At each refit, and at every segment's end until the window holds enough rows for a chart, the sampler fits a
diagonal and directions to earlier bulk rows.
The diagonal estimates `sd(x) / sd(g)` from positions and gradients in the active frame. The sampler
compares the current metric, identity, the new diagonal and the new diagonal with directions on the
newest bulk rows. Ties keep the current metric. A change of chart resets the comparison to identity
in the new coordinates. Every change of frame or metric triggers a new step-size search. The metric
stays fixed throughout the sampling stream.

The first chart still competes with the separate diagonal benchmark `state.uncharted_var`, centred
at `state.uncharted_centre`. The field `state.uncharted_rows` counts the rows used to fit this benchmark.
The full chart needs 32 training rows for [`EffectChartFamily`](@ref) or `2 (1 + F + K)` for
[`FewChartFamily`](@ref), with K directions per level and F the most feature slots any cell can read.
On small samples a ridge shrinks the slopes on shared values, and the shared Gaussian fit shrinks its input covariances toward their diagonals. The chart
is accepted only if its loss on the newest segment is no larger than the benchmark's. The winner's loss informs learning.

The stream ends on its evidence: the chains that count (at least half the median number of kept draws, and 8) reach
`settings.ess` in bulk and tail ESS with R-hat below `settings.rhat`, and every chain with at least 8 kept draws, counted
or not, agrees with them (their R-hat, each cut to the fewest, is below `settings.rhat` too). A chain left out for
lagging therefore holds the end until its draws agree; one still warming up, with fewer than 8, does not.

Before those tests each look leaves out the counted chains whose region holds a negligible share of the posterior mass,
such as a minor mode a chain cannot leave: it keeps as many draws as the others and would never agree with them. The
score `state.log_mass` is the mean log density of the chain's stored draws plus the log of their volume, the sum of
the log marginal standard deviations. Its standard error is `state.log_mass_se`, and `state.log_mass_ceiling` is the
highest score any weighting of the draws could give (`NaN` where the draws give none). A chain is left out
(`state.low_mass`) when it is more than `max_admitted_log_mass_gap` nats and more than four combined standard errors
below the best score with an error. A chain without an error is read at its ceiling. No chain is left out where fewer
than `min_counted` would remain. `Inf` switches the check off, and a chain that does not count is never judged. The rule
is WarmupHMC's for its `max_admitted_log_mass_gap`. It ignores correlations between coordinates. With carried draws that
count (below) no chain is judged.

Standalone entries apply these tests to the bounded store. The chart sampler in WarmupHMC keeps the full
history and sets `defer_thinned = true`. With this option a passing check at `state.kstride > 1` leaves the
stream open. Under the standard rule `reports.look_row[7] < settings.rhat` signals a passing check. The host
checks the complete prefixes, then calls with `stop = true` to finish at the same barrier or continues sampling.

With `carried = (; ess_carried, mean_c, sd_c)` from the daily update's weighing ([`daily_weigh`](@ref)) and
`ess_carried > 0`, the end is rule B instead: the counted chains' bulk and tail ESS reach the shortfall
`settings.ess - ess_carried`, and in every model coordinate their mean minus the carried weighted mean `mean_c`, over
`sqrt(var / bulk ESS + sd_c^2 / ess_carried)`, stays below the two-sided normal quantile at family-wise level `agree`
([`DailySettings`](@ref), 0.01; an `agree` field of `carried` overrides it) over the coordinates. R-hat is not
asked: the chains start from carried posterior draws, and what it would catch is what the agreement tests. The
standard end still ends the run if it comes first (fresh draws that never agree with the carried ones: the end of a
day without carried draws). Pass the same `carried` on every call of the run; `ess_carried = 0` (a gated day) is the
standard end.
`stop = true` ends the run in this call instead (a host out of time): in the stream
with a last look at the draws kept so far and the same end as the evidence's, before it with no kept draws
(`state.status = 1`) and `state.X` and `state.next_control` as learning left them. Either way the call is
`finished`, and `state.stopped` says the run ended before its evidence.

A chain that cannot move, such as one whose log density is not finite where it starts, does not hold the others up:
learning takes its step size to its floor, the pooled step size leaves it out, and it never ends its warm-up
(`state.warming`), keeps no draws (`state.kept`) and is not counted (`state.counted`; `state.F` holds its log density).
The other chains end their warm-up and the run ends on their evidence.

At `phase = 4` (`reports.finished == true`), `state.control` remains the frozen sampling chart, `state.X` holds every
chain's final position in model coordinates, and `state.next_control` holds a chart refitted once from the stream's
kept draws (falling back to `state.control` when fewer than the family's least number of rows, 32
for [`EffectChartFamily`](@ref), are finite or the candidate fails `sits` for a chain in the chart), ready together with `log.(state.step)` (or `state.pool_log_step`) for a subsequent [`carried_start`](@ref).

Neither fraction is a share of a preset warm-up length; there is none, and no report divides by `settings.cap`.

- `progress`: the smaller of the latest look's bulk and tail ESS over `settings.ess`, in [0, 1]. It is 0 while
  learning and before the first look, and can fall when a later look, on more draws, estimates less. `state.ess_bulk`,
  `state.ess_tail` and `state.rhat` are that look's numbers (NaN before it); `reports.look_row` is a call's look, as
  a row: the kept draws a chain it covers, the chains counted, the gradients so far
  (the chart's, then `C` for the stream's first evaluation and `C` a round), the bulk ESS, tail ESS and R-hat (NaN
  when the call did not look), then the largest R-hat over every chain with at least 8 kept draws, counted or not
  (NaN unless the counted chains had met the evidence at that look), then rule B's largest z (NaN unless carried
  draws count and the fresh ESS had met their shortfall at that look).
- `learning`: how close learning is to ending if the chart improves no further ([`online_ending`](@ref)'s rule as a
  fraction), in [0, 1]. It is 0 until more than half of the chains are in the bulk, or fewer, but at least two, have
  been there for as long again as it took their number to form; then the smaller of the losses
  watched over the `2 flat_segments` the rule needs and the transitions since then over twice those to the last mark.
  It falls back to 1/2 when the mark moves (the chart improved) and to 0 when the chains leave the bulk. It is 1 once
  learning has ended; `state.learned` says whether by the evidence (true) or at `settings.cap` (false).
"""
function online_step end

"""
    online_step!(E, seeds, state; stop = false, defer_thinned = false, data = E.inputs.data, carried = nothing,
                 max_admitted_log_mass_gap = 25.0, min_counted = cld(chains, 2))

Like [`online_step`](@ref), taking ownership of the state. Pass a fresh start or the state returned by the
preceding call. The window and the saved draws are updated in place. The other arrays, including reports,
can be reused by the next call on `E`. Read the report, copy any draws to retain, and serialize a checkpoint
before stepping again. Give each run its own entries. A failed call can have changed the input. Resume from
a checkpoint in that case. Use `online_step` to keep the previous state usable.
"""
function online_step! end

"""
    online_group(E, seeds, record, chains; data = E.inputs.data) -> part

One group's step, for entries built with `online_entries(...; groups = true)`: the chains `chains` (their numbers, or a
`Bool` mask over all chains) from the last barrier to the next, from their state in `record` and the last barrier's
values there: the rounds to the end of the batch, in learning as in the stream. `seeds` and `record` are all chains'.
The result holds these chains only, in the order given: their state and what the barrier needs. Pass it to
[`online_join`](@ref) with the same `chains`.

Groups read nothing of each other, so emitted entries can run them at once (workers, devices), each from the same
record. Natively the groups of one `E` run one after another, also when called from several tasks: they share the
model's native functions, whose buffers one group uses at a time. The entry is prepared once for each size of group.
The chart route of WarmupHMC's quorum sampler (`completion_warmup_mcmc(rngs, t; adaptation = :chart)`) runs its groups
at once on Julia's threads: one on `E`, each other on a worker of its own, which holds the group entry only, compiled
with the native functions of a replicate of the target (`t.replicate()`), and gives this function's parts bit for bit.
"""
function online_group end

"""
    online_join(E, record, parts, groups) -> record

Puts the `parts` that [`online_group`](@ref) returned for the `groups` back into the coordinator's `record`, all in one
call: `parts[i]` holds the chains `groups[i]`. No chain may be in two groups. The given `record` stays as it is.
"""
function online_join end

"""
    online_coordinate(E, seeds, record; stop = false, defer_thinned = false, data = E.inputs.data, carried = nothing,
                      max_admitted_log_mass_gap = 25.0, min_counted = cld(chains, 2)) -> (record, reports)

The work at a barrier, for entries built with `online_entries(...; groups = true)`. Once every chain has run since the
last barrier ([`online_group`](@ref), then [`online_join`](@ref)), it does what that phase needs:

- in learning: the window, the refit, the step sizes and the evidence that ends learning;
- in the stream: it replays the warming chains' reports in (round, chain) order through the pooled step size, merges
  the kept draws in that order, then does the warm-up endings, the window, the store and the look.

Then it prepares what the next stretch needs before any group runs: the first step-size searches (after
[`online_start`](@ref)), or the stream's start (when learning ends, or after [`carried_start`](@ref)). A run is

    record, reports = online_coordinate(E, seeds, online_start(E, X0))
    while !reports.finished
        parts = [online_group(E, seeds, record, g) for g in groups]
        record = online_join(E, record, parts, groups)
        record, reports = online_coordinate(E, seeds, record)
    end

`groups` is any partition of the chains, such as `[1:4, 5:8]`, and it may change from one barrier to the next. Every grouping gives the
draws [`online_step`](@ref) gives, bit for bit, and its state: after the groups' `k`-th stretch the coordinator returns
the state `online_step`'s `k`-th call returns from the same start (the first call above only prepares, which
`online_step` does inside its first call), the call in which learning ends included: both start the stream there.

`stop`, `data` and `carried` are as for `online_step`. A `stop` after the groups have run keeps their stretch. The
`reports` are `online_step`'s; `reports.kept_*` holds the draws kept since the last barrier.

In learning, most of the coordinator's time goes to the refits. One is due whenever the transitions have grown by
`refit_growth` since the last. The chart and the metric are then fitted from the window's rows that carry weight, not
from all of its `rows` slots: their work grows with those rows. The chains wait for the refit at its barrier.

The coordinator evaluates gradients only in the step-size searches, one chain after another. They cover every chain
at the start and, after each learning segment, the chains not yet in the bulk (every chain where the chart or the
metric changed). A search costs a few gradients, against the hundreds of the segment's transitions. Every leapfrog
step of a trajectory runs in the groups: the coordinator only starts it.
"""
function online_coordinate end

"""
    online_coordinate!(E, seeds, record; stop = false, defer_thinned = false, data = E.inputs.data, carried = nothing,
                       max_admitted_log_mass_gap = 25.0, min_counted = cld(chains, 2))

Like [`online_coordinate`](@ref) with the ownership rules of [`online_step!`](@ref). Join all groups before
calling it. The call updates both histories before a chart refit or a convergence check reads them.
"""
function online_coordinate! end

"""
    online_barrier_entries(E)

Compiled `group`, `history` and `coordinate` entries for hosts that own the window and saved draws. Build
`E` with `groups = true`. For C++ use the returned `group_bindings` for `group`, no bindings for `history`
and `E.bindings` for `coordinate`. The latter reads the seven `history_fields` without returning them.
The initial `out0` and the group layout `per_chain` are the same as for [`online_coordinate`](@ref).
One group of all chains implements [`online_step!`](@ref).

Use the grouped schedule, including its initial coordination before any group runs. Replace each coordination
by these operations, with one-based indices and column-major storage.

1. Call `history` on the joined record with the fixed settings, `stop`, `rows = length(WS)` and
   `store_columns = size(KS, 2)`. Keep the old `kstored` until the writes are done.
2. Install the nonzero `learn_dest[i]` rows in order from column `i` of `LX`, `LGX` and entry `i` of `LLP`.
   Write `WX`, `WGX`, `WLP`, `WS = learn_stamp` and `WC` equal to the chain owning that block of learning slots.
   In the stream, process indices `1:kept_count` in order. A nonzero `stream_dest[i]` gets column `order[i]`
   of `g_X`, `g_G` and that entry of `g_F`, with stamp 1 and chain `kept_chain[i]`.
3. For each of those same stream indices, if `compact[i]` is true, move the odd live columns in every
   chain's block of `KS` to the front, in ascending order, leaving the rest untouched. Halve the live counts
   rounding up. Then, if `store_dest[i]` is nonzero, copy column `order[i]` of `g_X` there and increment
   that chain's live count. Move and copy the entries of `KF` with the columns of `KS`, from `g_F`. A single batch can compact repeatedly.
4. Overlay the `history` results on the record. Call `coordinate` with its named inputs, including `order`
   and `learn_dest`, and the same stop flag. Overlay its outputs. When phase changes from below 3 to 3,
   zero the five window arrays after this call. Only checkpoint a complete barrier.

A host that must copy inputs across a boundary can skip sending the contents of `KS` and `KF` when `read_store`
is false, and of the five window arrays when `read_window` is false. The browser helper uses small
placeholders for these inputs. The ordinary grouped entries and [`online_step`](@ref) retain their
single-call interface.
"""
function online_barrier_entries end

"""
    online_entry_inputs(t, settings; data = NamedTuple(), family = default_family(t)) -> (; start, carried, step)
    online_entry_inputs(model, settings; data = get(model, :data, NamedTuple()), family = default_family(model))
        -> (; start, carried, step)

The dataset- and dimension-dependent fixed inputs of `online_start`, `carried_start`, and `online_step` (`effects`,
`shared`, `form`, `default_control`, `data`, plus `band`, `bulk_band`, `min_rows`, `log_first_step` for `step`; the
control and `min_rows` the chart family's). Use
these to supply a new dataset (including one with different runtime dimensions or cell counts) to a single compiled
C++ or WebAssembly module emitted from an exemplar dataset of the same model.

For a model record with a `layout` (from [`online_rkppl_model`](@ref)) they are its inputs entry's under `data` and
`settings.bulk` (see [`online_entries`](@ref)), the numbers the emitted `online_inputs` gives for the same `data` and
`bulk`; for a record without, its own `effects` and `form`.

    online_entry_inputs(entries; data = entries.inputs.data, bulk = entries.entry_inputs.inputs.bulk)
        -> (; start, carried, step)

The same from entries built with a layout: their inputs entry run natively under `data` and `bulk` (by default the
settings' `bulk` the entries were built with), as the emitted `online_inputs` runs.
"""
function online_entry_inputs end

"""
    online_rkppl_model(built, plan; cells, noise_log_scale = nothing, backend = AutoEnzyme()) -> NamedTuple

Build a closed runtime-data model record directly from a `ReactiveKernelsPPL` `(built, plan)` pair
and cell specification `cells` (as [`Target`](@ref)'s, including `coupled`, `centre_features`, `columns` and `centre_candidates`), suitable for
[`online_closed_bindings`](@ref) and [`online_entries`](@ref). `coupled` says, per effect, whether its cell is coupled;
it picks the entries' default chart family ([`default_family`](@ref)). A model without effects takes `cells = (;)` (or `nothing`).

The record holds `density`, `prior`, `pullback`, their row bindings `prior_rows` and `pullback_rows`, and the
nonlinear-centre bindings `features`, `feature_pullback`, `feature_rows`, `feature_pullback_rows`, with
`centre_width` feature slots per cell. It also holds `data`, `data_names`, `derived_names`, `names`, `effects`,
`shared`, `form`, `coupled` and `layout`. Centre features and their derivatives come from named model quantities.
Where a feature reads another cell's effects the chart comes in levels ([`PreWarmupHMC.centre_levels`](@ref)): the
record then also holds `centre_levels`, their number, and `chart_levels`, a pure kernel `data -> levels` giving each
level's effects (positions among `effects`, a vector a level) under the runtime data. Structural validation rejects a
feature that reads its own cell's effects and features whose cells read each other in a cycle.
When the pool is nonempty,
`centre_candidates` lists the candidate names and `candidate_cells` supplies the cell indices and declared counts
at runtime. Pass the record to [`centre_picks`](@ref) to decode a refit report or the active control.

The runtime `data` record matches `ReactiveKernelsPPL`'s C++ boundary (raw caller-named data followed by `:data`
derived values); neither dataset values nor runtime cell lengths are baked into the emitted C++/WASM source.

`layout` is the model's layout under any runtime data, a pure kernel `data -> (effects, shared, form)` that reads the
cells' places and the dimension from ReactiveKernelsPPL's layout (its position reads), checked against `effects`,
`shared` and `form` on the exemplar; [`online_entries`](@ref) makes the inputs entry from it. It is `nothing` where a
cell owns only part of a layout entry whose place depends on the data.
"""
function online_rkppl_model end

"""
    online_rkppl_data(plan) -> NamedTuple
    online_rkppl_data(model, plan) -> NamedTuple

Extract the runtime `data` record for a bound `ReactiveKernelsPPL` `plan` in the exact field order expected by
[`online_rkppl_model`](@ref). Passing `model` checks the field names and any declared matrix widths.
Row counts and plate lengths may change. Callers supplying raw records directly must preserve those widths.
"""
function online_rkppl_data end

"""
    online_closed_bindings(t, model; chains, settings = default_settings(t; chains), max_depth = settings.max_depth,
                           rows = nothing, memory_limit_bytes = nothing, groups = false, refit_tasks = 1,
                           family = default_family(t),
                           data = get(model, :data, NamedTuple()))
    online_closed_bindings(model; chains, settings = default_settings(model; chains), max_depth = settings.max_depth,
                           rows = nothing, memory_limit_bytes = nothing, groups = false, refit_tasks = 1,
                           family = default_family(model),
                           data = get(model, :data, NamedTuple()))

The bindings of [`online_entries`](@ref) as ReactiveKernels kernels throughout, for a model written as graphs: with
them the entries emit to portable C++. `model` gives `prior`, `density`, `pullback`, `prior_rows` and `pullback_rows`
as pure kernels taking a trailing `data` input (legacy data-free kernels are adapted automatically when
`data === NamedTuple()`), the bindings of the chart family's frame density and maps on many points
([`online_methods`](@ref)' for [`EffectChartFamily`](@ref)), plus optionally `target` (`have = (:position, :control)`,
`want = (:logdensity, :gradient)`; when omitted, derived automatically from `density(position, control.data)`). The
NUTS segment is ReactiveKernelMethods' `nuts_segment_method` on the model's density and on its frame density, and the
variates are `nuts_variates`' kernel. See the package extension.
"""
function online_closed_bindings end

"""
    online_wasm_sources(dir, E; entries = (), inputs = (;), meta = (;), staged = false)

Write the browser module of the resumable entries `E` to `dir`, with ReactiveKernelMethods' `wasm_sources`, whose
result it returns. `E` comes from [`online_entries`](@ref) with closed bindings, best with `prepare = false`: the entries
of a `model` record, or [`online_closed_bindings`](@ref) passed as `bindings`. The module has the entries

- `online_start`, `carried_start` and `online_step`;
- `online_inputs`, which gives a dataset's own inputs from its data, if `E` has the model's `layout`;
- `online_group` and `online_coordinate`, if `E` was built with `groups = true`;
- the `CppEntry`s `entries`, for example the model's derived data (`cpp_entry(built, plan; want = :data, name)`).

With `groups = true` and `staged = true`, the module uses [`online_barrier_entries`](@ref). It omits
`online_step` and supplies `online_history` followed by the read-only `online_coordinate`. The host helper
`history.mjs` applies the writes. See `meta.groups.history_fields` for the seven arrays the host retains.

`inputs.mjs` holds what the entries take besides the starting points, the seeds, the data and the state they pass on: the
settings, the chart inputs of the exemplar data, a unit `saved_mass`, and with groups the first `group0`. `meta.mjs` says
how to read the outputs: `coordinates` (the model's names), `chart_family`, the packed layouts of `control` and `trace`
(for `unpackLayout` in the module's `layout.mjs`), `bulk` (an input of `online_inputs`) and with groups `groups`: the
field names a group's entry takes (`inputs`), those that hold one block a chain (`per_chain`), and per output of a group
its name, element type and, for each axis, the sizes whose product it is (`out`; `d` coordinates, `C` chains, `W` rounds
a batch). Fields of the keywords `inputs` and `meta` are added, and replace those of the same name.

It exists once ReactiveKernelMethods and ReactiveKernels are loaded. From ReactiveKernelMethods 0.1.99 on, writing the
C++ also needs ReactiveKernelsCpp loaded. Compiling it needs Eigen's headers.
"""
function online_wasm_sources end

"""
    online_methods(t; rows = 64, levels = 4, data = NamedTuple(), prepare = true)

The pieces of the warm-up that learns its chart as ReactiveKernelMethods methods, prepared for `t` and a window of
`rows` rows: the sampler's density in a chart's frame ([`online_frame`](@ref)) and the refit
([`online_refit`](@ref)), written so that they can be emitted. `data` fixes the runtime model-data record type. It
exists once ReactiveKernelMethods and ReactiveKernels are loaded.
"""
function online_methods end

"""
    online_frame(methods, chart, r; data = methods.data) -> (; f, g, x, lp, gx)

The frame method: at frame position `r` under `chart` and runtime `data`, the frame log density `f` and its gradient
`g`, the model point `x` and the model's log density `lp` and gradient `gx` there ([`frame_density!`](@ref)'s numbers).
"""
function online_frame end

"""
    online_refit(methods, X, GX, w, old; data = methods.data) -> Chart, RefitInfo

The refit method on the window's rows under runtime `data`: model points `X` and the model's gradients `GX`, with
weights `w` (0 for a row that holds no draw). Per effect a weighted least squares for its pseudo-observation's location
`d + beta ⋅ theta` at each candidate of a zoom search for its log scale `rho`; then Batch-and-Match's full step for the
shared values' Gaussian in the new chart. An effect, or the Gaussian, whose fit is not finite keeps `old`'s numbers.
"""
function online_refit end

"""
    online_step_methods(d, chains, rows; settings) -> methods

The warm-up's bookkeeping as ReactiveKernelMethods methods: [`online_segment`](@ref), [`online_ending`](@ref)
and [`online_pooled`](@ref). The segment's gain aims at `settings.target`, the pooled round at its `PooledStep`'s
`target`. It exists once ReactiveKernelMethods and ReactiveKernels are loaded.
"""
function online_step_methods end

"""
    online_segment(methods, lp_now, acceptance, log_step, S, LP, now; in_since = nothing, evidence = false)
        -> (; edge, arrived, inside, most, learn_from, w, log_step)

After a segment, from the chains' current log densities `lp_now`, whose upper quartile is linear in between as
`np.quantile`'s:

- `edge`, the arrival edge ([`arrival_band`](@ref) below the upper quartile), and which chains have `arrived` there;
- which chains are `inside` the bulk, within `settings.bulk * sqrt(d / 2)` of the upper quartile, and whether `most` are;
- `w`, the weights of the window's rows with transition numbers `S` and log densities `LP`: `(S / now)^settings.forget`
  for a row among the latest share `settings.keep` of the `now` transitions, at or above the learning edge
  (`settings.learn`: the bulk's edge or the arrival edge), else 0;
- `log_step`, each chain's log step size for a fresh search: moved by `1.5 (acceptance - target)`, down to
  `log(1e-290)`. The caller applies `online_chart_steps` to chains between searches after a charted segment.

With `evidence`, once more than half of the chains are in the bulk the rows from before that get no weight:
`learn_from` is the first transition still learned from (`in_since` as [`OnlineEnd`](@ref) holds it before the segment
if more than half were in the bulk then, else `nothing`). Evidence that fewer chains gather needs no such bound: it
starts after twice the transitions at which their number formed, and `keep = 0.5` leaves out what came before.
"""
function online_segment end

"""
    online_ending(methods, E, transitions, most, n_in, loss)
        -> (; in_since, ring, losses, mark, since, learned, held_since)

The evidence `E` ([`OnlineEnd`](@ref)) after a segment, without changing `E`: `n_in` chains are in the bulk after it and
`most` says whether they are more than half; `loss` is the chart's worst loss over the coordinates on the segment's new
draws in the bulk when a chart was taken in it, else `nothing`. `ring` holds the last `flat_segments` losses watched,
`losses` how many were watched since the evidence started to count (`in_since`). The rule:

1. From the segment in which more than half of the chains are in the bulk (`in_since`), the loss is watched. Fewer, but
   at least two (a move is judged by paired chains, [`online_learning_shift`](@ref)), start it too once their number has
   not changed for as long again as it took to form: by then the others may never come. If neither holds any more,
   everything is forgotten, and a majority that forms forgets what fewer chains had gathered and starts afresh.
2. The loss watched is the median of the last `flat_segments` losses. Whenever it falls more than `flat_tol` below its
   value at the last mark, the mark moves to now.
3. Learning ends when at least `2 flat_segments` losses were seen and the time since the start has doubled since the
   last mark: no improvement beyond `flat_tol` during the later half of it. The start is `in_since`, or the last move of
   the chains if that came later: the losses before a move no longer count, so the time before it does not either.

A chain outside the bulk does not hold up `learned`, but the entries do not end learning while there is one until the
time since the start has doubled twice since the last mark: on `pilots`, two chains left 70 log-density units below the
others stayed there through 3.9 million gradients of the stream.
"""
function online_ending end

"""
    online_pooled(methods, P, ended, acceptance, step; arrived = trues(length(ended)), member = trues(length(ended))) -> (; settled, P)

One round of the step size without a budget, with the trajectories that `ended` in it, their mean `acceptance` and their
`step` sizes: whether every chain has finished warming after the round, and the pooled state after it (a new
[`PooledStep`](@ref); `P` is not changed).

Each warming chain averages its own implied inverse squared step with gain 0.75. The pool takes reports from chains
within a factor four of the median step; a chain outside adds nothing until it is back and keeps what it gave, and a
median move by that factor restarts the step evidence. The pool settles once its estimate and cluster standard error are
within `tolerance` while the evidence doubled, including each participating chain's transitions on each estimate's own
clock, and then stays fixed. Participating chains, and chains whose own step is at least a quarter of the shared step,
end their warm-up in that round if they are in the bulk (`arrived`); others warm on at their own steps. A chain whose
`member` is false (outside the chart the others sample in) adapts its own step size, gives the pool nothing and does
not end its warm-up.
"""
function online_pooled end

"""
    prewarmup(t::Target, pool; chains = 16, seeds = 1:chains, seconds = 600, max_steps = 1000, states = 4096,
              rounds = 64, data = NamedTuple(), entries = nothing, metric_rank = 8) -> NamedTuple

The first stage (ext/first_stage.jl, ext/first_stage_entries.jl; needs
ReactiveKernelMethods) from the points `pool` (coordinates × points, e.g. draws from the model's prior). `chains`
L-BFGS lanes, from the pool's first `chains` points, run to the pooled MALA level. Then every step is a draw, and a
lane that stays low, or whose log density is not finite, starts again from the pool's next point (no new start once
the pool is used up). Each lane draws
its numbers from its seed in `seeds`, counter-based (lane c's k-th number is number k of `seeds[c]`).
`seconds` bounds the draws part, counted from its start: lanes still running then are returned where they are
(`timed`). `max_steps` bounds an optimizer lane's iterates, `states` the draws' states; `rounds` is how many states one
call of the entries makes. `data` is the entries' runtime data input, which the model's binding takes as
`density(x, data)`, as in the online entries (`NamedTuple()` for a data-free target; a `Target` is bound as the online
entries bind it, with its own data). `entries` reuses compiled entries of the same dimension, chains and pool size.

Returns `x` (coordinates × chains: the warm-up's starting points) with their log densities `lp`, `gradients` (all
the model evaluations, each with its gradient) and `gradients_by_lane`, `new_starts`, `left_below` (the lanes ended
below the level), `below` (every lane handed on below the level: the stage ended it there, its log density is not finite, or it is
still running and has not reached the level since it (re)started; a host may replace such starts), `level` and
`optimizer_level`, `timed`, `status` (0, or 1 if a buffer outgrew its capacity), `calls`,
`seconds`, the entries' last `state`, the `entries` and a first estimate of the `metric`.

The metric uses one endpoint and its saved gradient from each finite lane that completed the two-sided
draw stop. A lane can finish on either side of the level. The estimate excludes optimizer iterates and
unfinished lanes. It contains the fitted `centre`, diagonal `inverse_mass`, up to `metric_rank` scaled
`directions` with their `variances`, and the number of contributing `rows`. Set `metric_rank = 0` for a
diagonal alone. Fewer than two rows give the unit metric. No additional target evaluation is needed.
"""
function prewarmup end

end
