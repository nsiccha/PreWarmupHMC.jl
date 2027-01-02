# PreWarmupHMC

Starting points and a warm-up for Hamiltonian Monte Carlo on hierarchical models. The package needs only the
model's log density and its gradient: no posterior draws to begin with, no second derivatives, and no matrix of the
model's dimension squared, stored or solved. The warm-up and the start are written once, as ReactiveKernelMethods
methods. They run natively in Julia, and the same source is emitted to JAX and to portable C++, which also compiles
to WebAssembly.

This is research code at version 0.1. Its methods are new and not yet written up, and its interface may still
change from one patch version to the next ([CHANGELOG.md](CHANGELOG.md)).

## What it does

- **The start.** Many L-BFGS lanes start from different points, for example draws from the prior, and advance
  together. With `lanes` they move in coordinates in which each effect is measured from where its prior and a
  Gaussian stand-in for the data put it together, in units of how tightly the two hold it. In those coordinates the
  funnel between an effect and its scale is gone wherever the data say something about the effect. With `prewarmup`
  the lanes climb to a level that is pooled over all lanes, and from there every step is a draw. A lane that stays
  low starts again from the next point of the pool.
- **The warm-up that learns its chart.** NUTS chains run in a chart, a map from standard coordinates to the model's,
  which is refitted on the chains' draws as they come in. The chart is per effect, or, when the data hold the effects
  only in combination (a Gaussian process, a random walk), a diagonal plus a few shared directions. Learning ends on
  its own evidence. The step size is then pooled over the chains while they keep their draws, and the run ends once
  the smallest bulk and tail effective sample sizes over all coordinates reach their target and the rank-normalized
  R-hat is below its bound. No number of warm-up transitions or draws is set in advance.
- **The daily update.** When the data grow by a day, yesterday's draws are carried into today's coordinates and
  weighed for today's posterior with Pareto-smoothed importance sampling. When the weights hold, the draws count
  towards today's effective sample size, today's chart is fitted from them, and the chains start from them. When
  they are enough, no sampling is needed at all.

The run is cut into resumable entries: a cold start, a carried start (from yesterday's draws and chart), and a step
from one report point to the next. A host calls the step until it reports `finished`, and it can stop at any call.
Every numeric setting is an input of the emitted entries, and the model data are a runtime input, so one compiled
module serves every dataset of the same model.

## Installation

PreWarmupHMC and several dependencies are outside Julia's General registry. For the versions used by the tests,
clone this repository and instantiate its included environment with Julia 1.10. The environment loads PreWarmupHMC
from the checkout.

```sh
git clone https://github.com/nsiccha/PreWarmupHMC.jl
cd PreWarmupHMC.jl
julia --project=bench/env -e 'using Pkg; Pkg.instantiate()'
julia --project=bench/env
```

In your own environment, use ReactiveKernels 0.2.438 or later in the 0.2 series and ReactiveKernelsPPL
0.2.150 or later in the 0.2 series. The warm-up, first stage and daily update also need ReactiveKernelMethods
0.1.99 or later in the 0.1 series. Load the extension with
`using PreWarmupHMC, ReactiveKernels, ReactiveKernelMethods`. `lanes` runs in plain Julia without that extension.
The [manifest](bench/env/Manifest.toml) gives the Git URLs and package subdirectories. Keep ReactiveKernels,
ReactiveKernelsDistributionKernels and any exporters you use (ReactiveKernelsJAX for JAX, ReactiveKernelsCpp
for C++ or WebAssembly) on the same commit of [ReactiveKernels.jl](https://github.com/nsiccha/ReactiveKernels.jl).

The first use of each warm-up entry includes compilation. If you run many fits with the same package versions,
you can build the shared part once in the extension's package image. Add the following setting to
`LocalPreferences.toml` beside the environment's `Project.toml` that lists PreWarmupHMC.

```toml
[PreWarmupHMC]
precompile_workload = true
```

The workload is off by default. In the 0.1.18 measurements on one thread of a loaded host, it reduced the time
to build all entries for the first model from about thirteen minutes to two. Building the image took 35 to 40
minutes and 15 GB of memory. Changing PreWarmupHMC or a dependency rebuilds the image.

Gradients are taken with Enzyme. The tests run with the `dogfood` branch of
[nsiccha/Enzyme.jl](https://github.com/nsiccha/Enzyme.jl), which carries repairs that no registered Enzyme release
has yet, on Julia 1.10. `bench/env` is that environment: its `Manifest.toml` pins every unregistered package at the
commit the tests ran against.

## A model

A model is a ReactiveKernelsPPL program together with its cells: which arrays are effects, and which model values
give their prior location and the logarithm of their prior scale.

```julia
using ReactiveKernels, ReactiveKernelsPPL, PreWarmupHMC

eight_schools = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(5)
    theta[axes(y, 1)] .~ Normal.(mu, tau)
    y .~ Normal.(theta, sigma)
    theta_ls = log(tau)
end
y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]
binding = eight_schools(; sigma) | (; y)
plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
built = build_kernel(plan)
cells = (theta = (location = :mu, log_scale = :theta_ls, target = 1.0),)
target = Target(built, plan; cells)
```

`target = 1.0` says that the program writes the effect itself (centred), `0.0` that it writes
`(effect - location) / scale` (non-centred). A location, log scale, or declared `centre_features` entry may be a
scalar, a real array with the cell's effect count (read column-major), or a plate-member vector of real arrays
(uniform or ragged, concatenated in member order and column-major within each member). `Target` checks cell
specifications, endpoint shapes, and structural effect reads before compiling the model's gradient. A cell with `coupled = true` says that the data hold its effects only in
combination; the warm-up's chart then has shared directions for it. A model whose observation noise is a parameter
names the model value that is the logarithm of the noise scale: `Target(built, plan; cells, noise_log_scale =
:sigma_ls)`. A model whose parameters are all shared, such as a pooled regression, takes `cells = (;)` (or `nothing`, as
BayesianRegressionModels' `rk_centering_cells` gives for it): its chart is then the Gaussian of those parameters
alone.

`Target` checks the model layout immediately. It prepares gradients on first use, which can take minutes.
Chart sampling checks its memory budget before this step. To compile immediately and see the phases, use
`with_progress(node -> Target(built, plan; cells, prepare = true, progress = node), :state; description = "Model")`.

## The lanes

```julia
x0 = randn(length(target.names), 32)   # one lane per column, in the model's unconstrained coordinates
ends = lanes(target, x0)
ended(ends)                            # which lanes ended by themselves
```

A lane's `status` says how it came out:

| status | meaning |
| --- | --- |
| `:gain_below_tolerance` | ended by itself: a step gained less than 2.2e-9 of the log density |
| `:gradient_below_tolerance` | ended by itself: no entry of the gradient in the lane's coordinates exceeds 1e-5 |
| `:no_step_gains` | stopped: no step length along either direction gains |
| `:nonfinite_start` | never moved: the log density or its gradient is not finite at the starting point |
| `:nonfinite_coordinates` | stopped: the lane's coordinates are not finite under the round's stand-ins |
| `:still_moving` | had not ended when a round limit set by the caller was reached |

The named choices of `lanes` (`coordinates`, `metric`, `search`, `rescue`, `max_rounds`, `tasks`, `record`) are in
its docstring. The lanes of a round are shared out over `Threads.nthreads()` tasks, and the result is the same for
every number of tasks. Nothing in the package draws random numbers of its own: starting points and seeds come from
the caller.

## The warm-up

For a coupled cell, the default few-directions chart learns how its conditional centre bends with the shared
parameters. With `centre_candidates = :model` (the default), it considers each named scalar or cell-length vector
in the model that reads only shared coordinates, data or effects in earlier levels. It also considers
the log of each such value the model graph proves positive. The graph supplies the values and their first derivatives.

To keep a quantity in every fit, declare it in `centre_features`. To restrict the optional terms, name them in
`centre_candidates`. For example, if a model defines a coupled cell `effects` along with `curve`, `interaction` and
`rate`, the following cell always uses `curve` and lets the chart choose from the other two (using its own variable
name `coupled_cells` so the eight-schools `cells` above stays unchanged):

```julia
coupled_cells = (effects = (location = 0.0, log_scale = :effect_log_scale, target = 0.0,
                            coupled = true, centre_features = (:curve,),
                            centre_candidates = (:interaction, :rate)),)
# that model's target: Target(built, plan; cells = coupled_cells)
```

Each feature is scalar or has its cell's effect-vector shape. It may read data, shared parameters and other cells'
effects. The sampler rejects terms that depend on the cell's own effects. Define products explicitly in the model.

The few-directions chart maps cells in dependency order. If a feature of cell B reads effects of cell A, the
chart maps A first and uses its model values to compute B's centre. Declaration order is irrelevant. Cells
whose effects no feature reads share the last level. Each level fits its own directions. The sampler rejects
cycles and names the cells and features involved.

A cell that is not coupled may declare `centre_features` too (0.1.52). Correlated subject effects written with an
LKJ Cholesky factor `C` need it. Effect `k` is `mu_k + tau_k * (C[k, k] * z_k + ...)`, and its cell's location and log
scale can read only shared values. So name each effect's cross term in the model and give it to the effect's cell:

```julia
cross3 = tau3 .* (C[3, 1] .* z1 .+ C[3, 2] .* z2)     # in the model
# ... z3 = (location = :mu3, log_scale = :ls3, target = 0.0, centre_features = (:cross3,)), ...
```

The chart is then the per-effect Gaussian in levels (`FewChartFamily(0)`, no directions), at target acceptance 0.8.
`bench/correlated_effects.jl` measures it against the same cells without features.

For a single matrix prior with groups in rows and terms in columns, use one entry per column.
For example, name the second term's cross term `cross2 = (tau[2] * C[2, 1]) .* z[:, 1]` in the model.
Both `Target` and `online_rkppl_model` then take

```julia
matrix_cells = (z = (location = 0.0, log_scale = :ls, target = 0.0,
                     columns = ((;), (centre_features = (:cross2,),))),)
```

The empty entry leaves the first column without declared features. The second column uses the first
column's mapped effects. Each feature can be a scalar or supply one value per row. In a plate, each
member must have the declared number of columns. Its row count may vary. Supply a vector of row
vectors in member order or their concatenation. Use `online_rkppl_data(model, plan)` to check the
width when changing bindings. The matrix keeps its one prior, names and packed order. Location and
log scale still apply to the whole matrix and may read only data and shared parameters. Declare
features at the site or in `columns`. The same dependency checks apply to columns.

For repeated native pullbacks of ragged column features, the Enzyme build in `bench/env`
reuses the references saved for the reverse pass. Older builds without the
`tracked_tape_pool` repair can allocate on every pullback even when the row sizes stay fixed.

Both explicit tuples establish the order. The automatic pool can also put uncoupled cells that declare no features
first when a candidate reads their effects. It skips unresolved reads and never uses effects of the same or a later level.
The candidate tuple adds no logs. To keep the linear centre, set `centre_candidates = :none` and omit
`centre_features`.

At each refit the chart trains on odd chains and scores on even chains, then swaps the groups. For each cell it
adds the candidate that most reduces held-out centre loss, stopping when none improves it by at least 1%.
`PreWarmupHMC.FewChartFamily(8; centre_slots = 8)` allows eight slots per cell. Declared terms count first and
are always retained, even if they exceed the limit. The search compares the entire pool in blocks of eight
before choosing each term. Above 16 offered and declared slots combined, candidate charts keep the original
slot IDs alongside their fitted slopes. They query the model one point at a time during each block scan.
A wider pool can take longer to score. With more than 16 candidates, the sampler refuses `centre_slots`
above 16 so the two validation folds cannot reserve space for the whole pool. The limit leaves all declared
terms in place.

The resumable entries fit chart candidates without the newest segment, then compare them on that segment.
They check changes in shared positions and gradients, using independent chains to measure uncertainty.
Material movement resets the plateau clock. Checking shared-coordinate stability needs at least two
contributing chains. The learning cap still ends learning without claiming it settled. A chart stays frozen
throughout the retained stream, which ends on ESS and R-hat thresholds. The first chart must match or improve
the diagonal benchmark's loss on the newest segment.

The resumable entries adapt a diagonal and up to eight directions in the coordinates NUTS uses.
Set `OnlineSettings(metric_rank = 0)` for a diagonal alone. A first stage can supply its estimate
with `online_start(entries, stage.x; metric = stage.metric)`. Otherwise the estimate comes from
the finite starts and their gradients. The sampler fits candidates on earlier bulk rows and uses
the latest segment to compare them with the current metric and the unit metric. Each time the
frame or metric changes, it searches for step sizes again. The sampling stream keeps both fixed.
A saved chart starts with its own diagonal and no directions. If it fails its checks, the sampler uses
the cold start's metric.

```julia
using ReactiveKernelMethods

model = PreWarmupHMC.online_rkppl_model(built, plan; cells)
entries = PreWarmupHMC.online_entries(model; chains = 16)
seeds = Int64.(1:16)                   # one per chain; a chain's numbers are counter-based in its seed

function warmup(entries, seeds, state)
    draws = Matrix{Float64}[]
    while true
        state, reports = PreWarmupHMC.online_step(entries, seeds, state)
        push!(draws, reports.kept_X[:, 1:reports.kept_count])   # the draws kept in this call, one a column
        reports.finished && return state, reduce(hcat, draws)
    end
end
state, draws = warmup(entries, seeds, PreWarmupHMC.online_start(entries, x0[:, 1:16]))
```

To reuse the rolling window and saved draws, give the run its own entries and change `online_step` above to
`online_step!`. The slice of `kept_X` already copies the draws to keep. The call consumes the state and can
reuse other report arrays on the next call. Save a checkpoint between calls and resume from it if a call
fails. Use the original `online_step` when you need independent states. The WarmupHMC chart route reuses
the arrays automatically, including when chains run in groups.

With grouped entries, `online_coordinate!` applies the same updates after the groups join. For C++ and JAX,
see the docstring of `PreWarmupHMC.online_barrier_entries` and the [JAX host helper](python/history.py).
For WebAssembly, `online_wasm_sources(dir, entries; staged = true)` includes the
[browser helper](js/history.mjs). Both helpers write the batch before a refit or convergence check reads it.

Inside the loop, `PreWarmupHMC.centre_picks(model, reports)` gives each cell's proposed names at a refit,
even if the sampler rejects the chart. With candidate slots it returns `nothing` between refits.
`PreWarmupHMC.centre_picks(model, state.control)` gives the names with nonzero coefficients in the active chart.
Regenerate emitted entries and start a fresh state when upgrading to automatic centres. The learning window
now records chain identifiers and the trace appends candidate indices after its scalar fields.

Each call's `reports` also hold `progress`, `learning` and the latest diagnostics. The last look's estimates are
`state.ess_bulk`, `state.ess_tail` and `state.rhat`. For all kept draws, `state.n_kept_divergent` counts divergences
and `state.kept_divergent` gives the counts by chain. These include draws beyond the common cut used for
completion. The separate `state.n_divergent` counts divergences during learning and warm-up.

At the end `state.X` holds
the chains' last positions and `state.next_control` a chart refitted on the kept draws, which
`PreWarmupHMC.carried_start` takes to start the next run from where this one ended. The settings, their defaults and
what each does are in the docstrings of `PreWarmupHMC.OnlineSettings`, `PreWarmupHMC.default_settings` and
`PreWarmupHMC.online_entries`. The daily update is `PreWarmupHMC.daily_weigh`, `PreWarmupHMC.draws_start` and
`PreWarmupHMC.daily_result`; the first stage is `PreWarmupHMC.prewarmup`.

How well would a chart fit a posterior you already have draws of? `PreWarmupHMC.draws_chart(entries, D, GD)` fits
one from draws `D` and the gradients `GD` at them, and `PreWarmupHMC.frame_draws(entries, fit, D_held, GD_held)` maps
held-out draws and their model gradients into the chart's frame without evaluating the model. It returns the frame
positions `R`, frame gradients `G`, `holds`, and the per-coordinate standard score-matching `loss`
(`mean((z_i + g_{z,i})^2)` in model coordinate order, `0` for a standard normal, scored under `fit`'s installed metric,
or unit mass when a bare `control` is passed). `PreWarmupHMC.frame_loss(R, G; inverse_mass, metric_valid, directions,
variances, centre)` (or `frame_loss(R, G, metric)`) re-scores the mapped `(R, G)` under any diagonal or low-rank metric
in `O(d k M)`, or scores raw `(D, GD)` without a chart. The 3-argument `PreWarmupHMC.frame_draws(entries, control, D)`
form remains for compatibility and returns `R`, `holds`, and the two covariance condition numbers
(`PreWarmupHMC.draws_condition`).

To measure the scale left in each coordinate, even with fewer draws than coordinates, use

```julia
fit = PreWarmupHMC.draws_chart(entries, D, GD; metric = :diagonal)
state = PreWarmupHMC.carried_start(entries, fit)
```

`fit.frame_sd` gives sample standard deviations of frame positions in the fitted frame. `fit.inverse_mass` is the
gradient-aware balanced diagonal `sd(r) / sd(g)` (sharing the online diagonal rule, without an additive `1 / n_eff`
floor), reusing the chart map's frame gradients at zero extra density cost. Each coordinate with positive finite
spread in both frame position and frame gradient (when `n_eff > 1`) contributes to `fit.metric_usable`; invalid
coordinates keep one and have `fit.metric_valid[i] == false`.
`state.metric_applied` counts corrections actually installed. The chart and `state.inverse_mass` stay fixed
from step-size search through sampling. Passing only `fit.X0` and `fit.control` drops the correction.

With a native target, `entries = PreWarmupHMC.online_entries(t; chains, rows)` defers setup until first use.
Fitting and mapping saved draws prepare only the refit, map and validity check. Use the same `entries` to sample
later. The first step, grouped run or explicit read of `entries.bindings` prepares the sampler. When timing scoring,
include construction, fitting and mapping.

### Sizing a chart run

The sampler checks its array budget automatically. For a preview before gradient preparation, use
`PreWarmupHMC.chart_memory(built, plan; cells, chains, groups = Threads.nthreads() > 1)`
or reuse the target you plan to sample.

```julia
chains = 16
settings = PreWarmupHMC.default_settings(t; chains)
budget = 16 * 2^30  # example sampler allowance in bytes
estimate = PreWarmupHMC.chart_memory(t; chains, settings, groups = Threads.nthreads() > 1,
                                    memory_limit_bytes = budget)
@show estimate.fits estimate.rows estimate.estimated_bytes estimate.feasible_rows
@show estimate.candidate_count estimate.active_width estimate.dominant estimate.minimum_bytes estimate.alternative
```

Pass the same `memory_limit_bytes` to `online_entries` or `completion_warmup_mcmc(...; adaptation = :chart)`.
Omitting it uses half the available memory. Leave room for the model, compilation, the first stage and returned
draws. The default `window = 0` requests up to 16,000 position and gradient rows across all chains. New runs
may take fewer. Use `PreWarmupHMC.default_settings(t; chains, window = estimate.rows)` to repeat a size that fits.
The sampler checks explicit sizes and saved states without shortening them. A resumed `checkpoint_dir` run keeps its
saved window: only an explicit `memory_limit_bytes` refuses it. Without one it resumes, with a warning if the window
needs more than all the memory that looks available. The sampler reports the chosen window in
`entries.rows` and `completion.chart.window`. For saved draws pass `saved_rows = size(D, 2)` to the estimate.

Targets with more than 64 coordinates outside cells now default to a compact chart. It uses projected slopes
and a diagonal plus eight learned directions for the shared Gaussian. The fit still uses every coordinate.
Regenerate emitted entries and refit older wide controls from saved draws. Since 0.1.84 the sampler writes schema 4
checkpoints and also reads schema 3. To fill the new log-density store, resuming an unfinished schema-3 run
evaluates the density once per stored draw. Finished saves keep their original chain selection.
The sampler verifies the centre terms, assignments and dependency levels.
Resume earlier schemas using the release that wrote them.
An unfinished run also needs the NUTS tree layout it was saved with. ReactiveKernelMethods 0.1.91 and 0.1.99 changed that
layout, so finish a run saved before either of them with the versions of both packages that saved it. A run that 0.1.84 or
earlier saved under ReactiveKernelMethods 0.1.99 must also be finished with those two: 0.1.98 misreads it without an error.

## With WarmupHMC

With [WarmupHMC](https://github.com/nsiccha/WarmupHMC.jl) 0.3.45 or later loaded as well, its quorum sampler runs this
package's route, the first stage and then the warm-up above, and returns what it returns for its own adaptation:

```julia
using WarmupHMC, Treebars, Random

rngs = [Xoshiro(i) for i in 1:16]      # one per chain; the same RNGs give the same draws
(; results, completion) = WarmupHMC.completion_warmup_mcmc(rngs, target; adaptation = :chart, init = x0)
completion.n_completed, completion.ess_bulk, completion.lockstep_gradient_calls
```

`init` holds the first stage's starting points, one a column and at least one a chain. Each counted chain's result
holds its draws (`posterior_position`), their gradients and log densities, and its bulk ESS per coordinate.
`completion` adds the run's ESS, R-hat, chart and each chain's status. Its `divergent_fraction` counts divergences
among returned draws. When the run ends on evidence above `warn_divergent_fraction` (default `0.01`), it logs a
warning and sets `completion.selection_warning`. Pass `1.0` to silence it. The threshold does not affect the draws
or when the run stops.

The route counts the warm-up in lockstep (`lockstep_gradient_calls`, with `chains` gradients a round).
WarmupHMC's `gradient_calls`, which counts actual gradient requests, is `nothing`. `min_completed` sets how many
chains must count. The route takes `settings`, `family` and `first_stage`, WarmupHMC's checkpoint keywords (below) and its
`max_admitted_log_mass_gap`. WarmupHMC's own keywords that the route cannot honour, such as `n_draws` or `callback`,
are refused by name.

### What kept the chains running?

The sampler checks the smallest bulk and tail effective sample sizes (ESS) across coordinates. Even when both
reach `settings.ess`, the largest R-hat must fall below `settings.rhat` for the counted chains and then for all
admitted chains with at least eight kept draws. A lagging chain can delay completion. Lowering `ess` alone
may save no draws.

ReactiveKernelMethods 0.1.96 introduced split-chain ESS with all available lags. PreWarmupHMC 0.1.86 requires
this rule. Older versions could also use it, depending on the resolved dependencies.

Bulk ESS uses rank-normalized draws.
Tail ESS takes the smaller of the two ESS estimates for indicators of draws at or below the 5th and 95th percentiles.
Ranks and percentiles use all draws in the check. Splitting drops the middle draw of an odd-length chain.
Each half needs five draws, so with eight or nine stored draws per counted chain R-hat can be finite while
both ESS values are NaN. A check on those draws cannot end the run. The same draws may now pass at a different
check than under the previous ESS rule.

A chain can settle in a minor mode and keep as many draws as the others. Since 0.1.84 each check estimates
the mass of the region each counted chain explores. It uses the common prefix of stored draws. The score adds
the mean log density to a bias-corrected estimate of log volume from the marginal standard deviations.

- The reference is the highest score with a standard error. Without a reference, all chains pass the mass test.
  A chain with an error is excluded only if its gap exceeds both `max_admitted_log_mass_gap` (default 25 nats)
  and four combined standard errors. For a score without an error, exclude only when
  `reference_log_mass - 4 * reference_log_mass_se - log_mass_ceiling` exceeds the cutoff.
  Unscored chains pass this test.
- If fewer than `min_completed` counted chains would remain, the check cancels all mass exclusions and tests
  the original set. By default this safeguard uses half the requested chains rounded up. The final quorum
  defaults to one. A lagging chain can still delay completion through the second R-hat test.
- The exclusions apply to both R-hat tests, ESS, full confirmation and the results. Inspect
  `completion.omitted_chain_indices` and `completion.chains[i]` for the scores and `stuck_reason = :low_mass`.
  The sampler warns about these exclusions when it ends on evidence. The score ignores correlations and can
  exclude a real mode. Set `max_admitted_log_mass_gap = Inf` to disable the mass test alone.

Routine checks use up to `settings.capacity` draws per chain, keeping every second draw when full, then every
fourth and so on. A passing subset can hide disagreement in the intervening draws. Before declaring success,
the chart sampler checks the **complete prefixes**. It uses the first `cut` draws of each counted chain for ESS
and R-hat, then the first `cut_all` draws of each eligible chain for the second R-hat. Each cut is the shortest
length in its group. If confirmation fails, sampling continues. To limit repeated scans, the next confirmation
waits for at least one eighth more kept draws in total and another passing routine check.

Read `completion.ess_bulk`, `ess_tail`, `rhat` and `rhat_all` for the full results. `criteria` reports each
test and whether the inputs were finite (`finite`, `finite_all`). A failed test is `false`, a skipped one is
`nothing` and unavailable numbers are `NaN`. `evidence_met` reports full agreement. Success also requires
the routine check and the requested quorum. `kstride` gives the spacing in the store and `stored_cut` and
`stored_cut_all` give the stored lengths for those prefixes. `validation.rejected` counts rejected confirmations
and `validation.last_failure` holds the most recent one, or `nothing`.

`completion.checks` and live progress describe the routine checks. `n` counts those checks, including a final
one on request. Confirmation does not add another check.
`first_ess` is the first check number (starting at 1) that met both ESS targets, or `nothing` if none did.
Of the checks meeting both targets, `waiting_for_rhat` counts those that failed the counted chains' R-hat test
and `waiting_for_rhat_all` counts those that passed it but failed the second test. ESS can fall again, so later
checks can miss both counts.

For a smoke test with four RNGs, pass `settings = PreWarmupHMC.default_settings(target; chains = 4, ess = 40.0, rhat = 1.05)`.
This accepts weaker agreement than the default 1.01. Keep the inference criteria for real fits. To limit sampling
time, pass a `stop_requested` predicate. The sampler polls it before each online step after setup. If stopped
before meeting the evidence, it throws `WarmupHMC.CompletionQuorumError`. Inspect `err.outcome.completion.checks`
for diagnostics. Before the first check all counts are zero. Any partial draws belong to an incomplete run.

### Resuming a stopped run (0.1.47)

Pass `checkpoint_dir` to keep a stopped or killed run, and `resume = true` to continue it:

```julia
deadline = time() + 5400
try
    WarmupHMC.completion_warmup_mcmc(rngs, target; adaptation = :chart, init = x0, checkpoint_dir = dir,
                                     checkpoint_interval = 600, stop_requested = () -> time() >= deadline)
catch err
    err isa WarmupHMC.CompletionQuorumError && err.outcome.completion.stop_reason === :stopped || rethrow()
end
# later, in a new process: the same target, and the same `settings` and `family` if any were passed
(; results, completion) = WarmupHMC.completion_warmup_mcmc(rngs, target; adaptation = :chart,
                                                            checkpoint_dir = dir, resume = true)
```

The sampler saves `dir/cp_latest.jls` after the chains start, when learning ends, before the call that honours
`stop_requested`, every `checkpoint_interval` seconds if given, and when the run ends. Each save replaces the file
in one rename. A resume reads no RNG and runs no first stage. Its draws, checks and gradient counts are those of
one call that was never stopped, because every chain's variates are counted from its seed. After a kill, the work
since the last save is done again, with the same result. The resume refuses a different number of chains, a target
with other coordinates or cells or another log density at a saved point, and other `settings` or `family`. The
resume applies its own `min_completed`, `max_admitted_log_mass_gap`, `warn_divergent_fraction`, `stop_requested` and
`checkpoint_interval`. A
finished run's save returns its outcome again. A compatible older finished save without confirmation is
checked on its saved draws. If they fail, the sampler throws `CompletionQuorumError` with
`stop_reason = :diagnostics_unmet`. That save has no pre-finish state to continue from.

As with WarmupHMC, a directory that holds checkpoints needs `resume = true` or `overwrite = true` (the latter
deletes them once the fresh run has started). `completion.checkpoint` reports the directory, whether the call
resumed, its number of saves and the seconds the run took before it resumed. A save holds every kept draw, so it
grows with the run. Choose the interval with that write in mind. Saves happen only between calls of the entries.
A slow learning call can postpone the next save beyond `checkpoint_interval`, so a kill can repeat it. Compare
`completion.time.segment_ends` with the interval.

### Starting from saved draws

To start from an existing fit instead, pass its draws (one a column) and, if you have them, the gradients at them:

```julia
(; results, completion) = WarmupHMC.completion_warmup_mcmc(rngs, target; adaptation = :chart, draws = (; D, GD))
completion.chart.source      # :draws, :cold_fallback if the fitted chart does not hold the starts, :none without a chart
```

The sampler skips the first stage, fits the chart and diagonal from the draws, resamples starts evenly and
adapts only step sizes. `completion.chart.draws` reports `frame_sd`, `metric_valid`, `metric_usable`,
`metric_applied` and the installed `inverse_mass`. If fitting fails or the chart cannot hold the starts, the
sampler warns, discards the correction (the reported `inverse_mass` is then all ones) and learns a chart from
those starts during warm-up.

Both this route and `PreWarmupHMC.draws_start` default to `metric = :diagonal`. Seeded trajectories can change.
For unit mass in a valid chart pass `draws = (; D, GD, metric = :unit)` or use
`draws_start(entries, D, GD; metric = :unit)`. The lower training thresholds also apply to saved draws.
A failed fit uses the cold start metric even with `metric = :unit`.

### Watching chart completion (0.1.24)

Pass a [Treebars](https://github.com/nsiccha/Treebars.jl) parent to see the current phase and latest numbers.
For a host that needs every check, pass `on_progress` with or without a display. Both are off by default.

```julia
using Treebars

last_check = Ref{Any}(nothing)
function observe(event)
    if event.look === nothing
        @info "Sampler phase" phase = event.phase
    else
        last_check[] = event.look
    end
end
outcome = with_progress(:state; description = "Fit") do parent
    WarmupHMC.completion_warmup_mcmc(rngs, target; adaptation = :chart, init = x0,
        progress = parent, description = "Chains", on_progress = observe)
end
```

The sampler updates one child of `parent` in place. The title defaults to `"MCMC"`. Use `Treebars.render_text(parent)`
to inspect a live state tree. The observer receives immutable named tuples synchronously.

- A phase starts with `event.look === nothing`. In order, `event.phase` is `:first_stage` (or `:preparing_draws`
  with saved draws), `:building_entries`, `:starting`, `:learning`, `:stream`, then `:results`. A successful start from a
  fitted chart skips learning. An early stop can skip sampling. Each phase names the work in progress. Julia can
  spend minutes compiling a function on its first call, even after `:building_entries`. The counters for a phase
  update when calls return.
- Each new diagnostic check during `:stream` supplies `event.look`, including a check on the final step. Read `cut`
  draws per counted chain, `n_counted`, `n_warming`, `ess_bulk`, `ess_tail` and `rhat`. The cost
  `online_lockstep_gradient_calls` covers chart learning and sampling, excluding initialization and result
  evaluation. The remaining fields follow `online_step`'s `look_row`. `rhat_all` measures agreement across chains
  with enough draws, and `z_agree` measures agreement with carried estimates. An unevaluated diagnostic is `NaN`.
  `low_mass` (0.1.84) names the chains this check left out for their mass.
- `look.divergences` (0.1.67) counts the kept draws that diverged, over two sets. `common` holds the first `cut` draws
  of each counted chain (`chains`), which the results would hold if the run ended there: `n_divergent` of `n_draws`,
  and `divergent` by counted chain. `all` holds every kept draw: `n_divergent` of `n_draws`, with `divergent` and `kept`
  by chain. A chain that runs ahead of the others weighs more in `all`. In `common` every chain has `cut` draws.

The tree shows both sets in its `divergences` line after every sampling call, not only at checks:

```
divergences: — common cut 9 of 60 (15.0%): first 20 draws of 3 counted chains, 2 to 4 a chain, median 3 · all kept 9 of 75 (12.0%): 10.0% to 16.0% a chain, median 10.0%
```

A high median means the chains share the problem. A high maximum over a low median points to single chains. A resumed
run shows the line for its saved draws before its first call. To count, a chain must pass the mass test and keep
at least 8 draws and at least half the median chain's number. Without any counted chains the line reports no
common cut. Both the cut and the counted chains can change between calls. To stop the run use `stop_requested`
with `on_progress`.

The sampler ignores observer return values and propagates observer errors. Keep observers quick. To request an
early stop, use `stop_requested = () -> ...`, polled before each online step after setup. A Treebars interrupt
can feed that predicate explicitly. The windowed sampler's `callback` doesn't apply here.

### A run without a chart

Learning takes a chart only if every chain in the high-density region (the bulk) sits in it and its worst loss on new
draws is no higher than the plain diagonal's. If it refuses every chart, the run samples in the model's own coordinates.
Such a run (0.1.81) has `completion.chart.source === :none`, whatever it started from, and warns when learning ends:

```julia
if completion.chart.source === :none
    @show completion.warmup.learning.refused
end
```

`refused` describes the last chart fitted: the `transitions` at which it was fitted and the `reason`. For
`:chains_outside`, `chains_outside` of the `chains_in_bulk` did not sit in it. For `:worse_loss`, `loss` and
`diagonal_loss` are the two worst losses, and `parameter` and `diagonal_parameter` name where each occurs.
`:loss_not_finite` means the chart's loss was not a finite number, and `:no_draws` that no chain in the bulk had new
draws to compare on. `refused` is `nothing` if there were too few draws to fit any chart, or if the run was
saved before 0.1.81. The Treebars `learning` line says the same while the run is going. A run stopped before it had a
chart also reads `:none`, without the warning.

### Why are chains still warming?

If a fit stops before its first draw, check `err.outcome.completion.warmup` on the
`WarmupHMC.CompletionQuorumError`. A returned fit has the same field on `outcome.completion`.
Treebars updates this snapshot in place, even when `completion.checks.n` is zero. Warm-up
updates do not trigger `on_progress` or change the meaning of its `look`.

```julia
w = err.outcome.completion.warmup
@show w.learning w.stage
if w.stage === :pooling
    @show w.pool.step w.pool.change w.pool.twice_error w.pool.limit
end
for (i, chain) in pairs(w.chains)
    chain.reason === :ready || @show i chain
end
```

- `learning.status` is `:learning`, `:evidence` (learned), `:cap` (frozen at the limit) or
  `:draws` (learning skipped). Compare `transitions` with `cap`. The stage advances from
  `:learning` to `:waiting_for_reports` until a warming trajectory ends.
- While learning, the rest of `learning` (0.1.61) says what its end waits for, from the state
  the step's own rule left. `segments` have run and `chains_in_bulk` were in the high-density
  region after the last one. `watched_from` is the transition from which losses count
  (`nothing` until enough chains are in the bulk). `moved_at` is the last transition at which
  the chains' positions or gradients shifted: a move restarts the count, so learning needs
  `losses_needed` (twice `settings.flat_segments`) `clean_losses` after it. `mark` and
  `mark_at` are the last loss improvement, which the time since the start must then double.
  `recent_losses` are the last `flat_segments` losses watched, oldest first (zeros before any).
  `charted` says whether the run has a chart yet, and `refused` why the last one fitted was not
  taken (see [above](#a-run-without-a-chart)).
  `refit_at` is the last refit and `progress` the step's own fraction, 1 once learning has ended.
  Rising losses alone can satisfy the test for lack of improvement. Each advance of `moved_at`
  restarts the count of clean losses. Learning can still reach the cap before the test passes.
- During `:pooling`, inspect both `pool.metric` and `pool.step`. Each gives `reports`,
  `required` and `met`. For example, 32 step reports with 46 required means the step last
  moved at report 23. Another movement can raise the goal. A restart resets the step
  count, while the metric count continues. A missing goal means there is no reference yet.
- `steady` checks the log step change against `limit = log(settings.tolerance)`.
  `enough` requires at least two chains with positive weight (`contributors`). Then
  `precise` checks twice the standard error against the same strict limit.
  `chains[i].participating` says whether chain `i` took part in the latest pool test.
  Among participants, `metric_lag` or `step_lag` explains a warm-up reason of `:lagging`.
  `completed` counts warm-up transitions. A chain can retain weight after leaving the pool.
- At `:settled`, the shared step is fixed. Each remaining chain needs chart membership,
  arrival in the high-density region (`in_bulk`) and eligibility for the shared step
  (`step_ok`). Read `reason` for `:outside_chart`, `:outside_bulk` or `:step_too_small`.
  A chain that joined after the test (`:joined`) must wait for another batch.
  At `:complete` every chain has ended warm-up. Draw diagnostics and quorum still apply.

The immutable snapshot keeps only the latest state. `pool` is `nothing` outside `:pooling`
and an inapplicable or unevaluated test gives `nothing`. Checkpoints remember membership
at the test. Resuming a compatible older save can show `:unknown` until the next test.
The existing omission reasons on `completion.chains` are unchanged.

### Where did the time go?

`completion.time` (0.1.61) counts the calls and wall-clock seconds by kind, and the Treebars
`time` line shows the same account after every call. `target` prepares the target's
derivatives, which compile on first use in each process. `first_stage`, `entries` and
`start` prepare the run. `first_step` is a process's first, compiling call of the step entry.
While learning, a call runs `settings.rounds_per_batch` rounds of every chain (`rounds`), and
the call that completes a segment also updates the window, refits the chart when due, fits
the metric, adapts step sizes and evaluates the end rule (`segment_ends`). That extra work is
roughly the mean `segment_ends` call less the mean `rounds` call. `stream` counts the calls
after learning, and `saves` counts checkpoint writes. Checkpoints keep the account, so a resume
continues it. A save from before 0.1.61 has no account, so it starts after
`checkpoint.elapsed_before`. The account excludes evaluating results at the end.

A run on a fleet host has no terminal. Follow its tree from another shell with Treebars'
`snapshot_progress(parent, "fit.progress") do ... end` around the call with `progress = parent`.
The file keeps the last `learning`, `warming`, `divergences` and `time` lines after a kill. `on_progress`
receives only phases and draw checks. A logger that drops events within a minute can leave
`:building_entries` as the last line of a resumed run that has been learning for hours.

## Emitted code

Add ReactiveKernelsCpp to your project and load it before requesting C++ or WebAssembly sources.
To export the example's `HalfCauchy` prior or a scalar `HalfNormal` prior, use
ReactiveKernelsDistributionKernels 0.1.58 or later in the 0.1 series. For the closed `model`
built above, `prepare = false` skips preparation for native calls.

```julia
using PreWarmupHMC, ReactiveKernels, ReactiveKernelMethods, ReactiveKernelsCpp
import Eigen_jll

model = PreWarmupHMC.online_rkppl_model(built, plan; cells)
E = PreWarmupHMC.online_entries(model; chains = 16, prepare = false)
cpp = ReactiveKernelMethods.cpp_source(E.step; bindings = E.bindings)
bundle = PreWarmupHMC.online_wasm_sources(mktempdir(), E)
eigen_headers = joinpath(Eigen_jll.artifact_dir, "include", "eigen3")
```

`online_wasm_sources` writes sources for the browser entries and their bindings. Build and deploy them together.
Entries that fit charts use Eigen for matrix operations. Compile their C++ with Eigen's headers on the include
path (for example, pass `-isystem` followed by the value of `eigen_headers`).
These entries have no plain C export.

To emit the cold start, carried start or step to JAX, add ReactiveKernelsJAX to your project and import it
before calling `jax_source`. The test environment already includes it. For the step, pass the fixed inputs as data.

```julia
import ReactiveKernelsJAX
jax = ReactiveKernelMethods.jax_source(E.step; data = keys(E.inputs))
```

In the 0.1.82 comparison on a toy model, a complete C++ step run agreed with Julia within 6e-12 and
1,277 WebAssembly outputs agreed within 4e-11. JAX finished in the same 40 calls as Julia, with seven
calls checked value by value within 4e-12. These measurements describe that release.

The ESS and R-hat that end a run, and the Pareto smoothing of the daily update, are ReactiveKernelMethods'
(`worst_ess_rhat`, `psis_log_weights`).

## Tests

```sh
julia --project=bench/env test/runtests.jl
julia -t 8 --project=bench/env test/runtests.jl     # also checks 1 against 8 threads
```

The tests compare one L-BFGS lane step bit for bit with its plain Julia implementation. They check the
resumable warm-up against recorded streams and exercise the first stage and daily update on models with
exact gradients. With a C++17 compiler they also compare compiled starts, frame transformations and parts
of the warm-up with Julia. The complete compiled step comparison runs separately.

## Licence

MIT ([LICENSE](LICENSE)). Some routines follow other projects' code step by step: LineSearches.jl, SciPy, BlackJAX,
NumPy and batched-nuts. The tests use recorded values from MCMCDiagnosticTools.jl for ESS, NumPyro for
split R-hat and arviz-stats for Pareto smoothing.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists what, where, and under which licence.
