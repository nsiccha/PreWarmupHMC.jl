# Changelog

## 0.1.86

- **A run can stop at a different check on the same draws.** The entries now require ReactiveKernelMethods
  0.1.99 or later in the 0.1 series. This makes the split-chain ESS rule introduced in ReactiveKernelMethods
  0.1.96 mandatory. Bulk and tail use the MCMCDiagnosticTools estimator with all available lags.
  A counted chain needs ten stored draws before either ESS can pass. The R-hat checks
  and their eight-draw eligibility rule are unchanged.
- The low-mass check uses the same package's basic ESS on two halves with a 250-lag limit. The cutoff and
  the rule for a constant series are unchanged.
- **C++ and WebAssembly generation work with ReactiveKernelMethods 0.1.99.** Add and load
  `ReactiveKernelsCpp` before generating sources. Exporting scalar `HalfCauchy` and `HalfNormal` priors
  requires ReactiveKernelsDistributionKernels 0.1.58 or later in the 0.1 series.
  The step now produces the declared Boolean vectors for
  `arrived` and `inside`. The carried start checks the chart length at run time, so one binary can handle
  different numbers of effects and start cold if yesterday's chart has the wrong length.
  Rebuild all entries together. The checkpoint protection from 0.1.85 still applies.
- The minimum ReactiveKernels version is 0.2.438, which corrects indexing by logical masks returned by
  functions in a plate. The minimum ReactiveKernelsPPL version is 0.2.150.

## 0.1.85

- **An unfinished chart run saved with ReactiveKernelMethods 0.1.91 to 0.1.98 is refused under 0.1.99,** which stores
  another momentum in a running NUTS tree. Earlier releases of this package resume such a run there without an error, and
  the transition each chain had running at the save is then wrong wherever the metric is not the identity. Finish the
  run with the versions of both packages that saved it, or start afresh with `overwrite = true`. Finished runs still
  return their result, and saves move freely between 0.1.91 and 0.1.98 as before.
- **Do not take an unfinished run back from ReactiveKernelMethods 0.1.99 if 0.1.84 or an earlier release of this package
  saved it.** Those saves record the old layout's names, so no release can tell them from older ones: this one refuses
  them under 0.1.99, and under 0.1.98 every release misreads them without an error.
- The tree's layout is now read from the step that the entries run, so a later change of its fields is noticed too.
  Emitted sources compute the same numbers.
- ReactiveKernelMethods 0.1.99 writes C++ only where ReactiveKernelsCpp is loaded. With it, add that package to your
  project and load it before `online_wasm_sources`, `cpp_source` or `cpp_entry`.
- In 0.1.85, ReactiveKernelMethods 0.1.99 could not write the step entry as C++ because the type of the flags
  in `book` differed from the declared one. This affected code generation only. The 0.1.85 environment pinned
  ReactiveKernelMethods 0.1.93. Version 0.1.86 fixes the flags.

## 0.1.84

- **A chain stranded in a region of negligible posterior mass no longer keeps a chart run from ending.** Such a chain, for
  example in a minor mode, keeps as many draws as the others and never agrees with them, so R-hat could not pass. At
  each check the sampler now scores the counted chains with WarmupHMC's mass estimate and leaves out those more than
  25 nats and more than four combined standard errors below the best one. The run ends on the others, warns, and reports
  the chain with `stuck_reason = :low_mass`.
  - `completion_warmup_mcmc(...; adaptation = :chart)` takes WarmupHMC's `max_admitted_log_mass_gap` (default 25). `Inf`
    keeps every chain, as before.
  - A check never leaves fewer chains than `min_completed`, or than half of them when it is not set. The run then goes on
    sampling. Each check judges afresh.
  - A chain that does not count is not judged. A lagging chain still holds the end until its draws agree.
  - The score ignores correlations between coordinates. In a large, strongly correlated model it can leave out a real
    mode, and the warning names the chains.
- `completion.chains[i]` gains `log_mass`, `log_mass_se`, `log_mass_ceiling`, `reference_log_mass` and
  `reference_log_mass_se`, and an observer's `look` gains `low_mass`.
- **The entries' inputs and state change**, so regenerate emitted C++, wasm and JAX modules. The inputs gain
  `max_admitted_log_mass_gap` and `min_counted`. The state gains `KF`, the log densities of the stored draws, which joins
  the history fields, and `low_mass`, `log_mass`, `log_mass_se` and `log_mass_ceiling`. In Julia, `online_step`,
  `online_step!`, `online_coordinate` and `online_coordinate!` take the two inputs as keywords.
- Checkpoints have schema 4. Schema-3 saves (0.1.60 to 0.1.83) still resume: the log density is evaluated once at
  each stored draw. Earlier releases refuse a schema-4 save.

## 0.1.83

- The chart route now updates the rolling window and saved draws in place, including in runs with several
  chain groups. Checkpoints still contain both histories. For the same behavior in Julia, use `online_step!`
  or `online_coordinate!` on a run's private state and copy any draws or reports you want to keep.
- `online_barrier_entries` gives C++ and JAX hosts the group, history and coordinator entries. The optional
  `staged = true` mode of `online_wasm_sources` writes these entries and a browser helper. Hosts apply the
  writes before the coordinator reads them in the same call. The original entries remain available.
- Compact charts evaluate gradients using the selected centre columns. Fitting still considers all candidates.
- Native few-directions chart refits with automatic candidates and more than 16 centre columns can use the
  chain groups' Julia threads while the chains wait. The refit reuses candidate buffers and QR factors for
  identical regressions. For standalone entries, use `refit_tasks` on `online_entries` (default 1).

## 0.1.82

- **Compiling the emitted C++ of an entry that fits a chart now needs Eigen's headers** (tested with 5.0.1, the
  `include/eigen3` of Eigen_jll): pass them with `-isystem`. Until now `-DRK_CPP_MATVEC_LOOP` alone avoided them. These
  entries cannot be exported to plain C for now.
- The warm-up's eigenproblems, QR factorizations and least squares are each target's library now (LAPACK, `jnp.linalg`,
  Eigen) through ReactiveKernels, instead of loops written here. `few_qr`, `few_lstsq` and `online_eigen` are gone. Fits
  agree with the earlier ones to rounding, so a run can take another path from the same seed.
- Charts now fit shared parameters on very different scales accurately. Before, the fitted covariance was off by about
  1e-9 where the parameters' standard deviations differed by a factor of 1e4, and by 10 % or more at 1e8.
- The metric no longer takes a direction in which the points or their gradients do not vary. With fewer points than
  coordinates, as at a cold start, the variance along such a direction was the ratio of two rounding errors, 1e8 for
  example, and the first step sizes were far too small. In a model with 8 coordinates this hit about one cold start of
  four chains in ten. Where half the chains could not move, such a run could fail to end.
- New: `Target(t; density = f -> ...)` gives a target another log density around its own, on every replicate too, and still
  prepares the model before the first call.
- New: `online_wasm_sources(dir, E; entries, inputs, meta)` writes the browser module of the resumable entries: its C++, the
  fixed inputs, and the layouts of the packed chart and trace. Until now a page repeated these by hand.

## 0.1.81

- A chart run whose learning ends without a chart now says so. Until now it sampled in the model's own coordinates while
  `completion.chart.source` read `:learned`. That field is now `:none` for every run that ends without a chart, whether
  it started from `init` or from `draws`, or was stopped before it had one. Code that treats every value but `:draws`
  and `:cold_fallback` as a learned chart needs a case for it.
- One warning when learning ends gives the reason: some chains in the bulk do not sit in the last chart fitted, or its
  worst loss on new draws is above the plain diagonal's. For a loss it names both numbers and the parameter each comes
  from. Resuming or reopening such a run warns again. `cap = 0`, which asks for no learning, does not warn.
- `completion.warmup.learning` has two new fields, `charted` and `refused` (that last chart's numbers, `nothing` once a
  chart is taken), and the Treebars line for learning shows them while the run is going.
- Which charts are taken, and the draws, do not change. Runs saved by earlier versions resume. Such a save does not hold
  the reason for a refusal, and the messages say that until the next chart is fitted.

## 0.1.80

- **The few-directions chart costs less per gradient.** Its matrix steps were loops that walked matrices by row, one
  element at a time, while Julia stores them by column. They are now matrix products, which run in BLAS. For a chart
  with 3,800 effects, 79 shared values and 8 directions the chart's own share of a gradient falls from 1.6 ms to
  0.35 ms (x86, one BLAS thread); with 200 effects and 6 shared values from 39 to 13 microseconds. A warmed call still
  allocates nothing. The refits' products of draws and slopes are matrix products too. JAX gains most, because it ran
  those loops one iteration at a time: on one CPU core the large chart's gradients for 24 chains take 23 ms, not 1.7 s.
- The new arithmetic rounds differently in the last digits, so a run with the same seed draws other numbers than before.
- **The C++ of this chart's gradient and refit has matrix-vector products now**, as the per-effect chart's refit has had
  since 0.1.13. The portable source then includes `Eigen/Core` unless compiled with `-DRK_CPP_MATVEC_LOOP` (plain loops)
  or `-DRK_CPP_MATVEC_BLAS`. ReactiveKernels' and ReactiveKernelMethods' own builds already choose one.
- Where the square of an effect's prior scale overflows, the gradient for that log scale is now 0, its limit. It was 1.

## 0.1.79

- **Breaking, for callers of unexported names:** the package's second warm-up, the plain Julia loop, is gone. Production
  runs never used it: `online_entries` with `online_start` and `online_step`, and WarmupHMC's chart route, are the only
  warm-up now and compute what they did. Gone are `PreWarmupHMC.online_warmup`, `prewarmup_warmup` (call `prewarmup`,
  then `online_start(entries, stage.x; metric = stage.metric)`), `reactive_online_nuts`, `OnlineSeeds`, `OnlineRun`,
  `online_dual`, and the plain copies of single steps: `refit_chart`, `refit_effects`, `online_end`, `pooled_round!`,
  `pooled_step_warmup!`, `pooled_stream!`, `pooled_chains`, `chart_point`, `whiten`, `model_to_frame`, `frame_to_model`
  and `online_control`. `online_refit`, `online_ending`, `online_segment` and `online_pooled` take these steps, and
  `[1.0; chart_vector(chart)]` is a chart's control vector.
- The results of the removed code were recorded first, and the tests hold the remaining warm-up to them
  (test/online_reference.jl): refits, the evidence that ends learning, the pooled step size round by round, and three
  whole sampling runs from a carried chart.
- The settings `ending`, `warm`, `final` and `draws` no longer have an effect. They stay in `OnlineSettings` because a
  saved run holds that struct field by field: unfinished and finished runs saved by 0.1.74 and later load as before.
- With ReactiveKernelMethods 0.1.93 the step entries are emitted as C++ (and wasm) again. That version refuses more than
  eight results of a kernel under one name that a method needs as one value. The leapfrog step of a tree has nine and a
  round of the pooled step size 22; each now has a name of its own. Values are unchanged. 0.1.76 and 0.1.78 load beside
  0.1.93 but do not emit these entries.
- The floor of 0.1.76 on ReactiveKernels (0.2.261) matters for C++ and wasm too: with an older one these sources can
  give a wrong result without an error for a model kernel that declares a type.

## 0.1.78

- Chart runs on models with many effects and more than 16 automatic centre candidates need far less memory. On a joint
  model with 3,816 effects, 35 candidates and 24 chains the estimate falls from 13.0 to 8.4 GiB at the learning minimum
  of 274 rows, from 91 to 23 GiB at 4,000 rows and from 342 to 68 GiB at the default 16,000. Fits and maps give the same
  numbers as before for the same window. All candidates still compete and all slots stay.
  - The rows of a refit and of the maps between model and frame keep one number an effect, its location, instead of one
    for every centre slot.
  - A run keeps the refit and the frame map of one window size, not those of every size its window grew through.
  - `chart_memory` charges a refit's temporary arrays once, not three times.
- The estimate is lower for most other few-directions charts too, so where memory limited an automatic learning window,
  new runs take a longer one and draw other samples than under 0.1.75. For some charts of few effects it is higher,
  usually by up to a fifth and by up to a half with several levels, because it now counts the padded systems of the
  regressions. A window you set, and a resumed run's saved window, do not change. If you resume such a run with the
  `memory_limit_bytes` it had filled, it can now be refused: raise the limit or leave it out. The effects chart's
  estimate is unchanged.

## 0.1.76

- Works with ReactiveKernelMethods 0.1.93. That version removed `heap_sortperm`, an unexported function that one line of
  this package used, so the ReactiveKernelMethods extension no longer compiled beside it. The hand-written median that
  needed it is gone, and the warm-up calls `Statistics.median`, which gives the same numbers. ReactiveKernelMethods
  0.1.90 to 0.1.92 are still admitted.
- Requires ReactiveKernels 0.2.261, the first version that translates `median` of computed values to JAX.

## 0.1.75

- On macOS the automatic memory budget of a chart run now counts cached files and purgeable memory as available. Until
  now it counted only unused memory, which macOS keeps low in normal use, so a 64 GiB Mac could get a budget below
  110 MB and refuse ordinary chart runs. Memory that other programs hold is not counted, so a Mac with many large
  programs open can still get a small budget. Pass `memory_limit_bytes` to set it yourself. Budgets on Linux do not
  change.

## 0.1.74

- Resuming an unfinished chart run that was saved with another layout of ReactiveKernelMethods' NUTS tree is refused with
  a message that says so. ReactiveKernelMethods 0.1.91 changed that layout, so a run stopped under 0.1.90 or earlier
  resumes only with the version it was saved with. Until now nothing compared the two. A finished run still returns its
  result under either version. Saves now record the layout's names.
- Tested with ReactiveKernelMethods 0.1.91, which `bench/env` now pins; 0.1.90 is still admitted. Sources emitted from
  the entries carry the new tree, so emit all of them again together and start their runs afresh.

## 0.1.73

- Requires ReactiveKernelMethods 0.1.90. The bulk and tail ESS and the R-hat that end a run, and the Pareto smoothing
  that weighs carried draws in the daily update, are now that package's `worst_ess_rhat`, `coordinate_ess_rhat` and
  `psis_log_weights`. They were moved there from here with the same arithmetic, so runs end at the same draws. This
  package's own copies are gone, among them the unexported `PreWarmupHMC.online_normal_quantile`, now
  `ReactiveKernelMethods.normal_quantile`. Sources emitted from the entries name the new functions and compute the same
  numbers.

## 0.1.72

- A stopped chart run now resumes from its `checkpoint_dir` when only the automatic memory budget has shrunk. A run
  whose learning window was shortened to fit that budget was refused on almost every resume in the same process: the
  budget counts the process's peak memory, which the first call itself raised, and the saved window cannot shrink.
  Without `memory_limit_bytes` a resume is no longer refused for memory. It warns if the saved window needs more than
  all the memory that looks available. An explicit `memory_limit_bytes` still refuses a saved window that does not fit,
  and new runs are sized and refused as before.

## 0.1.71

- A warmed gradient call during sampling no longer allocates for a chart with centre features, or for cells whose prior
  location or log scale is a model value, as long as the model, sizes and chart stay the same. Until now each such call
  copied the queried values once for every centre term it read, made new arrays for the prior, and with more than 16
  centre candidates made four new matrices. A `Target`'s own density no longer allocates the number it returns either.
  What the model's compiled gradient itself allocates is separate.

## 0.1.70

- Requires ReactiveKernels 0.2.247. With 0.1.69 and an older ReactiveKernels, the JAX code emitted for a model's row
  kernels copied each row one element at a time, which is slow on a GPU. It copies whole rows again.

## 0.1.69

- One function can now build a model with `online_rkppl_model`, prepare its entries with `online_entries` and sample it.
  Until now this failed with Julia's "method too new to be called from this world context", unless the caller went
  through `Base.invokelatest`: every model defined Julia functions of its own while it was built. The model's kernels
  are now values and define nothing. Callers that use `Base.invokelatest` keep working and can drop it.
  The arithmetic is the same, but the gradient of centre features can differ in its last digit: a seeded run of a model
  record with centre features may not repeat the draws of 0.1.68. Runs of a `Target` and of records without centre
  features do.

## 0.1.68

- A chart without centre features adds no allocation to a warmed gradient call during sampling, as long as the model,
  sizes and chart stay the same. At 3,990 coordinates it added 1.43 MB to each NUTS leapfrog step and each gradient of
  the step-size search. The chart's helpers return several arrays or call one another; ReactiveKernels 0.2.225 reuses
  those arrays, where earlier versions made them afresh at every call. What the model's own density or its centre
  features allocate is separate. Values and gradients are unchanged. This requires ReactiveKernels 0.2.225 or later.

## 0.1.67

- Chart completion shows its divergences while it samples. The Treebars `divergences` line and `look.divergences` in
  `on_progress` give the divergent draws, the number of draws and each chain's part for two sets: the common cut, which
  is what the results would hold if the run ended now, and all kept draws, in which a chain that is ahead weighs more.
  The range and median over the chains tell one bad chain from a problem they all share. A resumed run shows its saved
  draws before its first call, and the line stays after a stop, a kill or on reopening a finished save. Draws, checks,
  saves and the end-of-run warning are unchanged.

## 0.1.66

- Sampling with a chart whose cells have centre features no longer spends most of its time checking arrays for shared
  memory. Each gradient calls ReactiveKernels' prepared pullback once, and before 0.2.209 its checks allocated and grew
  quadratically with the number of data values bound to the model. On a 36-parameter model with 391 bound values, 17
  coupled effects and four chains on one CPU, a warmed gradient of the chart takes 0.14 to 0.18 ms, from 4.0 to 5.1 ms,
  and steady sampling runs 2,900 to 4,600 gradients per second, from 160 to 180. Draws are identical. This requires
  ReactiveKernels 0.2.209 or later.

## 0.1.65

- A chart's packed control is no longer copied and reread at every NUTS leapfrog step. The entries pass each chain's
  pinned chart to the leapfrog step where it is, instead of copying it out several times a step, and check its numbers
  at the first step of each trajectory in a call, not at every step. A step-size search and a NUTS segment check them
  once, before their first gradient. Every separate call still compares the whole control bit for bit, so new numbers
  in the same vector, also only the last one, take effect at the next call. Draws are unchanged. The closed
  `advance_model` and `advance_frame` bindings take the pinned controls, the chain and its trajectory's number in place
  of the record `fc`: regenerate emitted entries together with their bindings.

## 0.1.64

- A `Target`'s replicates reuse its validated cells and centre layout, and prepare only their own queries
  and derivatives. Chart sampling over several threads makes one replicate per worker. Each used to repeat
  the whole layout analysis, including the listing of every authored model value for automatic centre
  candidates; on an 838-coordinate BRM model a warm repeat took 777 s, and a replicate now takes 4 s.

## 0.1.63

- The few chart's gradient call during sampling (each NUTS leapfrog step and the step-size search) writes the
  gradient into the sampler's own buffer and keeps no other output. A chart is unpacked once for its numbers, not at
  every call; new numbers, also in the same vector, are unpacked at the next call. A `Target`'s Julia density, prior
  and pullback fill the frame method's own storage. With the model, sizes and chart unchanged, a warmed call with the
  chart off allocates nothing, and with the chart on nothing beyond the frame kernel's own prepared transition (at
  3,990 coordinates 1.43 MB a call, from 4.05 MB): ReactiveKernels' nonallocating preparation still runs the chart's
  tuple-valued and nesting helpers natively. The owning `frame(control, r)` still returns arrays the caller keeps.

## 0.1.62

- Integer model values in a centre pool, such as a count or an index read from data, no longer stop
  chart learning with `InexactError`. Their columns take no cotangent, so a fractional weight or the
  NaN of an empty window row leaves them alone. Such rows still map to nonfinite values, and other
  rows are unchanged.

## 0.1.61

- Chart completion reports where the run's wall-clock time went. `completion.time` gives the calls and seconds for
  each kind of work: target preparation, first stage, entries, start, the first step call, learning batches, segment
  ends, stream calls and saves. Checkpoints keep it, and Treebars shows it as a `time` line.
- `completion.warmup.learning` and its Treebars line now explain an unfinished chart. They show segments, chains in
  the bulk, when losses began counting, the last chain move, clean losses against the requirement, the loss mark, recent
  losses, the last refit and the step's own learning fraction. Sampling, saves and `on_progress` events are unchanged.

## 0.1.60

- `Target(built, plan; cells)` validates the layout at construction. Derivatives compile at first
  use. Pass `prepare = true` to compile immediately. Chart sampling checks its memory budget first.
- `chart_memory(built, plan; cells, chains, ...)` estimates sampler arrays before gradient preparation.
  Reports include the centre layout, largest cost, minimum budget and a feasible alternative when available.
- Large automatic centre searches score eight candidates at a time across the entire pool. Charts
  carry selected coefficients and model slot IDs. With more than 16 candidates, `centre_slots`
  above 16 is refused. This preserves all declared terms. Regenerate emitted entries. Checkpoint schema 3
  verifies centre assignments and ordering. Use the original release to resume an older checkpoint.

## 0.1.59

- Few-direction charts ignore centre features with zero coefficients, including unselected
  infinite bounds and their logarithms. These values could otherwise make the shared Gaussian
  and the fitted metric unusable. Rebuild emitted entries to pick up the fix.

## 0.1.58

- `Target` and `online_rkppl_model` accept `columns` on a matrix cell. A column's centre features
  can read earlier columns without splitting the prior or changing coordinate names or packing.
  Plate members may have different row counts. The online builder now checks prior reads like `Target`.
  Native centre features and their pullbacks reuse query buffers. These changes require
  ReactiveKernels 0.2.195 or later for ragged column reads and pullbacks.

## 0.1.57

- Chart completion exposes `completion.warmup`, including on a stopped run's quorum error.
  Treebars shows the latest chart learning, shared step and per-chain waits before any
  draws. Checkpoints retain membership at the last test. Sampling rules, save frequency
  and `on_progress` events are unchanged.

## 0.1.56

- Chart completion now checks bulk and tail ESS and both R-hat tests on the complete draw prefixes before
  reporting success. Sampling continues when only the thinned store passes. Completion reports full diagnostics,
  stored lengths, stride and failed criteria. Checkpoints preserve the next check after a rejection.
- Rebuild emitted step and coordinator entries for the new `defer_thinned` input. Its default is false.
  Standalone entries and daily updates keep their bounded stopping rules.
- Long ESS lag sequences use a zero-padded fast Fourier transform after 32 pairs. This bounds the work
  per check and can change rounding. The chart memory estimate includes the extra workspace.

## 0.1.55

- The effects chart can refit more than 64 distinct varying log-scale columns in one call or worker block.
  The first 64 groups can reuse factorizations. Each additional scale is fitted independently.
  Only rows with positive weight determine group membership. Threaded refits now keep each worker's
  result separate until the caller puts the columns back in order.

## 0.1.54

- Chart sampling estimates storage before initialization. Inspect `PreWarmupHMC.chart_memory(t; chains)`
  or pass `memory_limit_bytes` to set the sampler budget. The default learning window adapts to available
  memory. Explicit windows and checkpoint sizes stay fixed, and saved draws are never truncated.
- With more than 64 shared coordinates the default chart uses projected slopes and a diagonal plus
  low-rank factor. This changes adaptation and the wide control layout. Rebuild emitted entries and use
  the original package for old wide checkpoints. Small models keep their existing default.

## 0.1.53

- **Cell endpoints and explicit `centre_features` accept multi-dimensional arrays and plate-member vectors of arrays
  in `Target` and `online_rkppl_model`.** A cell's `location`, `log_scale`, or declared `centre_features` may now be
  a scalar, a real array with the cell's effect count (read in Julia's column-major order), or a vector of real arrays
  (one per plate member, concatenated in member order and column-major within each member, including uniform or ragged
  members such as `Vector{Vector{Float64}}` and `Vector{Matrix{Float64}}`).
  - Previously, `Target` checked `length(v) == length(block)`, which counted plate members rather than packed entries
    and rejected plate-scoped cells (and could misclassify a single-entry-per-member plate); `online_rkppl_model` also
    rejected multi-dimensional arrays and plate-member arrays.
  - When the layout exposes per-member dimensions (`built.layout.cell_latents`), plate-member endpoints are checked
    against the cell's member count and each member's shape (admitting a per-member 1D vector of matching length,
    while refusing swapped member lengths or transposed member matrices).
  - Closed `online_rkppl_model` kernels flatten and contract plate-member endpoints via linear-indexed `@traceable`
    helpers (`_online_rkppl_flatten_plate`, `_online_rkppl_dot_plate`), emitting cleanly and matching native values
    and gradients across Julia, Enzyme AD, portable C++ (byte-identical across changing member counts and ragged
    sizes), and JAX (`jax.jit` and `jax.value_and_grad`).
- **`Target` validates cell specifications, endpoint shapes, `noise_log_scale`, and structural effect reads before
  compiling the model's gradient.** Invalid cells or endpoint shapes now fail immediately after a lightweight forward
  query instead of after minutes of Enzyme compilation.

## 0.1.52

- **A cell that is not coupled may declare `centre_features`.** Correlated subject effects declared by their own
  term need it. With an LKJ Cholesky factor `C`, effect `k` enters the model as
  `mu_k + tau_k * (C[k, k] * z_k + sum(C[k, i] * z_i for i < k))`. Its cell's location and log scale can read only
  shared values (`mu_k`, `log(tau_k * C[k, k])`), so the per-effect chart could not follow the cross term. An effect
  that its data inform strongly was charted as a thin ridge along the earlier effects. Name the cross term in the
  model, `cross_k = tau_k .* (C[k, 1] .* z_1 .+ ... .+ C[k, k - 1] .* z_(k-1))`, and give cell `k`
  `centre_features = (:cross_k,)`. Before this release such a cell was refused unless it was `coupled = true`,
  which also chose 8 directions and the target acceptance 0.95.
  - Such a target's default chart (`default_family`) is `FewChartFamily(0)`. This is the few-directions chart with
    no directions: per effect the prior and one pseudo-observation, the Gaussian of `Chart`, whose centre also
    follows the features, charted in levels as before. The target acceptance stays 0.8 (`default_settings`).
    Targets without features, and targets with a coupled cell, keep their charts.
  - Measured with `bench/correlated_effects.jl`, a synthetic model of 60 subjects with 6 LKJ-correlated non-centred
    effects each, a one-compartment PK and a linear PD response (390 coordinates, 25 chains, one CPU a run):

    | seed | per-effect chart, no features | cross terms as features |
    |---|---|---|
    | 1 | stopped at 3,018 s, R-hat 1.020; step 0.109, 119 steps a draw | ended at 1,183 s; step 0.239, 34 steps |
    | 2 | stopped at 3,034 s, R-hat 1.034; step 0.103, 126 steps | ended at 1,712 s; step 0.256, 30 steps |
    | 3 | stopped at 3,031 s, R-hat 1.043; step 0.100, 131 steps | ended at 1,359 s; step 0.254, 31 steps |
    | 4 | stopped at 3,033 s, R-hat 1.018; step 0.107, 123 steps | ended at 1,175 s; step 0.248, 32 steps |

    "Stopped" is the 50-minute bound and "ended" is the evidence. With the features, 0.03% to 0.07% of the kept
    transitions diverged, against 0.02% to 0.09% without. Against two NUTS runs of 25 x 2,000 draws (WarmupHMC's
    `adaptive_warmup_mcmc`, target 0.95; NUTS against NUTS gave a median |z| of 0.69 to 0.71), the means of the four
    runs with features gave a median |z| of 0.60 to 0.70. They showed no excess in the slowest quarter of
    coordinates by ESS. The slowest coordinate, an entry of the LKJ factor, mixed at 0.08 to 0.10 effective draws a
    draw, against 0.017 to 0.024 without the features and 0.027 for NUTS.
  - Without the features, `FewChartFamily(0)` did no better than the per-effect chart (step 0.104, 128 steps a draw,
    stopped at 3,005 s). The features are what helps, not the family.
  - The levelled chart costs more per gradient: 346 µs a frame density against 117 µs for the per-effect chart on
    this model (the model's gradient takes 23 µs). Six levels evaluate the features six times, and the levels'
    kernels allocate 0.8 MB a call.
  - An uncoupled cell still offers no `centre_candidates`. The automatic pool of a coupled cell puts an uncoupled
    cell first only if that cell declares no features.
  - An explicit `EffectChartFamily()` with declared features is refused with a message naming `FewChartFamily(0)`.
- **`FewChartFamily(0)` refits.** Its refit took the smallest and largest of its zero directions for the trace and
  failed with a `BoundsError`. Those two trace numbers are now NaN for a chart without directions.

## 0.1.51

- **WarmupHMC's quorum sampler with the chart route runs its chains on Julia's threads.**
  `completion_warmup_mcmc(rngs, t; adaptation = :chart)` used threads only in the first stage. Learning and the
  stream then stepped every chain from one task: a 25-chain fit on 16 threads kept 1.6 cores busy for 5,000 s of
  its stream. The route now steps consecutive chains in groups, as many as `Threads.nthreads()` and no more than
  the chains, at once between two barriers (every `rounds_per_batch` rounds). 25 chains on 16 threads make 13
  groups, 12 of two chains. Start Julia with threads (`julia -t N`); there is no new keyword.
  - The first group runs on the entries' own native functions (`online_group`). Each other group runs on a worker
    built on a replicate of the target (`t.replicate()`, which `Target(built, plan; …)` provides). A worker holds
    only the group entry, compiled with its replicate's model, NUTS and chart functions. The window, the store and
    the barrier's work (`online_join`, `online_coordinate`) stay with the entries, on the calling task.
  - The results' gradients, and the gradients at `draws` given without `GD`, are evaluated on the replicates'
    tasks too.
  - The draws, checks and every reported number but `elapsed_seconds` are the same for any number of threads:
    every grouping gives `online_step`'s draws and states bit for bit. With one thread the call runs as before.
  - `completion.groups` gives the chains of each group.
  - A run saved with `checkpoint_dir` (0.1.47) may resume on another number of threads; it draws the same.
  - The calling task now waits on the groups at every barrier, so a monitor task or `Timer` beside the call runs
    there. Before, on Julia 1.10, one printed nothing between the first stage and the results. In the run below a
    1 s `Timer` fired 59 times in 129 s, against 2 times in 191 s on one thread.
  - Measured with `bench/route_threads.jl`, a synthetic hierarchical model of 385 coordinates (a gradient takes
    0.085 ms) and 25 chains, on 12 threads with a 12-CPU share of a busy host. The call took 129 s instead of
    192 s (1.48×): learning 69 s instead of 97 s (1.41×), the stream 47 s instead of 89 s (1.90×). The process kept
    1.8 cores busy instead of 1.0. Building the 8 workers took 9 s of the call.
  - The coordinator's work at the barriers stays on the calling task and bounds the gain. Run on one thread, it
    took 66% of learning (the window, the refit, the step-size searches) and 38% of the stream (the window, the
    store, the look). With every group at once, learning can then be at most 1.38× and the stream 2.15× faster.
    The groups run every leapfrog step, so a model whose gradient costs more spends a larger share there.

## 0.1.50

- **`Target(built, plan; cells, progress = node)` shows what it is compiling.** A large model's gradient can take
  minutes to compile, in one silent call until now. With a Treebars node the phases of each preparation appear under
  it with their elapsed times, the native compile among them. The default `nothing` records nothing and prepares the
  same target.
- **ReactiveKernelsPPL's 0.1 floor rises from 0.1.406 to 0.1.422,** for the `progress` keyword of its
  preparations. The 0.2 line, admitted since 0.1.46, is unchanged. ReactiveKernelsPPL 0.1.422 itself needs
  ReactiveKernels 0.1.694 or later, or 0.2, and Treebars 0.1.14 or later.
- **A checkpoint from 0.1.47 is refused by its schema.** The chart route's checkpoint schema is now 2: 0.1.48 added
  keys to the state a save holds. A 0.1.47 save (schema 1) was accepted until now and its resume failed on a missing
  `in_chart`. It is now refused before any RNG is read: "has checkpoint schema 1; this PreWarmupHMC reads 2".

## 0.1.49

- **Every chart refit, and the metric fit at a refit, now reads only the window's rows that carry weight, in every
  target.** Until now only the effects chart's native refit did (0.1.32). The few-directions chart's native refit, the
  metric fit and every emitted C++, wasm and JAX entry read all of the window's `rows` slots: 16,000 by default, 4,000
  in a browser module built with a smaller window. An EpiNow2 run in such a module refits 22 times. Its refits would
  now read at most 15,744 rows in all instead of 88,000.
  - The weighted rows are taken in order and padded to 64, 128, 256, … rows with weight-0 copies of the last one. Once
    that size reaches the window's, the refit reads the whole window. A refit therefore costs what its weighted rows
    cost.
  - `bench/online_refit_bound_cost.jl` times the refit on a toy at that module's size: 45 effects, a 4,000-row window
    and `FewChartFamily(8)`. As a wasm32 module in Node it took 3.8 ms with 40 weighted rows, 30 ms with 680 and
    87 ms with all 4,000. Before, every refit took the 4,000-row time.
  - The bench also takes another model. EpiNow2's own refit ran natively with the module's draws as rows. It took
    51 ms reading 512 rows, 96 ms reading 1,024, 184 ms reading 2,048 and 0.33 s reading all 4,000. Applied to that
    run's 22 refits, those ratios bring the refits from 20.1 s to about 4 s. This is an estimate until the module is
    rebuilt.
  - Results change only by rounding: on a toy, the refit differs by about 1e-15 relative and the metric fit not at all.
  - The emitted entries choose the size at run time, from one lazy branch per size (`jax.lax.cond` in JAX). In C++
    each branch carries its own copy of the refit and the metric fit. A toy's step entry grows by 2–3% and takes
    about twice as long to emit.
- **Regenerate emitted entries:** the step and coordinate entries take a new binding, `metric_fit`.
  `online_entries` and `online_closed_bindings` include it, but bindings assembled by hand must add it. The group
  entry's bindings are unchanged.

## 0.1.48

- **One chain that no chart can hold no longer keeps the chart from the others.** A refit used to take
  a chart only if every chain's point mapped into it and back. One chain at an extreme point, such as
  a scale that overflows, failed that test at every refit, so no chain ever got a chart. Now only the
  chains in the bulk must pass.
  - **The other chain goes on in the model's own coordinates,** with its own step size. Its point is
    tested again at every barrier, and it joins the chart with a newly searched step size once it fits.
  - **Outside the chart it gives nothing to the pooled step size, stays in warm-up and keeps no draws.** A
    chain that never joins is not counted; `completion` reports it with `stuck_reason = :outside_chart`,
    or `:not_finite` if its log density is not finite.
  - `carried_start` follows the same rule: one start that the carried chart does not hold no longer
    sends every chain back to learning.
  - **Regenerate emitted entries and start new states.** The state adds `in_chart`, one flag a chain. The
    group entry also takes `in_chart` and `uncharted_var`, and the carried entry takes `bulk_band`.
  - `PooledStep`, `pooled_round!` and `online_pooled` take `member`, one flag a chain (every chain by
    default): a chain that is not a member adapts its own step size, gives the pool nothing and does not
    end its warm-up. The compiled pooled step takes it as an input.

## 0.1.47

- **A chart-route run can be resumed.** `WarmupHMC.completion_warmup_mcmc(rngs, target; adaptation = :chart, ...)`
  now takes `checkpoint_dir`, `resume`, `overwrite` and `checkpoint_interval`, as WarmupHMC's own samplers do. It
  used to refuse them, so a run that `stop_requested` ended, or a process that was killed, lost all its work and the
  next call started again from the first stage.
  - With `checkpoint_dir` the route saves `checkpoint_dir/cp_latest.jls`, replaced whole in one rename: after the
    chains start, when learning ends, before the call that honours `stop_requested`, every `checkpoint_interval`
    seconds if given, and when the run ends. A save holds the entries' state, every chain's kept draws, the checks,
    the seeds, the first stage's numbers or the fit from `draws`, and the run's target, `settings` and `family`.
  - `resume = true` continues from the save and reads no RNG. The variates are counter-based, so the resumed run
    returns exactly what one call that was never stopped returns: the same draws, checks, cut and gradient counts.
    `init`, `draws` and `first_stage` are not used on resume. `settings` and `family` are the run's own: leave them out,
    or pass the same ones. A different number of chains, different coordinates or cells, or a target with a different
    log density at a saved probe point is refused. A finished run's save returns its outcome again without a step.
  - The directory rules are WarmupHMC's. A directory that holds checkpoints needs `resume = true` or `overwrite = true`.
    `resume = true` needs a save. The two flags cannot be combined. `overwrite = true` deletes the directory's
    `cp_*.jls` files once the fresh run has started.
  - `completion.checkpoint` gives the directory, whether the call resumed, how many saves it wrote, and the seconds
    the run took before the save it resumed from. Without `checkpoint_dir` it is `nothing`. A resumed run's
    `elapsed_seconds` includes those seconds. Without `checkpoint_dir` nothing is saved and every run is unchanged.
  - A save holds every kept draw, so its size grows with the run. Choose `checkpoint_interval` with its write time in
    mind.
- PreWarmupHMC now depends on the `Serialization` standard library. Run `Pkg.resolve()` in an environment that
  develops this package by path.

## 0.1.46

- **ReactiveKernelsPPL 0.2 is supported** beside the 0.1 line, whose floor stays 0.1.406. The package can now be
  installed together with BayesianRegressionModels 0.3.46 and later, which need ReactiveKernelsPPL 0.2. No code changed.
- **Before you move a model to ReactiveKernelsPPL 0.2, check that it observes its responses.** Since 0.2.20 a parameter
  that no observation reads is not a coordinate of the model. `model(; x, y)` gives `y` a value but does not observe it;
  `model(; x) | (; y)` observes it. If a cell's effects are no longer coordinates, `Target` and `online_rkppl_model`
  refuse the cell with `unknown density site`. ReactiveKernelsPPL's changelog lists its other breaking changes.

## 0.1.45

- **Learning no longer runs to the cap when half or more of the chains never reach the bulk.** The evidence that ends
  learning only counted once more than half of the chains were in the bulk. With two of four chains stuck far below, it
  never started: one fit learned for all 4,000 transitions. Fewer chains, but at least two, now start it too, once their
  number has not changed for as long again as it took to form. The bounded wait for the others (`outwaited`) follows as
  before. A chain still outside is left to the stream, which counts it only once it has arrived.
  - A majority that forms later forgets what fewer chains had gathered, so a warm-up that reaches one before a minority
    has ended learning runs exactly as before.
  - One chain alone never ends learning: the test for moves compares chains in pairs.
  - The end still waits for the chains outside 4 times as long as the last mark took (`outwaited`), and a loss
    watched on fewer chains is noisier. So learning can still reach the cap: on a toy with two of four chains stuck,
    the resumable entries count the evidence from transition 104 but had not ended at a cap of 8,000. In
    a fit of a renewal-equation epidemic model it now ends at transition 1,398 instead of 4,000.
- **Regenerate emitted entries and start a new state:** the state adds `held` and `held_since` (how many chains were in
  the bulk after the last segment, and since which transition). `online_end` and `online_ending` take the number of
  chains in the bulk (`n_in`) after `most`.

## 0.1.44

- **A coupled cell's automatic centre candidates leave out model values that are neither a number nor a
  vector.** With `centre_candidates = :model` (the default), `Target` and `online_rkppl_model` stopped
  with "centre feature or candidate `…` must be scalar or a vector with … entries" when the model
  defined a value that is a tuple, such as the settings of a BayesianRegressionModels HSGP term
  (`<term>_basis`). ReactiveKernelsPPL's `authored_values` gives such a value the shape of a number, so
  the pool took it. The pool now checks what each value evaluates to and leaves out one that is not a
  number or a real vector with one entry per effect of the cell. A feature or candidate named in
  `centre_features` or `centre_candidates` that does not fit is still refused.

## 0.1.43

- **`online_step` starts the stream in the call in which learning ends, as `online_coordinate` does.** That call
  returned `phase = 2` from `online_step` and `phase = 3` from the coordinator, which had already prepared the stream
  (step sizes pooled, the window emptied, every chain's first trajectory begun); the next call of `online_step` did that
  before its first batch. Now both return the same state after every call, so a host can compare a grouped run with
  `online_step` field by field. The draws are the same as before. `phase = 2` is now only the state `carried_start`
  returns. A `stop` in the call after learning ends now takes the stream's last look (no draws kept, `status = 1`), as
  the coordinator's does. Regenerate emitted entries to get this.

## 0.1.42

- **Chains stepped in groups move data that grows with the number of chains, not with its square.**
  Each group used to take and return arrays for all chains, whichever it stepped, and
  `online_absorb` copied the whole record once per group. `online_group` now takes and returns its
  own chains only.
  - **`online_join(E, record, parts, groups)` replaces `online_absorb`.** It puts all groups' parts
    back into the record in one call. The compiled entry `groups.absorb` is gone.
  - **A host that runs emitted entries cuts and joins the arrays itself.** `groups.per_chain` names
    the group entry's inputs and outputs that hold something a chain. Each is one unbroken block a
    chain along its last axis, in chain order and all of one size, so a block's size is the array's
    length over the number of chains. The other inputs are the same for every group. The entry no
    longer takes `mine`: it steps every chain it is given.
  - `online_group` takes the chains' numbers (`[1, 3]`, `1:4`) or, as before, a mask over all chains.
- **The learning buffer holds a draw per column:** the state's `LX` and `LGX` are now coordinates by
  draws. An ended transition writes its own column, where it used to copy every chain's buffer.
  Regenerate emitted entries and start new states after upgrading.
- **Native groups called from several tasks run one after another.** They share buffers with the
  model's native functions, so running them at once could mix up their results, although the
  documentation allowed it. Emitted entries are not affected.

## 0.1.41

- **Chains no longer wait for each other while the chart is learned.** Learning used to run
  segments of exactly `settings.segment` transitions of every chain, so every chain waited at
  each segment's end for the slowest chain's transitions: on a GPU, where the chains run as one batch,
  the others sat idle (69% of the chain steps in one 16-chain run). Learning now runs in
  rounds, as the sampling stream does. Each chain runs its own transitions one after another, and
  a trajectory still running at the end of a batch (`rounds_per_batch` rounds) goes on in the
  next. So every chain reaches a segment's end after the same number of rounds, whatever its trajectories'
  lengths.
  - **Each round is one leapfrog step of every chain,** in learning and in the stream: a chain's
    NUTS tree lives in the state between rounds (ReactiveKernelMethods' one-step NUTS,
    `nuts_advance_kernel`; natively `nuts_advance_method`), and a chain whose transition ends in a
    round starts its next one in the following round. A batched backend (JAX `vmap`, a GPU) therefore
    evaluates one gradient per chain per round, instead of every pending chain's whole next
    trajectory. The draws are those of a whole-transition segment with the same variates.
  - A segment ends with the first batch in which the chains have together ended `settings.segment`
    transitions per chain since the last one. A chain stuck in a long trajectory may have ended
    none.
  - Each chain's newest `2 settings.segment` transitions in the segment are its rows for the
    window. Its acceptance over the segment sets its step size; a chain that ended none keeps its
    step size.
  - A trajectory still running at a refit finishes in the chart, metric and step size it started
    with. When it ends, its draw moves into the current chart. If the draw does not sit in that
    chart, the chain stays at its point, as if the transition had been rejected. The refit takes a
    chart if the chains' current points sit in it.
  - The trace has one row per segment; a learning call in which none ended reports a NaN row.
  - When learning ends, the stream starts every chain afresh. The trajectories still running are
    dropped, and the leapfrog steps they have taken are counted in the gradients.
  - **Regenerate emitted entries and start a new state:** the state adds the learning buffer
    (`LX`, `LGX`, `LLP`, `Lcount`, `Lacc`, `Lsteps`, `Ldiv`), and `start` and `carried` take
    `learn_slots` (`2 settings.segment`). A group no longer returns `NX`, `NGX`, `NLP`,
    `acceptance`, `steps_taken` or `seg_div`. The group changes its chains' learning buffer.
    The state also adds each chain's tree (`Ttree`, one column a chain that packs every slot of
    `nuts_advance_state`) and what it is pinned to (`Tt`, `Tcontrol`, `Tim`, `TU`, `TS`); `start` and
    `carried` take `max_depth`. The bindings `advance_model` and `advance_frame` replace
    `segment_model` and `segment_frame`, and a group also binds `frame_rows` and `sits`.
    `segment_online_nuts` keeps its `rule`; the entries take only `:dynamichmc`.
- **The resumable warm-up adapts a metric from the first transition: a diagonal plus up to
  `metric_rank` directions** (`OnlineSettings(metric_rank = 8)`; 0 keeps a diagonal alone). NUTS
  and the step-size searches run with the inverse metric `D^½ (I + U (S − I) Uᵀ) D^½` in the
  coordinates they use: the model's before the first chart, the chart's frame after. `D` is
  `sqrt(var x / var g)` per coordinate. The directions come from the leading eigenvectors of the
  scaled positions' and gradients' covariances, from positions and gradients only.
  - The first estimate comes from the finite starts and their gradients, or from a first stage.
    `prewarmup` returns `stage.metric`, fitted from one endpoint and its saved gradient for each
    finite lane that completed the draw stop, never from optimizer iterates or unfinished lanes.
    `online_start(entries, stage.x; metric = stage.metric)` takes it, and
    `completion_warmup_mcmc(...; adaptation = :chart)` hands it on. `prewarmup(...; metric_rank)`
    sets its number of directions; use the same number in both stages.
  - A candidate is fitted when a refit of the chart is due (0.1.32's `refit_growth`), and at every
    segment's end until the window holds enough rows for a chart. It is fitted on the window's
    earlier rows in the bulk, and the newest segment's bulk rows score it against the current
    metric, the unit metric and the candidate's diagonal alone. A tie keeps the current metric.
    When a new chart changes the frame, the comparison starts from the unit metric. Every change
    of frame or metric searches the step sizes again. The sampling stream keeps the metric fixed.
  - A carried chart (`carried_start`) starts with the diagonal that 0.1.35 fits from the saved
    draws (`saved_mass` where `saved_valid`, unit elsewhere) and no directions, and samples with it.
    A cold start fits its first metric as above.
- Before the first chart NUTS runs with this metric instead of 0.1.31's diagonal, and in a learned chart's frame
  with the metric fitted there instead of unit mass. 0.1.31's diagonal (`uncharted_centre`, `uncharted_var`) is now
  only the benchmark that the first chart must match or beat on the newest segment.
- **A late move of the chains no longer doubles the length of learning.** Learning ends when the chart's loss has not
  improved for as long as it took to the last improvement. When the chains are found to have moved, the losses watched
  start again; the time now does too. It used to count from the beginning still, so one false alarm after 2,000
  transitions kept the chains learning up to the cap of 4,000. The state and `OnlineEnd` add `last_move`.
- **Learning waits for a chain outside the bulk, as long again as the evidence took.** The stream's chart no longer
  changes, and a chain left out may never come in: on `pilots`, learning that ended with two chains 70 log-density
  units below the others left them there through 3.9 million gradients of the stream (R-hat 1.17). The wait is
  bounded, since a chain that cannot move, or that its own small step size keeps where it is, would hold learning to
  the cap (`outwaited`). While a chain is outside, `learning`, the report of how close learning is to ending, is at
  most the larger of the share of chains in the bulk and how long learning has waited for it.
- The plain `online_warmup` loop learns in segments of whole transitions and adapts no metric in the chart's frame.
  `initial_diagonal = true` still gives it 0.1.31's diagonal before the first chart, but no longer the entries'
  learning. `prewarmup_warmup` does not use `stage.metric`.
- **Regenerate emitted entries and start a new state.** The state adds `metric_directions` and
  `metric_variances`, and `inverse_mass` now also describes the model's coordinates before the first chart. The
  native `segment_tapes` function accepts `inverse_mass`, `metric_directions` and `metric_variances`, defaulting to
  the unit metric.
- Requires ReactiveKernelMethods 0.1.66 (its low-rank NUTS metric, and NUTS one leapfrog step at a time,
  natively too), ReactiveKernels 0.1.681 and ReactiveKernelsPPL 0.1.406.

## 0.1.40

- **A model without cells now runs the chart route.** `online_rkppl_model(built, plan; cells = (;))` and
  `Target(built, plan; cells = (;))` accept a model whose parameters are all shared, such as a pooled regression or
  a single-zone delay law, instead of refusing it with ``ArgumentError: `cells` names no effects``. `cells = nothing`,
  which BayesianRegressionModels' `rk_centering_cells` returns for such a model, means the same. Its chart is the
  Gaussian of the shared parameters alone (`m`, `L`), learned, checked and carried as with effects. The online entries
  run natively to their end and emit to C++ and wasm, and `online_inputs` gives no effects for such a dataset.
  A refit's trace reports NaN for the effects' losses and `rho`, as there are none.

## 0.1.39

- **Coupled cells now learn nonlinear centres from the model by default.**
  For a cell with `coupled = true`, the few-directions chart considers each scalar or cell-length vector
  that reads only shared coordinates, data and effects of earlier levels. Values reading only uncoupled
  effects can put those cells first. The chart also considers the log of each proven positive value.
  At each refit the chart trains on odd chains and scores on even chains, then swaps the groups.
  It adds the candidate that most reduces the cell's held-out centre loss, stopping when none
  reduces it by at least 1%.
- **Requires ReactiveKernelsPPL 0.1.406 and ReactiveKernels 0.1.681 or later** for the list of model
  values and for reverse differentiation of many scalar and vector outputs together.
- **Control the pool with `centre_candidates`** on each cell. The default `:model` uses the model's values.
  A tuple such as `(:curve, :rate)` restricts the pool to those names. Use `:none` to restore the previous
  centre. The chart always retains declared `centre_features`. They count first toward the per-cell budget
  set by `FewChartFamily(directions; centre_slots = 8)`. The first chart needs two extra rows per available
  slot in the cell with the most available features, even when the candidate pool is much larger.
  An explicit `EffectChartFamily()` continues to work for cells with no declared features.
- When directions span all the effects in a level, its fit now leaves the residual diagonal zero.
  This prevents roundoff from magnifying the centre coefficients of small cells.
- **Read the selected names** with `PreWarmupHMC.centre_picks(t, report)` after `online_step`. This reports
  the proposal even when rejected. Pass the control instead of the report to see the candidates used by
  the active chart. Use the same target or model record throughout the run.
- **Regenerate emitted entries and start new runs after upgrading.** The learning window stores the chain
  of each draw in `WC`, and the trace appends candidate indices after its usual scalar fields. A chart
  family's refit now takes `refit(X, GX, w, chains, levels, fc)`. For carried draws without chain identifiers,
  the initial refit uses the first and second halves of the positive-weight rows as its folds.

## 0.1.38

- The optional chart sampler now requires WarmupHMC 0.3.45 or later. Its error message explains whether an omitted
  chain ended with a nonfinite log density, was still warming up or kept too few draws. When enough chains completed,
  the message identifies a stop request or a nonzero status without reporting a shortfall. The rules for counting
  chains and stopping the run are unchanged.

## 0.1.37

- **Held-out frame gradients and per-coordinate chart loss for every chart family (`frame_draws`, `frame_loss`).**
  - The `frame` entry (`online_frame_map!`, `entries.frame`) now takes model gradients `GD` alongside positions `D` and
    returns frame gradients `G` alongside frame positions `R` and `holds` through the family's own `frame_rows` (for
    `EffectChartFamily`, single-level `FewChartFamily`, and multi-level `FewChartFamily` with nonlinear `centre_features`).
    Regenerate emitted `E.frame` modules to pass `GD` and read `G`.
  - `frame_draws(entries, control, D, GD; data)` and `frame_draws(entries, fit, D, GD; data)` map draws and gradients
    into the chart's own frame without evaluating the density and return `(; R, G, holds, loss)`, skipping the two
    `O(d²M)` condition-number SVDs. Passing a `draws_chart` `fit` tuple scores `loss` under the exact metric
    `carried_start(entries, fit)` installs while keeping `R` and `G` in the chart's frame for re-scoring. The 3-argument
    `frame_draws(entries, control, D; data)` form remains backward-compatible.
  - Added `PreWarmupHMC.frame_loss(R, G; inverse_mass, metric_valid, directions, variances, centre)` and
    `PreWarmupHMC.frame_loss(R, G, metric::NamedTuple)`, backed by a single-source `@traceable` kernel
    (`online_metric_column_loss`), returning the per-coordinate standard score-matching loss `mean((z_i + g_{z,i})^2)` in
    model coordinate order in `O(d k M)` for unit, `metric_valid`-gated diagonal, and diagonal-plus-low-rank metrics
    (`diag(√D) (I + U (S - I) U') diag(√D)`), as well as raw model-coordinate baselines with an optional training-fitted
    `centre`.

## 0.1.36

- **Native entries compile once across models, cell sets, dimensions, row counts and chart families.** Previously,
  `Target(built, plan; cells)` exposed each ReactiveKernelsPPL model's prepared sampler, query and pullback types in
  its type parameters, and the native bindings of `online_entries`, `segment_online_nuts`, `reactive_online_nuts` and
  `online_native_search` captured `Target` and chart-family closures directly in their workspace types. Each new model,
  cell set or chart family therefore built a distinct `JuliaWorkspace` type and recompiled the entries (often 10 to 20
  minutes on large models). The `Target` wrappers and native entry bindings are now concrete non-parametric callables
  behind function barriers, and native NUTS and step-size search drive their gradient sites through
  `ReactiveKernelMethods.bind_julia_oracle`. Across synthetic and `@rkppl` models on `ReactiveKernelMethods 0.1.69`
  with `ReactiveKernels 0.2.16`, `draws_chart` + `frame_draws` for a second model or cell set drops from minutes (or
  multi-minute hangs) to ~1–2 s, and `online_start` to ~0.2 s; cold first-use compilation also shrinks with
  `ReactiveKernelMethods >= 0.1.68`, and with `ReactiveKernelMethods >= 0.1.70` `online_step` drivers also share across
  models and families (dropping a new model's first `online_step` from ~27–31 s to ~2–3 s, `0.1–0.9 s` compile).
- **The effects chart's native refit prepares each power-of-two row bucket lazily on first use.** `online_chart_refit`
  for `EffectChartFamily` no longer eagerly prepares a full-window workspace of size `rows` when a scoring call only
  uses fewer draws.
- Public APIs, emitted C++/wasm/JAX entries, state layouts and numerical results are unchanged (no regeneration needed).

## 0.1.35

- **Gradient-aware balanced diagonal metric for saved draws (`draws_chart`, `draws_start`, `online_scaled_draws_fit!`).**
  - `draws_chart(…; metric = :diagonal)` (and `draws_start` / `completion_warmup_mcmc(…; adaptation = :chart, draws = …)`)
    now passes the chart map's already-computed frame gradients (`into[3]`) alongside frame positions (`into[1]`) to
    `online_frame_metric`, setting `inverse_mass[k] = sd(r_k) / sd(g_k)` via a shared `@traceable` helper
    `online_diagonal_scale` also used by `online_diagonal_fit`.
  - Drops 0.1.29's asymmetric linear `1 / n_eff` variance floor toward one; the `(1 - 1 / n_eff)` factor cancels in
    `sd(r) / sd(g)`.
  - Preserves `frame_sd` as the frame position sample standard deviation, requires `n_eff > 1` and positive finite
    spread in both frame position and frame gradient for `metric_valid[k]` (leaving `1.0` and `false` otherwise),
    keeps `SCALED_DRAW_OUTPUTS`, `ONLINE_STATE`, `carried_start`, and the emitted C++ entry ABI unchanged, and
    requires zero extra density evaluations or `frame_rows` passes.

## 0.1.34

- **Faster per-effect chart refits across all targets (`online_refit_effects`, `refit_effects`).**
  - Effects whose prior log scale and noise log scale are constant across active rows factor the shared weighted normal
    matrix once per refit, batch the regressor products, and evaluate all zoom candidates in scalar arithmetic.
  - Varying-scale effects group identical prior log-scale columns (contiguous or interleaved), project candidate weight
    matrices through an adaptive orthonormal basis with an exact fallback (and a memory-bounded direct path for very
    large shared-parameter counts), factor normal matrices with column-major right-looking Cholesky (forward-only
    during zoom levels), and cache Level-1 and Level-2 Cholesky factors per group.
  - Companion per-row loops in `online_rows_cotangents` and `online_gaussian` now use matrix products, and the plain
    reference `effect_profile` uses BLAS and Cholesky instead of walking columns in a triple loop.
  - Single-source `@traceable` implementation emits to Julia, JAX, portable C++, and wasm32; results agree with 0.1.33
    at rounding level (`~1e-14` relative).
- **Opt-in multi-threading for native effects refits.** `draws_chart`, `draws_start`, `refit_chart`, and
  `refit_effects` accept `tasks` (`1` by default, or `entries`'s `refit_tasks` for `draws_chart` / `draws_start`), and
  `online_entries` accepts `refit_tasks = 1`, to spread varying-scale effects across Julia threads using the same
  single-source refit per block. Stays single-threaded by default so callers already parallelizing chains or fits do
  not oversubscribe.

## 0.1.33

- **A stream barrier's maps cost what the kept draws cost, not what the buffer holds.** The coordinator mapped all
  `chains * rounds_per_batch` columns of its buffer into model coordinates however few draws had been kept. Each kept
  draw is now mapped alone when its trajectory ends, by `online_group` (so in parallel, if the groups run so) and by
  `online_step`, and the coordinator maps none. A larger `rounds_per_batch` now spreads a barrier's fixed work over
  more rounds.
- **Fewer copies of the buffers and the store.** `online_step`, `online_group`, `online_absorb` and
  `online_coordinate` no longer copy every array they are given (they read them and return new ones, as before), the
  store of kept draws is written once a barrier, and putting the groups' records in round order no longer reads every
  record for every round.
- `online_step` and every grouping still give the same draws, bit for bit. Draws can differ from 0.1.31's in the last
  bits, as a map of one row may round differently from a map of many.
- **Regenerate emitted entries together.** A group's record now holds its kept draws in model coordinates, so a
  group, absorb or coordinate entry from an earlier version must not be mixed with these. The state is unchanged.

## 0.1.32

- **Chart learning's own work is linear in its length.** The chart is now refitted once the transitions so far
  have grown by `refit_growth` (default 0.1) since its last refit, not after every segment. A refit costs about what
  its weighted draws cost, and those grow with the transitions, so refitting after every segment cost time quadratic
  in the learning length. On the new schedule all refits together cost a fixed multiple of the last one. A segment
  without a refit scores the incumbent on its new draws (the current chart, or before the first chart the diagonal
  metric), so the evidence that ends learning is updated every segment. Pass `refit_growth = 0` in the settings to
  refit after every segment as before. Regenerate emitted entries and start a fresh state: the step takes
  `refit_growth`, and the state carries `refit_at`.
- **Chart learning with few chains ends on its evidence.** The learning-shift test now compares its paired
  statistic with Student's t quantile at the paired chains' degrees of freedom, computed exactly. The former
  bound was too small at 2 to 4 degrees of freedom: with 4 chains and 31 shared values it was 16.0 instead of
  30.1, so the test reset the evidence 6.5 times as often as its 1% design and learning could run to its cap.
  At 16 chains the bound grows by about 2% (5.3 to 5.4 at 31 shared values). Learning can end at a different
  transition at every chain count.
- **The effects chart's native refit reads only the rows that carry weight.** It no longer reads the whole
  16,000-row window. The rows are padded to the next power of two, so the refit is prepared for a few row
  counts. The population Gaussian now computes each row's terms once for all shared values, not once per pair.
  Native refits change only by rounding (about 1e-11 relative). Emitted C++ and JAX entries keep the window's
  static size.

## 0.1.31

- Cold starts and cold fallbacks now use a diagonal inverse mass from the first transition.
  Each coordinate is fitted from the finite starts and their gradients, using the ratio of position to gradient
  standard deviations. A coordinate without spread keeps unit inverse mass. Until a full chart
  has enough training rows, each learning barrier with at least two usable rows refits the metric
  from the weighted window and searches the step sizes again. Chains between searches keep the plain
  gain until a chart is held. The 0.1.26 per-chain update applies after that. The tree depth limit is
  unchanged.
- A full chart needs 32 training rows for the effects family or `2(1 + F + K)` for the
  few-directions family, with F centre features and K directions per level. Previously, p shared parameters
  raised these thresholds to `max(32, 2(1 + p))` and `2(1 + p + F + K)` respectively.
  Below the old thresholds the fit regularizes shared slopes and shrinks the position and
  gradient covariances toward their diagonals. The row thresholds also apply to fits from
  carried draws and to the final chart refresh.
- The first chart replaces the diagonal metric if its loss on the newest, held-out segment
  is no larger. Learning can settle on the diagonal metric. A chart learned from scratch uses unit
  inverse mass in its own coordinates. Saved charts keep their 0.1.29 frame metric.
  The plain `online_warmup` loop keeps its defaults.
  To compare the two paths, set `initial_diagonal = true` with the per-effect `segment_online_nuts`
  transition and `ending = :evidence`. Learning reports then include the diagonal state.
- **Regenerate emitted entries and start a new state.** The state adds `uncharted_centre`,
  `uncharted_var` and `uncharted_rows`. The existing `inverse_mass` field still describes the chart frame.

## 0.1.30

- **ReactiveKernels 0.2 is supported** beside the 0.1 line, whose floor stays 0.1.656. The kernels the package
  defines, including those `online_rkppl_model` builds, already follow 0.2's rules, so no code changed. With
  ReactiveKernels 0.2 the resolver takes ReactiveKernelsPPL 0.1.417 or later and ReactiveKernelMethods 0.1.60 or
  later, the first releases that admit it.

## 0.1.29

- **Saved-draw starts now fit a fixed diagonal inverse mass in the chart's frame.** Seeded trajectories can
  change. For the previous behavior pass `metric = :unit` to `draws_start` or inside `draws` for chart completion.
  Bare carried charts and cold starts still use unit mass.
- **Inspect the fit** with `draws_chart(...; metric = :diagonal)` and pass it to `carried_start(entries, fit)`.
  Chart-only scoring remains the default for `draws_chart`. The fitted scales require no extra model evaluations.
- **Regenerate emitted entries and start a fresh state.** The new `scaled_draws` entry returns the metric.
  The carried entry takes `saved_mass` and `saved_valid`. State now includes `inverse_mass` and `metric_applied`.

## 0.1.28

- **The resumable state counts kept divergences** in `n_kept_divergent` and per chain in `kept_divergent`.
  Regenerate emitted entries and start a fresh state.
- **`completion_warmup_mcmc(...; adaptation = :chart)` reports `completion.divergent_fraction`** over the
  draws returned, or `nothing` without draws. When the run ends on evidence and this fraction exceeds
  `warn_divergent_fraction` (default 0.01), it logs a warning and sets `completion.selection_warning`.
  Set the threshold to 1.0 to silence the warning. It changes neither the stopping rule nor the draws.

## 0.1.27

- **Scoring saved draws skips sampler setup.** With a native target, `online_entries` now prepares the functions
  behind each entry on first use. `draws_chart` needs only the refit. `frame_draws` needs the map and its validity
  check. You can start chains later with the same entries. The first step, first use of groups or a read of
  `entries.bindings` prepares the NUTS segment, step-size search and bookkeeping, so their compilation time and
  any preparation errors move to that call. Supplied bindings and closed models keep their existing behavior.

## 0.1.26

- **A chain can recover a small step size faster while learning a chart.** After a segment run in a chart, each
  chain between searches applies the stream's individual step-size rule once to its mean acceptance. At a target
  of 0.95 a fully accepted segment can multiply the step by 1.84, up from 1.08. A mean acceptance of 0.875
  multiplies it by 0.69. The trace still reports the step used for that segment. The first chart still triggers
  a search for every chain, and the pool still starts only when learning ends.

## 0.1.25

- **Chart completion reports when effective sample size was sufficient.** `completion.checks` records the number
  of diagnostic checks, the first check to meet both ESS targets and how often the counted-chain or all-chain
  R-hat test still delayed completion. The summary also accompanies a quorum error. The stopping rule, defaults
  and draws are unchanged.

## 0.1.24

- **Live progress for `completion_warmup_mcmc(..., adaptation = :chart)`.** Pass a Treebars parent as
  `progress` and optionally a `description` to watch setup, learning, sampling and results. The sampler
  updates one child in place. With or without a display, `on_progress` receives every phase start and
  each new diagnostic check, including the last. Both are opt-in. `stop_requested()` remains the stop hook.

## 0.1.23

- **A coupled cell's `centre_features` may read another cell's effects.** Before, `Target` and `online_rkppl_model`
  refused such a feature (`centre features must depend only on shared parameters; they read transformed effect
  coordinates [...]`), so a model whose centre for one block follows another block's values had to keep that block
  as shared coordinates, outside the chart's effects. The few-directions chart now maps the read cell first.
  `PreWarmupHMC.centre_levels` places a cell after the last of the cells its features read. Cells that no feature
  reads share the last level. A level's centre reads the earlier levels' mapped effects. Mapping from frame to
  model and computing the gradient each take one pass per level. The inverse takes one pass. Models whose
  features read only shared values and data retain the one-level regression and control layout.
- **Each level has its own directions.** `FewChartFamily` gains `levels`, which `configured_family` fills in. The
  low-rank factor `UF` has a block of `min(directions, J)` columns a level, each fitted on that level's effects
  alone, with a counter-based test matrix drawn at that level's size. No direction couples two levels. For a fixed
  number of levels and directions, storage grows linearly with the number of effects. An emitted module can
  handle datasets whose cells change size.
- **Refused, naming the cells and features:** a feature that reads its own cell's effects (its centre would move
  with the values it centres), cells whose features read each other in a cycle, and a read the model graph does not
  resolve to cells.
- **The closed model record carries the levels.** `online_rkppl_model` returns `centre_levels` and `chart_levels`, a
  pure kernel from `data` to the positions of each level's effects, so emitted entries place the levels at run
  time. The native entries bind the same positions from `Target.centres.levels`.
- **Multi-level refits store zero coefficients for all-zero feature columns.** This removes roundoff in unused
  slots across backends. Features that vary on a very small scale retain their fitted slopes.
- **Checks.** A synthetic model with two and three levels (`test/centre_model.jl`, `LEVEL_CENTRE_MODEL`): the levels
  and both refusals, the round trip (2e-12), the gradient against finite differences, the log volume against the
  Jacobian's log determinant, the row maps, the refit's block structure, exact recovery of each level's Gaussian, and
  the closed model's kernels against the native ones. `bench/centre_targets.jl` (`centre_level_targets`) emits the
  three-level frame, inverse and refit: JAX within 1.4e-15 (refit precision 3.2e-15), C++ and wasm equal to native
  but for 5.6e-17 (libEnzyme `8c0a239e`).

## 0.1.22

- **`online_warmup` now applies the resumable entries' evidence rule for chart learning.** It holds out the
  newest segment to compare each candidate with the current chart and resets the loss history when shared
  positions or gradients move. This can change the first refit, step-size searches and when learning ends.
  `on_segment` reports the fit's training weights and `on_report` includes the stability reference.
  The historical `ending = :count` rule and the retained stream's stopping rules are unchanged.

## 0.1.21

- **A start from a fit's draws no longer evaluates the target where the caller gave the gradients.**
  `completion_warmup_mcmc(rngs, t; adaptation = :chart, draws = (; D, GD))` evaluated the target's gradient at every
  draw and then used `GD`, so a start from 1,000 draws cost 1,000 gradients that it reported as none
  (`initialization_gradient_calls` was 0). It now uses `GD` as given, nonfinite entries included, without evaluating
  the target; without `GD` it evaluates one gradient a draw, as before. The draws, the chart and the counts it reports
  are unchanged.

## 0.1.20

- **`online_entries` compiles and prepares each entry on its first use**, so the result holds only what its calls
  use. It compiled and natively prepared `start`, `carried`, `draws`, `step`, `weigh` and `result` (and compiled
  `frame`) and ran the start, whatever the caller went on to call, and an entry holds its arrays several times over,
  the chains' store and the window among them. So fitting and scoring charts from draws (`draws_chart`, `frame_draws`)
  held every entry a run needs. Now an entry, its prepared form and its inputs, and `state0`, `reports0` and `groups`,
  are made when a call or a read of the field first needs them, once (under a lock), and then kept; the fields read as
  before. On Gaussian targets with 16 chains and `capacity = 1000`, `draws_chart` and `frame_draws` then hold 78 MiB
  instead of 595 MiB at 220 coordinates and 500 rows, 145 MiB instead of 698 MiB at 1,000 rows, and 148 MiB instead
  of 1,120 MiB at 420 coordinates and 500 rows. A cold run (`online_start`, `online_step`) holds 442 MiB instead of
  554 MiB at 220 coordinates and 500 rows.
- **`online_entries`' docstring gives the memory per coordinate**: building about 50 kB plus 0.16 kB a row of the
  window, scoring about 50 kB plus 0.64 kB a row, a cold run about 1.9 MB plus 0.22 kB a row more (about 125 bytes a
  chain and kept draw), so about 10 MB and 8 MB a coordinate with the default 16,000-row window.

## 0.1.19

- **`draws_condition` is `Inf` when the draws' covariance is singular**, instead of throwing or returning a large
  number that reads like a measurement. With no more draws than coordinates the covariance always is (`n` draws vary
  in at most `n - 1` directions): its smallest eigenvalue came out as a rounding error, and a negative one made the
  square root throw a `DomainError` that named neither the draws nor the function, through `frame_draws` too (its
  `condition` and `diagonal_condition`). On 12 coordinates, 6 and 12 draws threw, and 12 draws scaled by their
  standard deviations gave 3e8. Such draws now return `Inf` at once, without the eigenvalues, and so do draws that
  vary in fewer directions than there are coordinates, to rounding (`rank`'s default tolerance). Fewer than two draws,
  or a number that is not finite, still give `NaN`.
- **It is computed from the singular values of the draws minus their mean** rather than the covariance's eigenvalues:
  the same number (the singular values are the eigenvalues' square roots up to one factor), but no rounding error can
  make the smallest negative, and conditions up to about `1 / (d * eps)` are resolved. Draws constructed with a
  condition of exactly 1e7 gave 9.96e6 before and 1.0e7 now; with 1e12 the old way threw, the new gives 1.0e12. On
  one thread, 524 coordinates and 1,000 draws take 0.03 s (0.05 s before), 1,500 and 3,000 take 1.3 s (0.8 s before).

## 0.1.18

- **The entries can be compiled while the package image is built**, so a fit process does not compile them before its
  first draw. `online_entries` compiles about thirteen minutes of code in a fresh process, nearly all of it the same for
  every model. With the preference `[PreWarmupHMC] precompile_workload = true` in an environment's
  `LocalPreferences.toml`, the extension with ReactiveKernelMethods builds the entries for three small hand-written
  models (each chart family, with and without a centre feature) and runs their start and one step while its image is
  built (`ext/precompile_workload.jl`, with PrecompileTools). On one thread of a loaded host (load 30 to 57 on 32
  CPUs), in a fresh process, the first model's `online_entries` (the tests' coupled cell with a centre feature) took
  127 s instead of 779 s (compilation 121 s instead of 772 s, 1.9 GB allocated instead of 28 GB), its first
  `online_step` 33 s instead of 40 s. Two further models in the same process (the cell without the feature, eight
  schools) took 165 s and 186 s instead of 212 s and 223 s: each model still compiles its own part. The image then
  takes about 35 to 40 minutes to build instead of 2 (2,036 s and 2,465 s against 117 s, on that host), with about
  15 GB of memory at its peak, and is built again whenever PreWarmupHMC or a dependency changes. The workload is
  therefore off by default: turn it on where many fit processes run on one set of versions, not in a checkout whose
  source changes often. The preference is PreWarmupHMC's, `PreWarmupHMC.PRECOMPILE_WORKLOAD`, since an extension's
  preferences cannot be set.
- **PrecompileTools and Preferences are direct dependencies.** Both were already in every environment through
  ReactiveKernelsPPL.

## 0.1.17

- **The warm-up's effects refit sums over rows with array operations.** In the ReactiveKernelMethods entries,
  `online_refit_effects` fitted each candidate scale of a zoom level with its own loop over the window's rows. In
  emitted JAX that loop ran once per row, candidate, zoom level and effect, and on a GPU each iteration pays a launch:
  on the test GPU it was 83% of the toy's step. Each candidate's sums are now array reductions over the rows up to
  the last one that carries weight: its terms as vectors, one matrix product for the right-hand side and one for the
  normal matrix. Each row's terms are those of `refit_effects`; the sums run in another order, so the chart differs
  from the plain Julia's in the last bits (relative differences up to 1e-14 on synthetic windows of up to 16,000 rows,
  the same scales chosen). On that GPU the toy's step takes 16.2 s a call instead of 115.9 s (calls 3 to 7,
  ReactiveKernels 0.1.651, every output within 4.3e-10 of native). Under JAX on one CPU core it takes 0.21 to 0.26 s
  instead of 0.09 s: JAX keeps the window's static size, so the masked arrays work on rows the old loop skipped.
  Natively, one refit of 207 effects takes about half the time (one thread: 0.96 s to 0.51 s at 1,000 filled rows,
  12.5 s to 6.7 s at 16,000).
- **The refit's Gaussian step for the shared values sums over rows with array operations too** (`online_gaussian`).
  Its weighted means, covariances and losses are reductions over the window's rows of `bam_full_step`'s terms, and
  each row's term of the population loss is one entry of a comprehension over the rows; only the order of the sums
  changes (relative differences up to 5e-15 on synthetic windows of up to 16,000 rows, the same Gaussian kept or
  refused). On that GPU the toy's step then takes 11.8 s a call instead of 16.2 s (calls 3 to 7, every output
  within 4.3e-10 of native); under JAX on one CPU core 0.18 to 0.21 s instead of 0.21 to 0.26 s. Natively it is a
  little slower, 19 ms instead of 7 ms for 207 effects, as its column slices are copies.
- **The count of the window's weighted rows is one reduction** (`online_count_positive`), the same integer: 32,000
  fewer loop iterations in each call of the toy's emitted step, a gain within the GPU's spread between calls.
- **The chart's per-row quantities are comprehensions over the window's rows and effects** (`online_parts_rows`,
  `online_rows_cotangents`, `online_effect_inputs`). Each entry is the loop's own expression, sums over the effects
  included, so the results are bit for bit those of the loops (windows of 0 to 16,000 rows, 0 to 207 effects, 0 to 5
  shared values), and emitted JAX computes the rows together (one `jax.vmap` per axis) instead of one loop iteration a
  row and effect. Natively they are no slower, and `online_rows_cotangents` allocates 239 MB instead of 428 MB at 207
  effects and 16,000 rows. With the regressors below, on that GPU the toy's step then takes 3.4 to 4.6 s a call instead
  of 11.1 to 12.4 s (calls 3 to 15, every output within 4.3e-10 of native), and under JAX on one CPU core 0.16 to
  0.21 s, as before; compiling it takes longer (about 230 s a call on the GPU instead of 140 to 160 s).
- **The regressors' weighted centre and spread are array reductions** (`online_regressors`), and each standardised
  column is one slice write: only the order of the sums changes (centre and scale within 7e-14 relative, the
  regressors within 8e-15 absolute, on synthetic windows of up to 16,000 rows).
- **The README says the step emits to JAX**, as it has since ReactiveKernels 0.1.634.
- **ReactiveKernels 0.1.656 or later**, for C++ broadcasts over matrices (0.1.650), C++ slice writes (0.1.654) and
  JAX comprehensions over several iterators (0.1.656); the compat floor was 0.1.650.
- **The refit's C++ has matrix-vector products.** The portable source then includes `Eigen/Core` unless compiled with
  `-DRK_CPP_MATVEC_LOOP` (plain loops, ReactiveKernels' C default) or `-DRK_CPP_MATVEC_BLAS`.
  `bench/online_cpp_check.jl`, which the tests run, compiles with `-DRK_CPP_MATVEC_LOOP`.

## 0.1.16

- **Draws in a chart's frame, without sampling.** `frame_draws(entries, control, D)` maps draws `D` (model
  coordinates, one a column, any number of them) into the frame of a chart `control` of the entries' family, such as
  the one `draws_chart` fits from the same draws, and returns `(; R, holds, condition, diagonal_condition)`. The map is
  the family's own, the one the entries use, so it serves the per-effect and the few-directions chart alike; it
  evaluates no density. `holds` says whether the chart holds every draw (otherwise `R` and `condition` are `NaN`).
  `condition` is how far from round the draws are in the frame and `diagonal_condition` the same for a diagonal
  metric fitted to the draws: `draws_condition(X)`, the square root of the largest over the smallest eigenvalue of
  the draws' covariance, which `default_family`'s docstring quotes. Their ratio says what a chart gains on a diagonal
  metric before any sampling; rows of `R` give one cell's. A control whose flag is 0 (no chart) or of another length
  is refused.
- The map is a new entry, `entries.frame`, written once as a ReactiveKernelMethods method like the others and emitted
  with `cpp_source(entries.frame; bindings = (; bindings.frame_rows, bindings.sits))`: one compiled module serves
  datasets of other dimensions. It is prepared natively on its first call, so entries that never map draws do not pay
  for it, and entries built with `prepare = false` map draws too.

## 0.1.15

- **The pooled step size settles when chains often leave the pooled range (batched-nuts 0.1.26).** A chain whose own
  step size is more than a factor of four from the chains' median adds nothing to the shared step size. It used to
  take the evidence it had given with it, while the step-size clock kept counting that evidence. The clock asks for
  the evidence to double after the step size last moved, so once most of it had been dropped the step size had to hold
  far longer than the pool kept. At a `target` of 0.95 one trajectory rejected outright divides a chain's own step
  size by 3.9, which takes it out of the range, so chains left often. On a simulated 65-coordinate negative-binomial
  model with two random walks (16 chains, two coupled cells), 99.5% of 362,272 reports had been dropped, the step size
  last moved at report 361,991, and after the chart was learned (transition 175) no chain stopped warming up within
  2,150 s; 3.7% of the transitions were divergent. A chain that leaves now keeps what it gave while inside and adds
  nothing until it is back; all step-size evidence is still dropped when the chains' median moves by the factor. The
  same run now settles 23 s after learning and ends on the evidence after 826 s (max R-hat 1.009, smallest bulk ESS
  1,631, tail ESS 864, 20 divergent transitions of 61,585 kept, 4.26 million gradients). Its one-walk variant ends as
  before (R-hat 1.008, smallest bulk ESS 1,972, none divergent). `pooled_round!` and the pooled step size's method
  (`online_pooled_point`) change together; `drop_step_evidence!(P, restart)` no longer takes the chains that leave.
  batched-nuts' measurements of the change on funnels and Student-t targets are in its 0.1.26 changelog.
## 0.1.14

- Coupled cells can declare `centre_features`, named scalar or effect-shaped model quantities for a nonlinear
  chart centre. Their coefficients are learned locally per cell. Values and first-order derivatives come from
  the model graph; structural validation rejects features that read transformed effects. The empty declaration
  retains the linear family and its control layout.
- Resumable chart learning excludes the newest segment from a candidate's fit and compares the candidate with
  the current chart on that segment. Shared position and gradient changes reset the learning clock, using
  independent chains to estimate uncertainty. Retained sampling continues to use one frozen chart. The entry
  state gains `learning_reference`; regenerate emitted entries and start a new state after upgrading.

## 0.1.13

- **WarmupHMC's quorum sampler starts from a fit's draws.** `WarmupHMC.completion_warmup_mcmc(rngs, t::Target;
  adaptation = :chart, draws = (; D, GD, log_step))` fits the chart from the draws `D` (a `d × M` matrix, one draw a
  column in the target's coordinates, `M` at most the learning window's rows) and the gradients `GD` at them
  (`draws_chart`), starts the chains at draws resampled evenly from them (`carried_start`) and runs only the pooled
  step-size stream to the same end, with the same counting, `cut` and `(; results, completion)` as a cold call. No
  first stage runs and the chart is not re-learned. `GD` may be left out: the route then evaluates the target's
  gradient at each draw (`completion.initialization_gradient_calls`, one a draw; a draw whose log density is not
  finite is left out of the fit). `log_step` is a number or one a chain (NaN by default: each chain's step size is
  searched in the fitted chart). The route weighs every draw equally, so `draws` takes no `logw`.
  - `completion.chart.source` says where the chart came from: `:learned` (a cold call: learned in warm-up after the
    first stage), `:draws` (fitted from the draws and holding the starts) or `:cold_fallback` (the draws gave no chart,
    or the fitted chart does not hold the starts: the chains start cold from the draws and learn a chart in warm-up,
    as `draws_start` does, with a warning). `completion.chart.draws` holds the fit (`n_draws`, `used`, the refit's
    seven trace `numbers` and its `control`), `nothing` for a cold call.
  - With `draws`, `completion.first_stage` and `completion.seeds.first_stage` are `nothing` and each chain's
    `initialization_gradient_calls` is 0. Each RNG still gives its two seeds in the same order, so a chain's warm-up
    seed is the one a cold call with the same RNGs gives it.
  - `init` or `first_stage` beside `draws`, a `logw` or other key in `draws`, draws of another dimension, more draws
    than the window's rows, gradients of another shape and a `log_step` of another length are refused before any
    RNG is read.

## 0.1.12

- **A finished run's gradients are counted once.** `daily_result`'s `cost.sampling_gradients` read the run's state
  after its end through the look's count (`online_gradient_total`), which adds the stream's first evaluation and one
  gradient per chain a round. The end had already added the stream's rounds until its pool round to the NUTS count,
  so those were counted twice: `chains * (1 + pool_round)` too many, 2% to 24% of a day's sampling gradients on an
  EpiNow2 daily update (16 chains, pool rounds of 64 to 1,344). `online_finished_gradients(state)` counts a finished
  run as the plain loop does (`nuts + kept_nuts`, the first step-size search and the chart's model evaluations), and it
  equals the count of the look that ended the run.
- **WarmupHMC's quorum sampler runs PreWarmupHMC's route.** With WarmupHMC 0.3.36 or later loaded beside
  ReactiveKernels and ReactiveKernelMethods, `WarmupHMC.completion_warmup_mcmc(rngs, t::Target; adaptation = :chart,
  init)` runs the first stage from the points in `init` (a `d × m` matrix, `m` at least the number of RNGs, or one
  vector a chain), then the warm-up that learns its chart and the pooled stream, ended on evidence, and returns the
  `(; results, completion)` WarmupHMC's completion returns. Each RNG gives its chain two seeds, the first stage's and
  the warm-up's, so the same RNGs give the same draws.
  - A counted chain's result holds its first `cut` kept draws (those the end's evidence read) with their gradients and
    log densities, evaluated at the end (`completion.result_gradient_calls`, one gradient a draw), its bulk ESS per
    coordinate, its step size, its divergent draws and its gradients.
  - `completion` has WarmupHMC's fields (`policy = :chart_route`) and the route's own: the run's ESS and R-hat, `cut`,
    the chart, the first stage and the seeds. A chain that does not count is `:stuck`, with `stuck_reason`
    `:not_finite`, `:warming` or `:lagging`.
  - Costs: `gradient_calls` and `attempt_gradient_calls` are `nothing`. In WarmupHMC they count actual gradient
    requests, and the route counts the online run in lockstep, as the method's cost: `chains` gradients a round of
    the stream and the longest step-size search for every chain. (The entries compute a chain's whole trajectory
    when it starts, so a trajectory in flight at the end or at a learning barrier costs requests that count does not
    hold, and a chain's own search fewer.) `lockstep_gradient_calls` is the first stage's
    `initialization_gradient_calls`, the whole online run's `online_lockstep_gradient_calls` (learning, step sizes
    and the stream) and the `result_gradient_calls`, one gradient at each returned draw. `sampling_gradient_calls` counts the leapfrog steps behind every
    chain's kept draws, those of a chain left out and those beyond `cut` included, a chain's in its `chains` entry;
    `retained_sampling_gradient_calls` only those of the returned draws. The route counts gradients for the run, so a
    chain's `gradient_calls` is `nothing`. `elapsed_seconds` includes the results' gradients and ESS.
  - `min_completed` is a floor on the counted chains, none by default; below it, or when the run was stopped
    (`stop_requested`) or ended with a status, the call throws `WarmupHMC.CompletionQuorumError` with the outcome.
    `settings`, `family` and `first_stage` (`seconds`, `max_steps`, `states`, `rounds`) pass through to the route.
  - Keywords of WarmupHMC's windowed adaptation that the route cannot honour (`n_draws`, `checkpoint_dir`, `resume`,
    `overwrite`, `scale_centering`, `callback`, the admission thresholds, `progress`, `description`) are refused by
    name, before any RNG is read. Without `adaptation = :chart` the call is WarmupHMC's own, as before.

## 0.1.11

- `daily_result`'s `cost.chart_gradients` is 0 on a day the carried draws are enough (no run state passed). Such
  a day fits no chart, so the chart's rows cost no gradient, but they were still counted: on one day of an EpiNow2
  daily update the cost read 1,410 chart gradients for a day that spent none.
- A chain stuck at a non-finite log density no longer stops every chain's warm-up. Learning takes such a chain's step
  size to its floor (1e-290), where its own `1 / step^2` is infinite, and the median of those values that decides which
  chains pool the step size (`online_lane_median` in the entries, `pooled_lane_median` in plain Julia) was then
  infinite: no chain agreed with it, none ended its warm-up, and the stream ran to the host's bound with no kept draws.
  Only finite values take part in that median now. The stuck chain is left out of the pool, warms on, keeps no draws and
  is not counted; the others end their warm-up and the run ends on their evidence, in the resumable entries, in
  `online_warmup` and in `pooled_stream!` alike. Without such a chain nothing changes.
- The effects chart's refit costs what the rows with weight cost. Each effect's search scores its log scale at 133
  candidates (4 levels of 33 points, then the best), and each candidate summed every row of the learning window, rows of
  weight 0 included, with the whole normal matrix. So a refit cost the same whether 40 of the window's 4,000 rows
  carried weight or all of them: 4.2 to 5.1 s a refit in an EpiNow2 model compiled to a browser module (45 effects, 15
  shared values), over 60% of its run, while learning used 40 to 360 rows. Now a candidate sums only the rows with
  weight, the normal matrix's upper triangle (then mirrors it), and each row's `exp(-2 ls)` once per effect, in the
  entries' `online_profile` and in plain Julia's `effect_profile` alike. Measured at that size as a wasm32 module in
  Node: 0.09 s a refit with 40 rows of weight (4.1 s before), 0.27 s with 360 (4.3 s), 0.44 s with 680 (4.4 s), 1.05 s
  with 2,000 (4.3 s) and 2.34 s with all 4,000 (4.2 s); natively within 20% of these. The charts are the same to
  rounding (every `rho` the same, the rest within 3e-14): the lower triangle is now the upper one's mirror instead of a
  sum of the same products in another order.
- **Emitted entries refuse a call whose inputs hold different numbers of chains**. The group entry took its chain
  count from `seeds` alone: with `seeds` one short of an 8-chain record it ran 7 chains and returned status 0 with a
  7-chain result, where the native entry, whose preparation fixes every input's axes, refuses the call. `step`, the
  coordinating entry and `absorb` had the same gap: on the toy, one entry or column more or fewer in `seeds`, `mine`,
  `log_step`, the record's `R`, `F` or `next_t`, a group's part or the counts returned status 0 in some phase.
  `carried` copied a `log_step` of any length into the state. Each of these entries now checks first that every input
  holding one entry or one column a chain holds as many as the record (the columns of `R`; of `X0` for `carried`):
  otherwise `DimensionMismatch`, which an emitted module returns as status 1 with no output written
  (`online_chains_checked`, `online_same_chains`). Calls whose inputs agree run as before, and the chain count `C` is
  still written as `length(seeds)` in every routine, so it stays a size JAX knows while it traces. Checked on the toy
  (8 chains; groups of 3, 2 and 3), every entry emitted to C++ beside native: 54 step calls, 0 mismatches (worst
  3.4e-11), and 54 group calls, 0 mismatches (worst 5.6e-12), as before. Each entry called again with one input a
  chain longer or shorter: 165 calls (`step` in phases 0 to 3, the coordinating entry in 0, 1 and 3, the group and
  `absorb` entries in 1 and 3, `carried`), each status 1 with every output unchanged. test/test_online.jl: 6408 of
  6408.

## 0.1.10

- **`bulk` and `levels` are run-time inputs too.** Since 0.1.9 an emitted module takes every numeric setting at call
  time but these two:
  - `settings.bulk` was written into the inputs entry, so the emitted `online_inputs` gave the `bulk_band` of the
    build's `bulk` only, and a host that changed `bulk` had to compute `bulk * sqrt(d / 2)` itself. The entry now
    takes `bulk` beside `data` (`online_inputs(data, bulk)`) and gives `band`, `bulk_band` and `log_first_step` for
    it. `online_entry_inputs(entries; data, bulk)` runs it natively; `bulk` defaults to the one the entries were built
    with (`entries.entry_inputs.inputs.bulk`).
  - `settings.levels` (the zooms of the effects chart's search for each `rho`) was a constant of that chart's refit
    kernel, one of 1 to 16. It is now an input of `step`, the coordinating entry and `draws` (`entries.inputs.levels`,
    `entries.draws_inputs.levels`), which pass it to the chart family's refit binding, now
    `refit(X, GX, w, levels, fc)`. The few-directions chart's refit has no such search and ignores it.

  A host that emits the entries passes `bulk` to `online_inputs` and `levels` with the other inputs. What stays
  compiled: the model's code and the chart family. Checked on the toy, entries emitted to C++ for `levels = 4` and
  run with `levels = 2` against native entries built for 2: `step` 41 calls and the group entries 41 calls, 0
  mismatches, floats within 1.4e-13; `draws` the same chart bit for bit (the two `levels` give charts 1.6% apart).
  Before, the same step run differed by up to 3%. The emitted inputs entry at `bulk = 5` gives the inputs of entries
  built with `bulk = 5`, bit for bit. All emitted entries beside native ones (`entries_cpp`), 0 mismatches: effects
  chart 94 calls (worst 3.4e-11), few-directions chart 93 calls (worst 3.2e-10, in the trajectory's `PG`).
  test/test_online.jl: 6408 of 6408.

## 0.1.9

- **Barriers in the entries.** The `step` entry ends a chain's warm-up only at the end of a stream batch, as
  `pooled_stream!(...; barrier = true)` (0.1.6) does: a chain whose step size settles mid-batch warms on to the batch's
  end with the pooled step size as it settled, and a call yields only at batch ends, so it keeps up to
  `chains * rounds_per_batch` draws (`buffer`). The entries equal `online_warmup(...; barrier = true)` bit for bit. Its
  cost against the entries as they were, on the plain loop ended by the entries' evidence, 8 chains and 8 seeds a
  target:
  - the median paired ratio of ESS per gradient is 1.02 on the hierarchical toy with 8 units, 1.01 with 40 units and
    0.95 on eight schools. Single seeds range from 0.69 to 1.31, the spread of two runs whose chains end warming at different times;
  - 0 to 3 % more gradients, from warming on to the batch's end;
  - the same warm-up divergences, and none among the kept draws either way;
  - with 16 rounds a batch the ratios are 1.02, 1.00 and 0.97.
- **Group entries** (`online_entries(...; groups = true)`):
  - `online_group` steps any subset of the chains from one barrier to the next;
  - `online_absorb` copies a group's chains into the coordinator's record;
  - `online_coordinate` does the work at the barrier. In learning that is the learning barrier. In the stream it
    replays the warming chains' reports in (round, chain) order through the pooled step size, merges the kept draws
    in that order, then does the endings, the window, the store and the look.

  Any grouping gives `step`'s draws bit for bit, also one that changes between barriers. Checked: groupings 8,
  4 + 4, 1 each and 3 + 2 + 3 on the toy from a cold and a carried start, and on eight schools. A group's entry holds
  only its chains' state and its buffers for the barrier; the window and the store stay with the coordinator. The
  three emit to C++ as `step` does and equal the native entries (54 calls, 0 mismatches).
- **Settings at run time.** In an emitted module these are call inputs, not compiled:
  - the chain count;
  - `target`, `max_depth`, `segment` and `rounds_per_batch` (the two barrier cadences);
  - the other numeric settings, which enter the same way (`ess`, `rhat`, `look`, `tolerance`, `cap`, ...).

  Checked: C++ modules of `start` and `step` compiled for 8 chains at the default settings ran 6 and 12 chains,
  targets 0.7 and 0.9, depths 3 and 8, segments of 3 and batches of 16 and 32. One compiled for depth 3 ran depths 4
  and 10. Each run equalled native entries built for its settings: 0 mismatches in 409 calls. Depth 3 binds on that
  toy: it changes the run natively. The group entries, compiled for 8 chains, ran 6 chains in groups of 2 and 4 at
  other settings (89 calls, 0 mismatches).

  What stays compiled:
  - the model's code (density, gradient, prior) and the chart family's kernels, which the bindings close over. The
    data record's type is compiled, not its values: `online_entry_inputs` gives another dataset's inputs;
  - `settings.levels`, which is written into the refit's binding.

  Native entries are prepared for a fixed chain count and fixed settings: another chain count or other settings
  natively need another `online_entries`. Another dataset of the model does not: the group and coordinate entries
  take the model's `data` as `step` does since 0.1.8 (`prepare_with_data`).

## 0.1.8

- **Native entries take another dataset's runtime data without a new preparation** (ReactiveKernelMethods 0.1.55, which
  this version requires). Every native preparation whose method takes the model's `data` record now declares it the same
  for every call of a run (`prepare_julia(method; data = (:data,))`, one helper `prepare_with_data` in the extension):
  the online entries' start, carried start, draws chart and step, the first stage's start and step (`first_start`,
  `first_step`, `first_stage_run`), and the native chart bindings' maps and methods (effects and few-directions charts).
  Entries prepared on one dataset of a model therefore run another dataset's `data` of the same type, also one of other
  array lengths (a series of another length), with the same results as entries prepared on that dataset, bitwise;
  before, the native driver refused it (`DimensionMismatch: Julia transition array axes`), which the emitted C++ and
  wasm modules never did. The dataset's parameter layout (`effects`, `shared`, `form`) must still be the exemplar's;
  another dimension or other cells take the emitted module and `entry_inputs`. Tested in test/test_online.jl ("runtime
  data port and online_rkppl_model"), whose `toy_rkppl` now binds its observations (`| (; y)`): a keyword `y` only fixed
  it, so that model had no likelihood.

## 0.1.7

- **A cell can say `coupled = true`, and then the entries learn the few-directions chart by default.** A coupled cell is
  one whose effects the data hold only in combination, as a Gaussian process's or a spline's coefficients; a
  hierarchical model's groups, each with its own observations, are not.
  `cells = (eta = (location = 0.0, log_scale = 0.0, target = 0.0, coupled = true),)` in `Target(built, plan; cells)` and
  `online_rkppl_model`. The new `default_family(t)` / `default_family(model)` is `FewChartFamily()` (8 directions, at
  most the number of effects) when any cell is coupled, `EffectChartFamily()` otherwise, and it is now the default
  `family` of `online_entries`, `online_entry_inputs`, `online_closed_bindings` and `segment_online_nuts`. Why: the
  per-effect chart fits each effect's scale from gradients, which is its spread with every other coordinate fixed; for
  coupled effects that is several times their spread given the shared values. On an EpiNow2 model the learned per-effect
  frame had a condition number of 23.9 against 12.5 for a diagonal metric, and four directions gave 1.4.
- **A coupled cell also sets the entries' target acceptance to 0.95** (`default_settings(t)` /
  `default_settings(model)`, the new default `settings` of `online_entries` and `online_closed_bindings`;
  `COUPLED_TARGET`). A `target` passed wins; `default_settings(t; chains, cap = 2000)` changes other settings and keeps
  it. Why: at 0.8 the few-directions chart's larger steps diverge where a Gaussian process's scale is large and its
  data-pinned combinations narrow. On an EpiNow2 model (emitted modules, 8 chains, the same starts), the few-directions
  chart at 0.8 had not ended after 10.2M gradients, 13.3% of its kept draws divergent, against 0.54M and 7.6% for the
  per-effect chart. At 0.95 it ended in 0.33M gradients with 0.17% divergent (1.83 bulk and 3.12 tail ESS per 1,000
  gradients), and the per-effect chart in 1.16M with 0.07%.
- Both families were run on gp_pois_regr's eleven coupled coefficients from the same prior draws. Over 10 seeds of 8
  chains at `OnlineSettings(; target = 0.95)` the few-directions chart reached the end in a median 0.28M gradients
  against 0.46M, faster on every seed, with no divergences in either. At the default target 0.8 both diverged in the
  upper tail of the process's scale (median 3.2% and 1.7% of kept draws) and the medians were alike (0.60M and 0.52M),
  with runs from 0.18M to 10.3M.
- `Target` has a new field `coupled` (per effect), and the hand-written constructor a keyword `coupled =
  falses(length(effects))`; `online_rkppl_model`'s record a field `coupled`.
- `online_warmup` learns only the per-effect chart, as before. A `segment_online_nuts` transition of another family
  now refuses the per-effect chart's control with an `ArgumentError` (before, it would have read it as its own), and
  `online_entries` refuses a `nuts` built for another family than its `family`.
- Unchanged without a coupled cell: every default and every number the entries take. `online_warmup` keeps
  `OnlineSettings()`.

## 0.1.6

- **The daily update** (ext/online_daily.jl). Two entries and an end rule carry yesterday's weighted posterior draws
  into today's run:
  - **Weighing** (`weigh(X, lw0, lp0, lp1, ncarried, ess_prev, u; ess_target, k_gate, gate_share, prune,
    chart_rows)`): yesterday's log weights plus today's log density minus yesterday's at each draw, Pareto-smoothed
    as arviz_stats' `psislw` with `r_eff = 1` (equal to rounding on its reference vectors, test/psis_reference.jl).
    `share` is Kish's size of the smoothed weights over yesterday's, and the carried draws count for
    `ess_carried = ess_prev * share` unless `khat > k_gate` (0.7) or that falls below `gate_share` (0.1) of the
    target (`gated`: they count for nothing). `enough` says they alone reach the target: no gradient today. Weights
    below `prune / n` (1e-3) are dropped, `count` resamples `chart_rows` (4) times the target rows systematically
    for today's chart, and `mean_c`, `sd_c` are the weighted moments rule B tests against. Natively
    `daily_weigh(E, X, lw0, lp0, lp1; ess_prev, u, daily)`, the settings in `DailySettings`.
  - **Rule B** in the step entry's look: `online_step(E, seeds, state; carried = (; ess_carried, mean_c, sd_c))`
    ends the run once the fresh draws' bulk and tail ESS reach `ess - ess_carried` and, in every coordinate,
    `|mean_f - mean_c| / sqrt(var_f / bulk ESS_f + sd_c^2 / ess_carried)` stays below the two-sided normal
    quantile at family-wise `agree` (0.01, Bonferroni over the coordinates). R-hat is not asked; the standard end
    still ends the run if it comes first. Without `carried`, or on a gated day, nothing changes. The step entry
    takes four more inputs (`ess_carried`, `mean_c`, `sd_c`, `agree`), and `look_row` gains an 8th number, rule
    B's largest z (NaN unless carried draws count and the shortfall was met at that look).
  - **The day's result** (`result(X, lw, lpc, ncarried, ess_c, KS, kstride, counted, cut, ess_f)`): the carried
    draws that kept weight at `log(a) + lw`, then the fresh draws thinned to about `2 ess_f`, each
    `log(1 - a) - log(fresh)`, with `a = ess_c / (ess_c + ess_f)`; `lp` holds today's log density at the carried
    draws (NaN at the fresh ones, for the host). Natively `daily_result(E, X, lp1, weighed, state)`, which also
    returns the day's `cost` by stage: `weighing_evaluations` (one log density per carried draw),
    `chart_gradients` (one per chart row) and `sampling_gradients` (the run's, to its end).
  Both entries take the learning window's `rows` columns (16,000 by default) and emit with `cpp_source`, `jax_source`
  and RKM's `wasm_sources` (`E.weigh`, `E.result`); `OnlineEntries` gains `weigh`, `weigh_prepared`, `weigh_inputs`,
  `result`, `result_prepared` and `result_inputs`. The chart and the starts come from the weighted carried draws through
  the `draws` entry (`draws_start` on the rows `count` picks, `log.(count)` their log weights). The entries were checked
  natively against Gaussians with a known shift, and emitted to JAX and to a wasm32 module (run in Node) against the
  native calls.
- **The barrier rule, off by default** (the first step towards stepping groups of chains apart):
  `pooled_stream!(...; barrier = true)` and `online_warmup(...; barrier = true)` end a chain's warm-up only at the end
  of a batch (every `rounds_per_batch` rounds), if it is then in the bulk and was pooled when the pool settled or runs a
  step size at least a quarter of the shared one. Between barriers a chain reads nothing of the others. On toy targets
  (8 chains, 8 seeds) it took 0.7% to 2.0% more gradients (median), ESS per gradient and divergences within seed noise.
  With `barrier = false` nothing changes.

## 0.1.5

- **A chart fitted from carried draws before the first transition** (ext/online_entries.jl `online_draws_fit!`). A fifth
  entry, `draws(inputs, D, GD, logw, ndraws) -> (control, X0, numbers, used)`, fits today's chart from carried draws,
  the gradients the host gives at them (today's density's, or yesterday's posterior's: the entry evaluates no density)
  and a log weight a draw, with the learning's own `refit` from the family's default chart. `D` and `GD` take the
  learning window's shape (`rows` columns, 16,000 by default) and `ndraws`, runtime data, says how many leading columns
  hold draws; the rest is padding, read as rows of weight 0 as the window's unfilled rows are, so every target runs one
  shape and the native prepared form takes any count up to `rows`. A draw weighs `exp(logw - the largest)`, and one with
  any non-finite number weighs 0. The entry also picks the draws the chains start from (systematic resampling on the
  weights at `(k - 1/2) / chains`; evenly over the draws when no draw has weight). Below the family's `min_rows` usable
  draws its `control` is all zeros; the chains then start with the carried start, which checks the chart on the starts
  and otherwise starts cold, bit for bit, so the fallback is the carried start's. Natively `draws_chart(E, D, GD, logw)`
  pads its 1 to `rows` draws and runs the entry (more draws than `rows`: `ArgumentError`, naming a subset to pass; draws
  of another dimension: `DimensionMismatch`), and `draws_start(E, D, GD, logw; log_step)` runs it and the carried start.
  It emits as `cpp_source(entries.draws; bindings = (; bindings.refit))`. `OnlineEntries` gains `draws`,
  `draws_prepared` and `draws_inputs`. Yesterday's chart is not an input, so a model one or two coordinates longer than
  yesterday's is no obstacle.
- **The carried start checks the length of a raw chart vector** (ext/online_entries.jl, the carried kernel). A
  `control` whose length is not the family's is no chart: the entry starts cold, in every target. Before, only the
  native prepared form refused it, through ReactiveKernelMethods' generic check of array axes, and the C++ entry
  read the chart without checking its length. Natively `carried_start(E, X0, control, log_step)` refuses such a
  control with a `DimensionMismatch` that says to fit the chart from the carried draws or pass `nothing`.
- Unchanged: the start and step entries and every number they take; the carried entry for a control of the right
  length.

## 0.1.4

- **The resumable entries end only when every chain with kept draws agrees.** Until now the stream ended once the chains
  that count (at least half the median number of kept draws, and 8) reached the ESS target with R-hat below
  `settings.rhat`, and a chain left out for lagging was never looked at. On dyes after the first stage the five left-out
  chains, slow because of small step sizes, held `theta` near −2e5 while the ten counted ones held it near 1,500, and
  the run ended 290 standard errors from the reference. Now, once the counted chains meet the evidence, the look also
  takes the R-hat over every chain with at least 8 kept draws, each cut to the fewest (`online_with_draws`), and ends
  only if it too is below `settings.rhat`. A chain still warming up, including one stuck at a non-finite log density,
  has fewer than 8 and does not hold the end. `reports.look_row` gains a 7th entry, that R-hat (NaN when the look did
  not need it); entries 1–6 are unchanged. The entries' state is unchanged, but their emitted step is not: a host
  re-emits. The plain `online_warmup` still ends on `settings.draws`.
- **The first stage starts a lane again when its log density is not finite.** A lane stuck at −∞ was never judged to
  have stopped rising (its own history's differences are NaN), so it was handed on to the warm-up at −∞ with the pool's
  spare starts unused. It now starts again from the pool's next point, like a lane that stopped rising below the level.
  `prewarmup` also returns `below`: every lane handed on below the level (the stage ended it there, as `left_below`; its
  log density is not finite; or it is still running and has not reached the level since it (re)started), so a host can
  replace those starts.
- **A chain's warm-up ends only while it is in the bulk.** batched-nuts' rule ends a chain's warm-up once the pooled
  step size has settled and the chain's own step agrees with it, wherever the chain is. In the rerun of dyes after the
  first stage with the end rule above, every chain's warm-up ended in round 1,040, five of them while still on their way
  back from `tau_between` near −24 (log density −250 to −288; the bulk's upper quartile is −201). Their first ~1,000
  kept draws came from out there, rank R-hat did not see them, and the run ended on the evidence with `theta`'s mean at
  −1,908 against the reference's 1,528. Now a chain also has to be within the bulk band (`settings.bulk * sqrt(d / 2)`,
  as `in_bulk` and the chart learning have it) of the upper quartile of the chains' current log densities, in the round
  its warm-up would end; until it is, it warms on at its own step size. The pool settles as before. The resumable
  entries (`online_arrived`), `online_warmup` and `pooled_stream!` (new keyword `bulk_band`; `Inf`, the default, is
  batched-nuts' rule) apply it alike; `pooled_round!` and `online_pooled` take the chains in the bulk as a new keyword
  `arrived` (all, by default). A host re-emits the entries' step.
- Also first released here: the fix under Unreleased above, for a chain stuck at a non-finite log density, which landed
  without a version of its own.

## 0.1.3

- **A fourth online entry, `online_inputs(data)`** (ext/online_inputs.jl). It gives a dataset's eight per-series inputs
  of `online_start`, `carried_start` and `online_step` from its runtime `data` alone: `effects`, `shared`, `form`, the
  chart family's `default_control` and `min_rows`, and `band`, `bulk_band`, `log_first_step`. One compiled module then
  serves a series whose dimension, cell positions or number of shared values differ from the exemplar it was emitted
  with; emit it with the same `family` and `settings` as the others.
- `online_rkppl_model` returns a new field `layout`, a pure kernel `data -> (effects, shared, form)` read from
  ReactiveKernelsPPL's layout. It is `nothing` only where a cell owns part of a layout entry whose place moves with
  the data. `online_entries` takes a keyword `layout` and returns `entry_inputs`, `entry_inputs_prepared` and
  `entry_inputs_bindings`.
- `online_entry_inputs(E; data)` is new. For a model record with a `layout`, `online_entry_inputs(model, settings;
  data)` now gives the inputs of `data`'s own layout; before, it gave the exemplar's effects and shared values.
- Unchanged: the start, carried and step entries and every number they take.

## 0.1.2

- **The first stage** (`prewarmup`, `prewarmup_warmup`; ext/first_stage.jl, ext/first_stage_entries.jl, needs
  ReactiveKernelMethods). L-BFGS lanes from points such as prior draws run to the pooled MALA level. Then every step
  is a draw, and a lane that stays low starts again from the pool's next point. `prewarmup_warmup` runs it and then
  `online_warmup` from its end points. The stage is written once as kernels: the resumable entries `first_start` and
  `first_step` run natively, emit to portable C++ and to JAX, and draw their numbers inside from per-lane seeds,
  counter-based (`nuts_variates_kernel()`).
- **Behaviour change:** the chart of `online_warmup` and of the online entries learns only from chains in the bulk by
  default (`OnlineSettings(; learn = :bulk)`; `learn = :band`, from the arrival edge, is the former behaviour).
- **Chart families.** `online_warmup`, `segment_online_nuts` and `online_entries` take `family`, a `ChartFamily`:
  `EffectChartFamily()` (the default, the former chart) or `FewChartFamily(directions = 8)`, the few-directions
  chart. The few chart is opt-in and not better where it has been tried (pilots: 148 gradients per effective draw
  against 63). The entries hold the chart only as the family's control and read it through the family's bindings.
- Requires ReactiveKernels 0.1.590 and ReactiveKernelMethods 0.1.51.

## 0.1.1

- The step size's target acceptance is a setting. `OnlineSettings(; target)` (default `ONLINE_TARGET`, 0.8) is the mean
  acceptance every step-size rule of the warm-up aims at, in `online_warmup` and in the resumable entries
  (`online_entries`, whose step entry already took `target` as an input) alike: the gain after a segment, the first-step
  searches, the pooled step size of the stream and the dual averaging. `pooled_stream!` and `pooled_step_warmup!` take
  `target` as a keyword, `gain_step` as a third argument and `first_step_size` as a keyword. A target outside (0, 1) is
  refused (`online_target`). Behaviour at the default is unchanged.
