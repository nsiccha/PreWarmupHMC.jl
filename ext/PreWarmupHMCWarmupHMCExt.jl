# The chart route behind WarmupHMC's quorum sampler: `WarmupHMC.completion_warmup_mcmc(rngs, t::Target;
# adaptation = :chart, ...)` runs PreWarmupHMC's own route (the first stage, then the warm-up that learns its chart and
# the pooled stream, through the entries) and returns the `(; results, completion)` WarmupHMC's completion returns.
# With `draws` it starts instead from carried draws: the chart fitted from them (`draws_chart`), the chains started at
# them (`carried_start`), and only the step sizes adapted in the stream. With `checkpoint_dir` the route saves its run
# (the entries' state, the kept draws, the checks and the seeds) so that `resume = true` continues it where it stopped.
# Without `adaptation = :chart` a call goes to WarmupHMC's own method, as before this extension.
module PreWarmupHMCWarmupHMCExt

using PreWarmupHMC: PreWarmupHMC, Target, default_family, default_settings, window_size
using WarmupHMC: WarmupHMC
using ReactiveKernelMethods: coordinate_ess_rhat, worst_ess_rhat
using Treebars: ProgressNode, with_progress, update_progress!
using Serialization: serialize, deserialize
using Statistics: median

function WarmupHMC.completion_warmup_mcmc(rngs::AbstractVector, t::Target; adaptation = nothing, kwargs...)
    adaptation === :chart ||
        return invoke(WarmupHMC.completion_warmup_mcmc, Tuple{AbstractVector,Any}, rngs, t; adaptation, kwargs...)
    chart_completion(rngs, t; kwargs...)
end

# What a keyword of WarmupHMC's windowed adaptation would ask of the chart route, and why the route refuses it.
const REFUSED = Dict{Symbol,String}(
    :n_draws => "the chart route ends its kept draws on evidence, not on a count: every counted chain's bulk and " *
                "tail ESS reach `settings.ess` and R-hat is below `settings.rhat` " *
                "(`settings = PreWarmupHMC.default_settings(t; chains, ess = ...)`)",
    :scale_centering => "the chart route learns its own frame (the chart); scale centering belongs to the windowed " *
                        "adaptation",
    :callback => "the chart route has no warm-up windows; use `on_progress` to observe it or `stop_requested` to end it",
    :stuck_stepsize_ratio => "the chart route counts chains by its own rule (at least half the median number of " *
                             "kept draws, and 8, with every chain's draws agreeing)",
    :max_admitted_divergent_fraction => "the chart route counts chains by its own rule, not by their divergences",
)

function refuse(kwargs)
    isempty(kwargs) && return nothing
    lines = map(collect(keys(kwargs))) do k
        "`$k`: " * get(REFUSED, k, "a keyword of WarmupHMC's windowed adaptation, which the chart route does not take")
    end
    throw(ArgumentError("completion_warmup_mcmc(...; adaptation = :chart) refuses " *
                        join(map(k -> "`$k`", collect(keys(kwargs))), ", ") * ":\n  " * join(lines, "\n  ")))
end

# The first stage's starting points: a matrix of points as columns (its first `n` start the lanes, the rest are new
# starts for lanes that stay below the level) or one vector per chain.
pool_matrix(init::AbstractMatrix, d, n) = (size(init, 1) == d && size(init, 2) >= n) ? collect(Float64, init) :
    throw(ArgumentError("`init` holds $(size(init, 2)) points of dimension $(size(init, 1)); the chart route needs " *
                        "at least $n points of dimension $d, one a column"))
pool_matrix(init::AbstractVector{<:AbstractVector}, d, n) = pool_matrix(reduce(hcat, init), d, n)
pool_matrix(::Missing, d, n) =
    throw(ArgumentError("the chart route starts from points: pass `init`, a $d × m matrix with m ≥ $n (for " *
                        "example draws from the model's prior); its first $n columns start the chains. Or pass " *
                        "`draws = (; D)`, posterior draws to fit the chart from and start at"))
pool_matrix(init, d, n) = throw(ArgumentError("`init` must be a matrix of points (columns) or one vector per chain"))

const FIRST_STAGE_KEYS = (:seconds, :max_steps, :states, :rounds)

# What `draws` holds: the draws `D` (one a column, in the target's coordinates), the gradients `GD` at them (evaluated
# by the route when left out) and the chains' `log_step` (a number or one a chain; NaN searches a chain's step size in
# the fitted chart). The route weighs every draw equally.
const DRAWS_KEYS = (:D, :GD, :log_step, :metric)

# The carried draws checked before any RNG is read: `(; D, GD, log_step, metric)`, `GD` `nothing` when the route evaluates it.
function draws_checked(draws::NamedTuple, init, first_stage, d, n, rows)
    init === missing || throw(ArgumentError(
        "`init` and `draws` are two starts: with `draws` the chains start at the draws and no first stage runs; pass " *
        "one of them"))
    isempty(first_stage) || throw(ArgumentError(
        "`first_stage` sets the first stage, which does not run when the chains start from `draws`"))
    for k in keys(draws)
        k === :logw && throw(ArgumentError(
            "`draws` takes no `logw`: the chart route weighs every draw equally (weighted draws, as the daily update's, " *
            "go through `daily_weigh` and `draws_start`)"))
        k in DRAWS_KEYS || throw(ArgumentError("`draws` takes $(join(DRAWS_KEYS, ", ")); not `$k`"))
    end
    haskey(draws, :D) || throw(ArgumentError("`draws` needs `D`, the draws, one a column"))
    D = draws.D
    D isa AbstractMatrix{<:Real} || throw(ArgumentError("`draws.D` must be a matrix of draws, one a column"))
    M = size(D, 2)
    size(D, 1) == d || throw(DimensionMismatch("the draws have $(size(D, 1)) coordinates, the target $d"))
    1 <= M <= rows || throw(ArgumentError(
        "$M draws, but the chart is fitted from 1 to the learning window's $rows: pass a subset, for instance the " *
        "columns `round.(Int, range(1, $M; length = $rows))`"))
    GD = get(draws, :GD, nothing)
    GD === nothing || GD isa AbstractMatrix{<:Real} && size(GD) == size(D) ||
        throw(DimensionMismatch("`draws.GD` must hold the gradients at the draws, a $d × $M matrix"))
    log_step = get(draws, :log_step, NaN)
    log_step = log_step isa Real ? fill(Float64(log_step), n) :
               log_step isa AbstractVector{<:Real} && length(log_step) == n ? collect(Float64, log_step) :
               throw(ArgumentError("`draws.log_step` must be a number or one a chain ($n)"))
    metric = PreWarmupHMC.draws_metric(get(draws, :metric, :diagonal))
    (; D = collect(Float64, D), GD = GD === nothing ? nothing : collect(Float64, GD), log_step, metric)
end
draws_checked(draws, init, first_stage, d, n, rows) =
    throw(ArgumentError("`draws` must be a NamedTuple `(; D, GD, log_step, metric)`; `D` alone will do"))

# The chains in groups for `threads` of Julia's threads: consecutive chains, as many groups as threads and no more than
# the chains, of `cld(n, groups)` chains (the last can hold fewer). A stretch between two barriers lasts as long as its
# largest group, so groups of that size are all it takes: 25 chains on 16 threads are 13 groups, 12 of two chains.
function chain_groups(n::Integer, threads::Integer)
    per = cld(n, clamp(threads, 1, n))
    [i:min(i + per - 1, n) for i in 1:per:n]
end

# `f(target, i)` for `i` in `items`, on as many tasks as `targets`, one target a task: the functions of a
# ReactiveKernelsPPL model keep work space, so one task at a time may call each (`PreWarmupHMC.replicates`). The results
# are in `items`' order; which task evaluates an item changes none of them.
function threaded_map(f, targets, items)
    out = Vector{Any}(undef, length(items))
    k = min(length(targets), length(items))
    @sync for slot in 1:k
        Threads.@spawn for i in slot:k:length(items)
            out[i] = f(targets[slot], items[i])
        end
    end
    identity.(out)    # of the results' own type, as `map` gives it
end

# The target's gradients at the draws, one evaluation a draw, on the tasks of `targets` (replicates of the target): NaN
# where the log density is not finite, so that the chart's fit leaves that draw out.
function draw_gradients(targets, D)
    GD = similar(D)
    threaded_map(targets, collect(axes(D, 2))) do t, j
        g = zeros(size(D, 1))
        v = Float64(t.density(g, D[:, j]))
        GD[:, j] .= isfinite(v) ? g : NaN
        nothing
    end
    GD
end

# The draws' gradients and the target evaluations they cost: the caller's `GD` as given, nonfinite entries included,
# for none, or the target's at the draws, one evaluation a draw, when the caller gave none.
carried_gradients(targets, carried) =
    carried.GD === nothing ? (draw_gradients(targets, carried.D), size(carried.D, 2)) : (carried.GD, 0)

# The chart driver owns its histories between barriers. One group steps
# every chain directly. Several groups run concurrently on separate targets,
# then join before the coordinator writes any history or takes a look.
struct ChainSteps{E}
    entries::E
    groups::Vector{UnitRange{Int}}
    run::Vector{Any}    # run[g](seeds, record, chains) -> part, one per group
    masses::NamedTuple  # which counted chains a look may leave out for their mass
end

function chain_steps(ext, E, targets, groups, masses)
    ext.prepare_group!(E, length(groups[1]))
    length(groups) == 1 && return ChainSteps(E, groups, Any[], masses)
    workers = [ext.group_worker(E, targets[g]) for g in 2:length(groups)]
    foreach((w, g) -> ext.prepare_group!(w, length(g)), workers, groups[2:end])
    run = Any[(seeds, record, chains) -> PreWarmupHMC.online_group(E, seeds, record, chains)]
    for w in workers
        push!(run, (seeds, record, chains) -> ext.worker_group(w, E, seeds, record, chains))
    end
    ChainSteps(E, groups, run, masses)
end

# The coordinator's call that prepares the first stretch from a start (`online_step` does that inside its first call).
# That call keeps no draw and takes no look.
function prepare_first(c::ChainSteps, seeds, s)
    record, r = PreWarmupHMC.online_coordinate!(c.entries, seeds, s)
    r.kept_count == 0 && isnan(r.look_row[1]) && !r.finished || error(
        "the coordinator's first call kept $(r.kept_count) draws (look $(r.look_row[1]), finished $(r.finished)); " *
        "it only prepares the first stretch")
    record
end

# From one report to the next. A stop runs no stretch: `online_step` with `stop` takes its last look without one, and so
# does the coordinator when no group has run. A state that no call has stepped yet (`online_start`'s, `carried_start`'s,
# or a checkpoint of either) is prepared first, as `online_step` prepares it in its first call (the step-size searches,
# or the start of the stream); every call leaves the state learning, sampling or ended (phase 1, 3 or 4). A stop on such
# a state prepares nothing either: the coordinator's stop on it does what `online_step`'s does.
unprepared(s) = s.phase == 0 || s.phase == 2

function step_chains(c::ChainSteps, seeds, s; stop::Bool)
    length(c.groups) == 1 && return PreWarmupHMC.online_step!(c.entries, seeds, s; stop, defer_thinned = true,
                                                                          c.masses...)
    unprepared(s) && !stop && (s = prepare_first(c, seeds, s))
    if !stop
        parts = Vector{Any}(undef, length(c.groups))
        # every group joins before the coordinator reads any part, also when one fails
        @sync for g in eachindex(c.groups)
            Threads.@spawn parts[g] = c.run[g](seeds, s, c.groups[g])
        end
        s = PreWarmupHMC.online_join(c.entries, s, parts, c.groups)
    end
    PreWarmupHMC.online_coordinate!(c.entries, seeds, s; stop, defer_thinned = true, c.masses...)
end

# Why a chain that does not count was left out: the last look found that its region holds a negligible share of the
# posterior mass, its log density is not a number where it ended, the chart the others
# sampled in never held its point, it never ended its warm-up, or it kept too few draws to count.
left_out_reason(s, i) = s.low_mass[i] ? :low_mass : !isfinite(s.F[i]) ? :not_finite : !s.in_chart[i] ? :outside_chart :
                        s.warming[i] != 0 ? :warming : :lagging

# The last look's mass scores (online_mass.jl), `nothing` where the entries hold NaN: a chain that did not count or whose
# draws give none.
function mass_scores(ext, s)
    number(x) = isnan(x) ? nothing : Float64(x)
    best = ext.online_mass_reference(s.log_mass, s.log_mass_se)
    reference = best == 0 ? (; reference_log_mass = nothing, reference_log_mass_se = nothing) :
                (; reference_log_mass = number(s.log_mass[best]), reference_log_mass_se = number(s.log_mass_se[best]))
    map(eachindex(s.log_mass)) do i
        (; log_mass = number(s.log_mass[i]), log_mass_se = number(s.log_mass_se[i]),
           log_mass_ceiling = number(s.log_mass_ceiling[i]), reference...)
    end
end

# The chains left out for their mass and how far below the best chain each lies.
function low_mass_text(scores, chains)
    gap(i) = round(scores[i].reference_log_mass - scores[i].log_mass; sigdigits = 3)
    join(("chain $i ($(gap(i)) nats below the best)" for i in chains), ", ")
end

const NO_CHECKS = (; n = 0, first_ess = nothing, waiting_for_rhat = 0, waiting_for_rhat_all = 0)

# Only the cut identifies a fresh check. Between checks progress and R-hat retain their last values.
# The standard rule fills column seven only after the counted chains pass, with NaN for invalid agreement.
# A passing screen may still be waiting for confirmation on the complete prefixes.
function record_check(checks, s, r, settings)
    isnan(r.look_row[1]) && return checks
    (; n, first_ess, waiting_for_rhat, waiting_for_rhat_all) = checks
    n += 1
    if r.progress == 1   # the smaller of bulk and tail ESS has reached the target
        first_ess === nothing && (first_ess = n)
        if !(s.rhat < settings.rhat)
            waiting_for_rhat += 1
        elseif !(r.look_row[7] < settings.rhat)
            waiting_for_rhat_all += 1
        end
    end
    (; n, first_ess, waiting_for_rhat, waiting_for_rhat_all)
end

# Give the entry's rank calculation the same chain-major layout as KS, without flattening a second history.
# Its scratch holds one coordinate at a time. Only the chains selected by the mask are indexed.
struct KeptPrefixes{T} <: AbstractMatrix{Float64}
    X::T
    d::Int
    cut::Int
end
Base.size(p::KeptPrefixes) = (p.d, length(p.X) * p.cut)
function Base.getindex(p::KeptPrefixes, j::Int, k::Int)
    c, i = divrem(k - 1, p.cut)
    p.X[c + 1][i + 1][j]
end

# The row from a fresh unthinned look already describes the full sample. A previously finished checkpoint
# may have only the bounded store's numbers, so without such a row always read the saved draws.
# `low_mass` are the chains the look left out for their mass. Its verdict holds for the full draws too.
function chart_evidence(ext, X, kept, stride, settings; row = nothing, low_mass = falses(length(kept)))
    counted, cut = ext.online_admitted(kept, ext.online_counted(kept)[1], low_mass)
    eligible, cut_all = ext.online_admitted(kept, ext.online_with_draws(kept)[1], low_mass)
    stored(n) = n == 0 ? 0 : ext.online_stored_cut(n, stride)
    sample = (; kstride = stride, stored_cut = stored(cut), stored_cut_all = stored(cut_all), cut_all)
    ess_bulk = ess_tail = rhat = rhat_all = NaN
    finite = finite_all = bulk_met = tail_met = rhat_met = all_met = nothing
    if cut > 0
        d = length(first(X[findfirst(counted)]))
        if stride == 1 && row !== nothing
            finite = !isnan(row[1])
            ess_bulk, ess_tail, rhat = row[4], row[5], row[6]
        else
            bulk, tail, rh, finite = worst_ess_rhat(KeptPrefixes(X, d, cut), counted, cut)
            if finite
                ess_bulk, ess_tail, rhat = bulk, tail, rh
            end
        end
        if finite
            bulk_met, tail_met, rhat_met = ext.online_ess_tests(ess_bulk, ess_tail, rhat, settings.ess, settings.rhat)
            if bulk_met && tail_met && rhat_met
                if counted == eligible
                    rhat_all, finite_all = rhat, true
                elseif stride == 1 && row !== nothing && !isnan(row[7])
                    rhat_all, finite_all = row[7], true
                else
                    _, _, rh, finite_all = worst_ess_rhat(KeptPrefixes(X, d, cut_all), eligible, cut_all)
                    finite_all && (rhat_all = rh)
                end
                all_met = ext.online_all_agree(rhat_all, finite_all, settings.rhat)
            end
        end
    end
    criteria = (; finite, ess_bulk = bulk_met, ess_tail = tail_met, rhat = rhat_met, finite_all, rhat_all = all_met)
    (; sample..., ess_bulk, ess_tail, rhat, rhat_all, criteria, evidence_met = all_met === true)
end

# After a rejection, wait for at least one eighth more draws before scanning the growing history again.
# Keep only the most recent rejection and the next threshold, including across stops and resumes.
const NO_VALIDATION = (; next_at = 0, rejected = 0, last_failure = nothing)

# The leapfrog steps (one target gradient each) behind each chain's kept draws: `all` over every kept draw of the
# chain, counted or not, and `retained` over the first `cut` of a counted chain, those its result returns (0 for a
# chain that does not count). `steps[i]` holds chain i's kept draws' steps in order, `counted[i]` whether it counts.
function slot_costs(steps, counted, cut)
    all = [sum(steps[i]; init = 0) for i in eachindex(steps)]
    retained = [counted[i] ? sum(steps[i][1:cut]; init = 0) : 0 for i in eachindex(steps)]
    (; all, retained)
end

# Checkpoints, as WarmupHMC's samplers keep them: `checkpoint_dir/cp_latest.jls`, replaced whole at each save. It holds
# the run (the target's coordinates and cells, `settings`, `family`, the seeds, the first stage's numbers or the fit
# from `draws`, and a probe of the target's log density) and where it stands: the entries' state, every chain's kept
# draws, divergences and steps, the checks so far, whether the run has finished and the seconds it took up to the save.
# The variates are counter-based, so a run resumed from a save draws what one unstopped run draws.
const CHECKPOINT = "cp_latest.jls"
# 2 from 0.1.50: 0.1.48's chart rule added keys to the entries' state (`in_chart`, `uncharted_var`, …), which a
# schema-1 save (0.1.47) lacks.
# Schema 3 also binds every saved coefficient to its specific centre source.
# Schema 4 (0.1.84) adds the log densities of the stored draws and the last look's masses to the state. A schema-3 save
# is still read: `with_masses` adds what it lacks.
const CHECKPOINT_SCHEMA = 4
const READABLE_SCHEMAS = (3, 4)

checkpoint_files(dir) =
    isdir(dir) ? sort!(filter(f -> startswith(f, "cp_") && endswith(f, ".jls"), readdir(dir))) : String[]

# A file published by one rename in its directory, so that a reader or a crash never sees part of it, and a failed
# rename leaves the previous file in place. Base's `mv(...; force = true)` removes the destination first on Julia
# 1.10 and 1.11; this is libuv's rename, as WarmupHMC's `_atomic_write` (src/run_files.jl) uses.
function atomic_serialize(path, payload)
    tmp, io = mktemp(dirname(path); cleanup = false)
    try
        serialize(io, payload)
        close(io)
        err = ccall(:jl_fs_rename, Int32, (Cstring, Cstring), tmp, path)
        Base.uv_error("rename($(repr(tmp)), $(repr(path)))", err)
    finally
        close(io)
        ispath(tmp) && rm(tmp; force = true)
    end
    nothing
end

# What `checkpoint_dir`, `resume`, `overwrite` and `checkpoint_interval` ask, checked before any RNG is read, with
# WarmupHMC's rules: a directory that holds checkpoints needs `resume = true` (continue that run) or `overwrite = true`
# (delete them and start afresh), and `resume = true` needs one. `nothing` without a directory; otherwise the
# directory, the saved run to resume (`nothing` for a fresh one), the seconds between periodic saves and the files
# `overwrite` discards: deleted only once the fresh run has started and saves its own, so that a call refused while it
# starts keeps them.
function checkpoint_plan(dir, resume::Bool, overwrite::Bool, interval)
    if dir === nothing
        (resume || overwrite) && throw(ArgumentError("`resume` and `overwrite` need `checkpoint_dir`"))
        interval === nothing || throw(ArgumentError("`checkpoint_interval` needs `checkpoint_dir`"))
        return nothing
    end
    dir isa AbstractString || throw(ArgumentError("`checkpoint_dir` must be a directory's path"))
    resume && overwrite && throw(ArgumentError("`resume = true` and `overwrite = true` exclude each other"))
    interval === nothing || interval isa Real && isfinite(interval) && interval > 0 || throw(ArgumentError(
        "`checkpoint_interval` must be a positive finite number of seconds"))
    existing, saved, discard = checkpoint_files(dir), nothing, String[]
    if isempty(existing)
        resume && throw(ArgumentError("`resume = true`, but $(repr(dir)) holds no checkpoint"))
    elseif overwrite
        discard = existing
    elseif resume
        latest = joinpath(dir, CHECKPOINT)
        isfile(latest) || throw(ArgumentError(
            "`resume = true`, but $(repr(latest)) is missing (found $(join(existing, ", ")))"))
        saved = deserialize(latest)
        saved isa NamedTuple && get(saved, :sampler, nothing) === :chart_route || throw(ArgumentError(
            "$(repr(latest)) was not written by the chart route; resume it with the sampler that wrote it"))
        saved.schema in READABLE_SCHEMAS || throw(ArgumentError(
            "$(repr(latest)) has checkpoint schema $(saved.schema); this PreWarmupHMC reads " *
            join(READABLE_SCHEMAS, " and ")))
    else
        throw(ArgumentError("$(repr(dir)) already holds checkpoints ($(join(existing, ", "))). Pass `resume = true` " *
                            "to continue that run, or `overwrite = true` to delete them and start afresh"))
    end
    mkpath(dir)
    (; dir = String(dir), saved, interval = interval === nothing ? nothing : Float64(interval), discard)
end

# A point and the target's log density there, kept with the run so that a resume with another model or other data is
# refused: the first of `points`' columns with a finite log density (or the first column when none has one).
function density_probe(t::Target, points::AbstractMatrix)
    g = zeros(size(points, 1))
    for j in axes(points, 2)
        lp = Float64(t.density(g, points[:, j]))
        isfinite(lp) && return (; x = points[:, j], lp)
    end
    (; x = points[:, 1], lp = Float64(t.density(g, points[:, 1])))
end

# The saved run against the resuming call: the same number of chains, the same target and, where the call names them,
# the same `settings` and `family` (left out, the run's own are used).
function resume_checked(saved, t::Target, n, settings, family)
    m = length(saved.seeds.warmup)
    m == n || throw(ArgumentError("the checkpointed run has $m chains; there are $n RNGs"))
    saved.names == t.names && saved.effects == t.effects && saved.form == t.form && saved.coupled == t.coupled ||
        throw(ArgumentError("the checkpointed run's target has other coordinates or cells than this one"))
    settings === nothing || settings == saved.settings || throw(ArgumentError(
        "`settings` differ from the checkpointed run's; leave them out to resume with the run's own"))
    family === nothing || family == saved.family || throw(ArgumentError(
        "`family` differs from the checkpointed run's; leave it out to resume with the run's own"))
    saved.centres == PreWarmupHMC.centre_identity(t) || throw(ArgumentError(
        "the checkpointed run has different centre terms, assignments or levels"))
    nothing
end

function resume_probe(saved, t)
    lp = Float64(t.density(zeros(length(saved.probe.x)), saved.probe.x))
    isequal(lp, saved.probe.lp) || isapprox(lp, saved.probe.lp; rtol = 1e-8) || throw(ArgumentError(
        "the target's log density at the checkpoint's probe point is $lp, the checkpointed run's " *
        "$(saved.probe.lp): this is another model or other data"))
    nothing
end

# The state of a schema-3 save with what schema 4 adds. An unfinished run still judges its chains, so the target's log
# density is evaluated once at every stored draw. A finished run left no chain out for its mass.
function with_masses(saved, targets)
    saved.schema == CHECKPOINT_SCHEMA && return saved.state
    s = saved.state
    C, KF = length(s.kstored), zeros(size(s.KS, 2))
    capacity = size(s.KS, 2) ÷ C
    if !saved.finished
        threaded_map(targets, [(c - 1) * capacity + j for c in 1:C for j in 1:s.kstored[c]]) do t, q
            KF[q] = Float64(t.density(zeros(size(s.KS, 1)), s.KS[:, q]))
            nothing
        end
    end
    merge(s, (; KF, low_mass = fill(false, C), log_mass = fill(NaN, C), log_mass_se = fill(NaN, C),
                log_mass_ceiling = fill(NaN, C)))
end

# The saves of one call: where they go, how many there were and when the last one was, and the seconds the run took
# in earlier calls (up to the save this call resumed from).
mutable struct Saves
    const plan::NamedTuple
    const before::Float64
    count::Int
    last::UInt64
end

function save!(v::Saves, run, began, s, X, div, steps, checks, validation, warmup_members, refused, clock;
               evidence = nothing)
    started = time_ns()
    elapsed = v.before + (started - began) / 1e9
    atomic_serialize(joinpath(v.plan.dir, CHECKPOINT),
                     merge(run, (; state = s, window = size(s.WX, 1), X, div, steps, checks, validation, warmup_members,
                                   refused, evidence, finished = evidence !== nothing, elapsed,
                                   time = time_report(clock))))
    v.count += 1
    v.last = time_ns()
    timed!(clock, :saves, started)
    nothing
end

# Where a run's wall-clock time went, by kind, summed over its calls and kept in its checkpoint so that a resumed run's
# account goes on (a save from before 0.1.61 has none: the account then starts at the resume, after
# `checkpoint.elapsed_before`). `target`: preparing the target's derivatives, compiled at their first use in a process
# (`prepare_target!`); `first_stage`: finding starting points, or the gradients at saved draws; `entries`:
# building the entries; `start`: starting the chains; `first_step`: a process's first call of the step entry, which
# compiles it; `rounds`: learning calls that ran a batch of rounds and ended no segment; `segment_ends`: learning
# calls that also ended a segment, so ran the window, a refit when one was due, the metric, the step sizes and the
# evidence; `stream`: the calls after learning; `saves`: writing checkpoints. A segment end's own work is about the
# mean of its calls less that of a `rounds` call. The kinds exclude the results' evaluation at the end.
const TIME_KINDS = (:target, :first_stage, :entries, :start, :first_step, :rounds, :segment_ends, :stream, :saves)

struct ChartTime
    calls::Vector{Int}
    seconds::Vector{Float64}
end
ChartTime() = ChartTime(zeros(Int, length(TIME_KINDS)), zeros(length(TIME_KINDS)))
ChartTime(::Nothing) = ChartTime()
function ChartTime(saved::NamedTuple)
    none = (; calls = 0, seconds = 0.0)    # a kind a save does not have yet
    ChartTime([Int(get(saved, k, none).calls) for k in TIME_KINDS], [Float64(get(saved, k, none).seconds) for k in TIME_KINDS])
end

function timed!(clock::ChartTime, kind::Symbol, started::UInt64)
    i = something(findfirst(==(kind), TIME_KINDS))
    clock.calls[i] += 1
    clock.seconds[i] += (time_ns() - started) / 1e9
    nothing
end

time_report(clock::ChartTime) =
    NamedTuple{TIME_KINDS}(ntuple(i -> (; calls = clock.calls[i], seconds = clock.seconds[i]), length(TIME_KINDS)))

const TIME_LABELS = (target = "target preparation", first_stage = "first stage", entries = "entries", start = "start",
                     first_step = "first step call (compiles)", rounds = "batches of rounds",
                     segment_ends = "segment ends", stream = "stream calls", saves = "saves")

function time_text(clock::ChartTime)
    secs(x) = x >= 10 ? "$(round(Int, x)) s" : "$(round(x; sigdigits = 2)) s"
    parts = String[]
    for (i, k) in enumerate(TIME_KINDS)
        n, x = clock.calls[i], clock.seconds[i]
        n == 0 && continue
        push!(parts, n == 1 ? "$(TIME_LABELS[k]) $(secs(x))" : "$(TIME_LABELS[k]) $n × $(secs(x / n))")
    end
    isempty(parts) ? "nothing timed yet" : join(parts, " · ")
end

show_time!(node, clock) = node === nothing || update_progress!(node, nothing; time = time_text(clock))

interval_due(v::Saves) = v.plan.interval !== nothing && (time_ns() - v.last) / 1e9 >= v.plan.interval

# One node per run. Keep the observer out of the specialization of the sampling loop. Only the immutable
# snapshots cross this boundary, and the observer's return value has no bearing on the stopping rule.
struct ChartProgress{N}
    node::N
    observer::Any
end

function phase!(p, phase, message)
    update_progress!(p.node, message)
    p.observer === nothing || p.observer((; phase, look = nothing))
    nothing
end

function first_stage_updates(node)
    node === nothing && return nothing
    calls = 0
    function each(s)
        calls += 1
        update_progress!(node, nothing; first_stage = "call $calls, $(Int(sum(s.computed))) gradients")
    end
end

# A batch checks the pool and ends warm-ups *before* admitting new chart members. Keep that mask
# across batches without reports, a forced last look and a resume. A join can replace F and own_step
# only for a nonmember, excluded from both the median and the bulk. Older saves lack this mask.
function warmup_members_after(members, before, s)
    if before !== nothing && (s.pool_settled || sum(s.completed) > before.reports)
        return before.members
    end
    members
end

# Read the same tests as online_pooled_point. Positive weight can outlast participation in a round.
# A step movement changes the doubling reference. Only a pool restart resets the step report count.
function pool_status(ext, s, limit)
    contributors = count(>(0), s.own_reports)
    metric, step, steady, enough, precise = ext.online_pool_checks(
        s.pool_count, s.metric_since, s.step_count, s.step_since, s.pool_change, contributors, s.pool_error, limit)
    clock(n, since, met) = (; reports = Int(n), required = since > 0 ? Int(2 * since) : nothing, met)
    (; metric = clock(s.pool_count, s.metric_since, metric), step = clock(s.step_count, s.step_since, step),
       change = s.pool_change, steady, contributors, enough, limit,
       twice_error = enough ? 2 * s.pool_error : nothing, precise = enough ? precise : nothing)
end

function warmup_reason(s, c, stage, members, metric_lag, step_lag, in_bulk, step_ok)
    s.warming[c] > 0.5 || return :ready
    stage === :learning && return :learning
    s.in_chart[c] || return :outside_chart
    stage === :waiting_for_reports && return :waiting_for_reports
    members === nothing && return :unknown
    members[c] || return :joined
    if stage === :pooling
        return metric_lag === true || step_lag === true ? :lagging : :pooling
    end
    in_bulk || return :outside_bulk
    step_ok ? :eligible : :step_too_small
end

# The last chart learning fitted and did not take, while the run has none, from the report `trace` of the call that
# fitted it; `nothing` once there is a chart. `reason`: `:chains_outside`, not every chain in the bulk sits in it;
# `:loss_not_finite` or `:worse_loss`, its worst loss on the new draws against that of the plain diagonal
# (`online_select_chart`); `:no_draws`, no chain in the bulk had new draws to compare them on. A loss not computed is
# `nothing`, as is its parameter.
function refused_after(refused, ext, names, s, trace)
    iszero(s.control[1]) || return nothing
    field(name) = trace[something(findfirst(==(name), ext.ONLINE_TRACE_FIELDS))]
    isnan(field("candidate_outside")) && return refused    # the call fitted no chart
    worst(name) = isnan(field(name * "_at")) ? (nothing, nothing) : (field(name), names[Int(field(name * "_at"))])
    loss, parameter = worst("candidate_loss")
    diagonal_loss, diagonal_parameter = worst("incumbent_loss")
    outside = Int(field("candidate_outside"))
    reason = outside > 0 ? :chains_outside : loss === nothing ? :no_draws :
             isfinite(loss) ? :worse_loss : :loss_not_finite
    (; transitions = Int(field("transition")), reason, chains_outside = outside,
       chains_in_bulk = Int(field("chains_in_bulk")), loss, parameter, diagonal_loss, diagonal_parameter)
end

# Why the run has no chart, in words. A checkpoint from before 0.1.81 does not hold the refusal of a chart it fitted.
function refused_text(refused, refit_at)
    refused === nothing && return refit_at > 0 ?
        "the last chart fitted, at $(Int(refit_at)) transitions, was refused (this checkpoint does not say why)" :
        "too few draws to fit one"
    (; reason, loss, parameter, diagonal_loss, diagonal_parameter) = refused
    short(x) = round(x; sigdigits = 4)
    chart = "the last chart fitted, at $(refused.transitions) transitions,"
    reason === :chains_outside &&
        return "$chart does not hold $(refused.chains_outside) of the $(refused.chains_in_bulk) chains in the bulk"
    reason === :no_draws && return "$chart had no new draws of a chain in the bulk to be compared on"
    diagonal = "the plain diagonal's is $(short(diagonal_loss)) ($diagonal_parameter)"
    reason === :loss_not_finite && return "$chart has no finite worst loss ($parameter); $diagonal"
    "$chart has a worst loss of $(short(loss)) ($parameter); $diagonal"
end

# Once learning has ended without a chart. A run with `cap = 0` asked for no learning.
function warn_without_chart(run, s, refused)
    iszero(s.control[1]) && s.learned_at > 0 && run.settings.cap > 0 || return nothing
    numbers = refused === nothing ? "" : "; completion.warmup.learning.refused has the numbers"
    @warn "completion_warmup_mcmc(...; adaptation = :chart): learning ended after $(Int(s.transitions)) transitions " *
        "without a chart: $(refused_text(refused, s.refit_at)). The chains sample in the model's own coordinates " *
        "(completion.chart.source = :none$numbers)"
    nothing
end

# Where the end of learning stands, from the state the step's own rule (`online_end_point`) left: the segments run, the
# chains in the bulk after the last one, the transition from which the evidence is watched (`nothing` while it is not)
# and the last at which the chains moved, the clean losses since then and the `2 flat_segments` the rule needs, the
# loss mark and its transition, the last `flat_segments` losses watched (oldest first, zeros before any), the last
# refit, whether there is a chart and without one the last refused (`refused_after`), and the step's own `learning`
# fraction (`online_learning`, 1 once learning has ended).
function learning_status(ext, run, s, status, refused)
    settings = run.settings
    F = settings.flat_segments
    seen(x) = x >= 0 ? Int(x) : nothing
    progress = ext.online_learning(Float64(s.transitions), Float64(s.in_since), Float64(s.last_move),
                                   Float64(s.losses), Float64(s.since), Float64(F), s.held / length(s.warming),
                                   status !== :learning)
    (; status, transitions = Int(s.transitions), cap = settings.cap, segments = Int(s.segments),
       chains_in_bulk = Int(s.held), watched_from = seen(s.in_since), moved_at = seen(s.last_move),
       clean_losses = Int(s.losses), losses_needed = 2 * F, mark = s.since >= 0 ? Float64(s.mark) : nothing,
       mark_at = seen(s.since), recent_losses = collect(Float64, s.ring), refit_at = Int(s.refit_at),
       charted = !iszero(s.control[1]), refused, progress = Float64(progress))
end

function warmup_status(ext, run, s, members, refused)
    settings = run.settings
    status = run.source === :draws ? :draws : s.learned_at == 0 ? :learning : s.learned ? :evidence : :cap
    learning = learning_status(ext, run, s, status, refused)
    stage = status === :learning ? :learning : !any(>(0.5), s.warming) ? :complete :
            s.pool_settled ? :settled : any(>(0), s.completed) ? :pooling : :waiting_for_reports
    pool = stage === :pooling ? pool_status(ext, s, log(settings.tolerance)) : nothing
    reach = 2 * log(PreWarmupHMC.POOLED_STEP_GROWTH)
    participants = if stage === :pooling && members !== nothing
        log_own = log.(s.own_step)
        mask = Float64.(members)
        ext.online_participants(log_own, mask, ext.online_lane_median(log_own, mask), reach)
    end
    bulk = if stage === :settled && members !== nothing
        band = ext.online_sized(size(s.R, 1), settings.bulk)[2]
        ext.online_barrier_bulk(s.F, s.PF, members, band)
    end
    chains = ntuple(length(s.warming)) do c
        warming = s.warming[c] > 0.5
        participating = participants === nothing ? nothing : participants[c] > 0.5
        metric_lag, step_lag = participating === true ?
            ext.online_chain_lag(s.completed[c], s.own_metric_since[c], s.own_step_since[c], s.own_start[c]) :
            (nothing, nothing)
        tested = bulk !== nothing && members[c] && (warming || s.ended_round[c] == s.rounds)
        in_bulk = tested ? bulk[c] > 0.5 : nothing
        step_ok = tested ? ext.online_barrier_step(s.settled_pooled[c], s.own_step[c],
                                                  2 * log(exp(s.pool_log_step)), reach) : nothing
        reason = warmup_reason(s, c, stage, members, metric_lag, step_lag, in_bulk, step_ok)
        (; reason, completed = Int(s.completed[c]), participating, metric_lag, step_lag, in_bulk, step_ok)
    end
    (; learning, stage, pool, chains)
end

function learning_text(l)
    l.status === :draws && return "chart from saved draws"
    label = l.status === :learning ? "learning" : l.status === :cap ? "cap reached" :
            l.charted ? "learned on evidence" : "learning ended on evidence"
    head = "$label at $(l.transitions) of $(l.cap) transitions, $(l.segments) segments"
    why = l.charted ? "" : refused_text(l.refused, l.refit_at)
    l.status === :learning || return l.charted ? head : "$head · no chart, sampling in the model's coordinates: $why"
    short(x) = round(x; sigdigits = 4)
    parts = [head, "$(l.chains_in_bulk) chains in bulk" *
                   (l.watched_from === nothing ? ", evidence not watched yet" : ", watched from $(l.watched_from)")]
    l.moved_at === nothing || push!(parts, "chains moved at $(l.moved_at)")
    push!(parts, "clean losses $(l.clean_losses) of $(l.losses_needed)")
    l.mark === nothing || push!(parts, "loss mark $(short(l.mark)) at $(l.mark_at)")
    watched = [short(x) for x in l.recent_losses if x != 0]
    isempty(watched) || push!(parts, "recent losses $(join(watched, ", "))")
    l.charted || push!(parts, "no chart yet: $why")
    push!(parts, "last refit at $(l.refit_at)", "evidence $(round(Int, 100 * l.progress))%")
    join(parts, " · ")
end

function warming_text(w)
    n = count(c -> c.reason !== :ready, w.chains)
    parts = ["$n of $(length(w.chains)) chains"]
    w.stage === :complete && return only(parts)
    w.stage === :waiting_for_reports && push!(parts, "waiting for first report")
    w.stage === :settled && push!(parts, "shared step settled")
    if w.pool !== nothing
        p = w.pool
        for (name, clock) in (("step", p.step), ("metric", p.metric))
            goal = something(clock.required, "pending")
            push!(parts, "$name $(clock.reports)/$goal reports" * (clock.met ? " met" : " needed"))
        end
        short(x) = round(x; sigdigits = 4)
        check(name, value, met) = "$name $(short(value)) " * (met ? "passes" : "fails")
        push!(parts, "$(p.contributors) contributing chains", "limit $(short(p.limit))",
              check("step change", p.change, p.steady),
              p.enough ? check("twice standard error", p.twice_error, p.precise) : "need two contributors")
    end
    for (reason, label) in ((:lagging, "need transitions"), (:outside_chart, "outside chart"),
                            (:joined, "new to chart"), (:outside_bulk, "outside bulk"),
                            (:step_too_small, "step too small"), (:eligible, "eligible"),
                            (:unknown, "membership unavailable"))
        indices = findall(c -> c.reason === reason, w.chains)
        isempty(indices) || push!(parts, "$label $(join(indices, ", "))")
    end
    join(parts, " · ")
end

function show_warmup!(node, w)
    update_progress!(node, nothing; learning = learning_text(w.learning), warming = warming_text(w))
end

# A chain can leave or join the counted set, moving the cut in either direction. Keep the cumulative
# count at each block boundary, starting at draw zero. Only observed runs build this index. The flags
# alone suffice to rebuild it on resume, and each complete block is indexed just once.
const DIVERGENCE_BLOCK = 256

function index_divergences!(blocks, div)
    for c in eachindex(div)
        prefix, flags = blocks[c], div[c]
        for b in length(prefix):length(flags) ÷ DIVERGENCE_BLOCK
            stop = b * DIVERGENCE_BLOCK
            push!(prefix, last(prefix) + count(view(flags, stop - DIVERGENCE_BLOCK + 1:stop)))
        end
    end
    blocks
end

divergence_index(div) = index_divergences!([[0] for _ in div], div)

function divergences_through(s, div, blocks, c, cut)
    cut == s.kept[c] && return s.kept_divergent[c]
    # Without live reports only the result needs this prefix, once.
    blocks === nothing && return count(view(div[c], 1:cut))
    b = cut ÷ DIVERGENCE_BLOCK
    blocks[c][b + 1] + count(view(div[c], b * DIVERGENCE_BLOCK + 1:cut))
end

# The kept draws that diverged so far, over two sets. `common` holds the first `cut` kept draws of each chain that
# counts now: what the results would hold if the run ended here, with the same denominator for every chain. `all`
# holds every kept draw of every chain, so a chain that is ahead of the others weighs more in it. `div[c]` are chain
# c's flags in order, `chains` the counted chains, `divergent` and `kept` one number a chain.
function divergence_status(ext, s, div, blocks)
    (; kept, kept_divergent, n_kept_divergent, low_mass) = s
    counted, cut = ext.online_admitted(kept, ext.online_counted(kept)[1], low_mass)
    chains = findall(counted)
    common = [divergences_through(s, div, blocks, c, cut) for c in chains]
    (; common = (; cut = Int(cut), chains = Tuple(chains), divergent = Tuple(common), n_divergent = sum(common; init = 0),
                   n_draws = Int(cut) * length(chains)),
       all = (; kept = Tuple(kept), divergent = Tuple(kept_divergent), n_divergent = n_kept_divergent,
                n_draws = sum(kept; init = 0)))
end

# Both sets on one line. The chains' range and median tell one bad chain from a problem all of them share: as counts in
# the common cut, whose chains hold equally many draws, and as shares of each chain's own draws in all kept draws.
function divergence_text(d)
    (; common, all) = d
    all.n_draws == 0 && return "no kept draws yet"
    percent(x) = "$(round(100 * x; sigdigits = 3))%"
    share(n, total) = "$n of $total ($(percent(n / total)))"
    spread(xs, show) = "$(show(minimum(xs))) to $(show(maximum(xs))) a chain, median $(show(median(xs)))"
    whole(x) = isinteger(x) ? string(Int(x)) : string(x)
    first_part = common.n_draws == 0 ? "no common cut yet" :
        "common cut $(share(common.n_divergent, common.n_draws)): first $(common.cut) draws of " *
        "$(length(common.chains)) counted chains, $(spread(common.divergent, whole))"
    shares = [n / k for (n, k) in zip(all.divergent, all.kept) if k > 0]
    "$first_part · all kept $(share(all.n_divergent, all.n_draws)): $(spread(shares, percent))"
end

function show_stream!(node, s, divergences)
    update_progress!(node, nothing; stream = "round $(Int(s.rounds)), $(Int(sum(s.kept))) draws kept",
                     divergences = divergence_text(divergences))
end

# online_look_row is new only on a check. Read the cut (always present then), not a diagnostic that may be NaN.
# The final step can carry a check too. Its counted set is the look's, even before the run has finished.
# `div` already holds this step's kept draws, so the divergences and the check read the same draws.
function report_step!(p, ext, learning, s, r, div, blocks)
    row = r.look_row
    if learning
        s.phase == 3 && phase!(p, :stream, "Sampling")
        return
    end
    p.node === nothing && isnan(row[1]) && return
    warming = count(>(0.5), s.warming)
    divergences = divergence_status(ext, s, div, blocks)
    p.node === nothing || show_stream!(p.node, s, divergences)
    isnan(row[1]) && return
    look = (; cut = Int(row[1]), n_counted = Int(row[2]), n_warming = warming,
            online_lockstep_gradient_calls = Int(row[3]), ess_bulk = row[4], ess_tail = row[5],
            rhat = row[6], rhat_all = row[7], z_agree = row[8], low_mass = Tuple(findall(s.low_mass)), divergences)
    if p.node !== nothing
        left = isempty(look.low_mass) ? "" :
               ", left out for low mass: " * low_mass_text(mass_scores(ext, s), look.low_mass)
        all_chains = isnan(look.rhat_all) ? "" : ", all $(round(look.rhat_all; sigdigits = 5))"
        update_progress!(p.node, nothing;
            last_check = "$(look.cut) draws per chain, $(look.n_counted) chains counted$left",
            online_lockstep_gradients = look.online_lockstep_gradient_calls,
            ESS = "bulk $(round(look.ess_bulk; sigdigits = 4)), tail $(round(look.ess_tail; sigdigits = 4))",
            R_hat = "counted $(round(look.rhat; sigdigits = 5))$all_chains")
    end
    p.observer === nothing || p.observer((; phase = :stream, look))
    nothing
end

function chart_completion(rngs, t; progress = nothing, description = "MCMC", on_progress = nothing, kwargs...)
    progress === nothing || progress isa ProgressNode || throw(ArgumentError("progress must be a Treebars node or nothing"))
    description isa AbstractString || throw(ArgumentError("description must be a string"))
    on_progress === nothing || applicable(on_progress, (; phase = :first_stage, look = nothing)) ||
        throw(ArgumentError("on_progress must accept one event with fields phase and look"))
    with_progress(progress; description) do node
        run_chart(ChartProgress(node, on_progress), rngs, t, Threads.nthreads(); kwargs...)
    end
end

# `threads`: how many of Julia's threads the chains are spread over (`chain_groups`); the first stage's lanes take
# `lanes`' own default.
function run_chart(p, rngs::AbstractVector, t::Target, threads::Integer = Threads.nthreads(); init = missing,
                   draws = nothing, min_completed = nothing, max_admitted_log_mass_gap = PreWarmupHMC.LOG_MASS_GAP,
                   settings = nothing, family = nothing,
                   first_stage::NamedTuple = (;), memory_limit_bytes = nothing,
                   stop_requested = nothing, warn_divergent_fraction::Real = 0.01, checkpoint_dir = nothing,
                   resume::Bool = false, overwrite::Bool = false, checkpoint_interval = nothing, kwargs...)
    refuse(kwargs)
    n, d = length(rngs), length(t.names)
    Base.require_one_based_indexing(rngs)
    n > 0 || throw(ArgumentError("At least one RNG is required."))
    min_completed === nothing || min_completed isa Integer && !(min_completed isa Bool) && 1 <= min_completed <= n ||
        throw(ArgumentError("`min_completed` must be an integer in 1:$n."))
    # A look never leaves fewer chains than the quorum, or than half of them without one: the run then goes on.
    masses = (; max_admitted_log_mass_gap = PreWarmupHMC.checked_log_mass_gap(max_admitted_log_mass_gap),
                min_counted = min_completed === nothing ? cld(n, 2) : Int(min_completed))
    (isfinite(warn_divergent_fraction) && 0 <= warn_divergent_fraction <= 1) ||
        throw(ArgumentError("`warn_divergent_fraction` must be finite and in [0, 1]; pass 1.0 to suppress the warning"))
    stop_requested === nothing || applicable(stop_requested) ||
        throw(ArgumentError("stop_requested must be a callable with no arguments"))
    for k in keys(first_stage)
        k in FIRST_STAGE_KEYS || throw(ArgumentError("`first_stage` takes $(join(FIRST_STAGE_KEYS, ", ")); not `$k`"))
    end
    plan = checkpoint_plan(checkpoint_dir, resume, overwrite, checkpoint_interval)
    saved = plan === nothing ? nothing : plan.saved
    saved === nothing || resume_checked(saved, t, n, settings, family)
    began = time_ns()
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    # The chains run in groups at once on Julia's threads, as many as the first stage's lanes use (`lanes`' `tasks`),
    # each group with a target of its own: the functions of a ReactiveKernelsPPL model keep work space. The grouping
    # changes no draw, so a resume may take other threads than the run it resumes.
    threads >= 1 || throw(ArgumentError("threads must be at least 1, got $threads"))
    groups = chain_groups(n, threads)
    grouped = length(groups) > 1
    # Size once before replicating the target, drawing seeds or running the
    # first stage. A checkpoint's state owns its axes even if the host changed.
    settings = saved === nothing ? something(settings, default_settings(t; chains = n)) : saved.settings
    family = saved === nothing ? something(family, default_family(t)) : saved.family
    settings.chains == n || throw(ArgumentError("`settings.chains` is $(settings.chains); there are $n RNGs"))
    # While the groups are joined, the compact chart can use their task
    # budget for the independent cells and regressions of a refit.
    refit_tasks = family isa PreWarmupHMC.FewChartFamily && PreWarmupHMC.compact_centres(t) ? length(groups) : 1
    rows = saved === nothing ? nothing : size(saved.state.WX, 1)
    saved_rows = saved === nothing && draws isa NamedTuple && get(draws, :D, nothing) isa AbstractMatrix ?
        size(draws.D, 2) : 0
    saved_rows <= window_size(settings) || throw(ArgumentError(
        "$saved_rows draws exceed the learning window's $(window_size(settings)) rows. Set settings.window to at least $saved_rows."))
    memory = if saved !== nothing && saved.finished
        nothing  # returning finished results builds no entries
    elseif saved !== nothing
        ext.resumed_chart_memory(t; chains = n, settings, family, rows, groups = grouped, refit_tasks, memory_limit_bytes)
    else
        ext.checked_chart_memory(t; chains = n, settings, family, groups = grouped, refit_tasks, saved_rows, memory_limit_bytes)
    end
    if memory !== nothing
        saved === nothing || length(saved.state.control) == memory.control_length || throw(ArgumentError(
            "The saved chart uses a different control layout. Resume with the version that wrote the checkpoint."))
        saved === nothing ||
            ext.tree_layout_matches(saved.state.Ttree, get(saved, :tree_slots, nothing), length(t.names), settings.max_depth) ||
            throw(ArgumentError(
                "The checkpoint's running trajectories were saved with another version of ReactiveKernelMethods, whose " *
                "tree has a different layout ($(pkgversion(ext.ReactiveKernelMethods)) is loaded; 0.1.91 and 0.1.99 " *
                "changed it). Resume with the versions of PreWarmupHMC and ReactiveKernelMethods that wrote the " *
                "checkpoint, both of them, or start afresh with `overwrite = true` in place of `resume = true`."))
        if p.node !== nothing
            need = Base.format_bytes(Int(memory.estimated_bytes))
            limit = Base.format_bytes(memory.memory_limit_bytes)
            update_progress!(p.node, nothing; window = "$(memory.rows) rows, $need estimated, $limit budget")
        end
        if memory.rows < memory.requested
            @info "Shortening the default chart learning window to fit memory" memory
        end
    end
    clock = ChartTime(saved === nothing ? nothing : get(saved, :time, nothing))
    started = time_ns()
    PreWarmupHMC.prepare_target!(t, p.node)
    timed!(clock, :target, started)
    saved === nothing || resume_probe(saved, t)
    targets = PreWarmupHMC.replicates(t, min(n, threads))
    if saved === nothing
        run, E, s = chart_start(p, ext, rngs, t, n, d; init, draws, settings, family, first_stage,
                                probe = plan !== nothing, targets, grouped, refit_tasks, memory, clock)
        checks, finished = NO_CHECKS, false
        X = [Vector{Float64}[] for _ in 1:n]
        div = [Bool[] for _ in 1:n]
        steps = [Int[] for _ in 1:n]
    else
        # A resume reads no RNG: the seeds, the first stage and the start are the saved run's.
        run = merge(NamedTuple{RUN_KEYS}(map(k -> saved[k], RUN_KEYS)),
                    (; schema = CHECKPOINT_SCHEMA, tree_slots = ext.TREE_SLOTS))
        (; checks, X, div, steps, finished) = saved
        s, E = with_masses(saved, targets), nothing
        if !finished
            phase!(p, :building_entries, "Building sampling entries")
            started = time_ns()
            E = PreWarmupHMC.online_entries(t; chains = n, run.settings, run.family, groups = grouped, refit_tasks,
                                               memory.rows, memory.memory_limit_bytes)
            timed!(clock, :entries, started)
        end
        phase!(p, :starting, finished ? "Reopening the finished run from its checkpoint" :
                             "Resuming the chains from their checkpoint")
    end
    saves = plan === nothing ? nothing : Saves(plan, saved === nothing ? 0.0 : saved.elapsed, 0, time_ns())
    validation = saved === nothing ? NO_VALIDATION : get(saved, :validation, NO_VALIDATION)
    evidence = saved === nothing ? nothing : get(saved, :evidence, nothing)
    warmup_members = saved === nothing ? nothing : get(saved, :warmup_members, nothing)
    refused = saved === nothing ? nothing : get(saved, :refused, nothing)
    saved === nothing || warn_without_chart(run, s, refused)
    if saves !== nothing && saved === nothing
        foreach(f -> f == CHECKPOINT || rm(joinpath(plan.dir, f)), plan.discard)
        save!(saves, run, began, s, X, div, steps, checks, validation, warmup_members, refused, clock)
    end
    observed = p.node !== nothing || (!finished && p.observer !== nothing)
    blocks = observed ? divergence_index(div) : nothing
    if !finished
        stepping = chain_steps(ext, E, targets, groups, masses)
        p.node === nothing || show_warmup!(p.node, warmup_status(ext, run, s, warmup_members, refused))
        # a resumed stream shows its saved draws before its first call, which can compile for minutes
        p.node === nothing || s.phase < 2 || show_stream!(p.node, s, divergence_status(ext, s, div, blocks))
        s.phase < 2 ? phase!(p, :learning, "Learning the chart") : phase!(p, :stream, "Sampling")
        unsaved, first_call = false, true
        while true
            stop = stop_requested !== nothing && stop_requested() === true
            # The state this call ends is the one a resume continues, so it is saved before the call.
            stop && unsaved &&
                save!(saves, run, began, s, X, div, steps, checks, validation, warmup_members, refused, clock)
            learning = s.phase < 2
            before = !stop && !learning && any(>(0.5), s.warming) ?
                     (; members = copy(s.in_chart), reports = sum(s.completed)) : nothing
            segments, started = s.segments, time_ns()
            s, r = step_chains(stepping, run.seeds.warmup, s; stop)
            timed!(clock, first_call ? :first_step : !learning ? :stream :
                          s.segments != segments ? :segment_ends : :rounds, started)
            first_call = false
            show_time!(p.node, clock)
            warmup_members = warmup_members_after(warmup_members, before, s)
            if learning
                refused = refused_after(refused, ext, run.names, s, r.trace)
                warn_without_chart(run, s, refused)
            end
            if p.node !== nothing && (learning || before !== nothing)
                show_warmup!(p.node, warmup_status(ext, run, s, warmup_members, refused))
            end
            for k in 1:r.kept_count
                c = r.kept_chain[k]
                push!(X[c], r.kept_X[:, k])
                push!(div[c], r.kept_div[k] != 0)
                push!(steps[c], Int(r.kept_steps[k]))
            end
            if blocks !== nothing
                # Advance even between checks when only the callback is watching.
                r.kept_count > 0 && index_divergences!(blocks, div)
                report_step!(p, ext, learning, s, r, div, blocks)
            end
            checks = record_check(checks, s, r, run.settings)
            if r.finished
                # An unthinned success or the caller's last look. A forced thinned look cannot certify success.
                evidence = chart_evidence(ext, X, s.kept, s.kstride, settings; row = r.look_row, s.low_mass)
                stop && !evidence.evidence_met && (s = merge(s, (; stopped = true)))
                break
            elseif s.kstride > 1 && r.look_row[7] < settings.rhat && sum(s.kept) >= validation.next_at
                candidate = chart_evidence(ext, X, s.kept, s.kstride, settings; s.low_mass)
                if candidate.evidence_met
                    # Finish once, without another stretch, progress event or check in the summary.
                    started = time_ns()
                    s, _ = step_chains(stepping, run.seeds.warmup, s; stop = true)
                    timed!(clock, :stream, started)
                    evidence = candidate
                    break
                end
                total = sum(s.kept)
                validation = (; next_at = total + cld(total, 8), rejected = validation.rejected + 1,
                                last_failure = (; cut = Int(r.look_row[1]), candidate...))
            end
            if saves !== nothing
                unsaved = true
                # at the end of learning, and every `checkpoint_interval` seconds
                if learning && s.phase >= 2 || interval_due(saves)
                    save!(saves, run, began, s, X, div, steps, checks, validation, warmup_members, refused, clock)
                    unsaved = false
                end
            end
        end
        # A run that ended on its evidence (or failed) is saved finished, so that a resume returns its outcome; one
        # the host stopped keeps the save before its last call, from which a resume goes on.
        saves === nothing || s.stopped ||
            save!(saves, run, began, s, X, div, steps, checks, validation, warmup_members, refused, clock; evidence)
    elseif evidence === nothing
        evidence = chart_evidence(ext, X, s.kept, s.kstride, settings; s.low_mass)
    end
    warmup = warmup_status(ext, run, s, warmup_members, refused)
    if finished && p.node !== nothing
        show_warmup!(p.node, warmup)
        show_stream!(p.node, s, divergence_status(ext, s, div, blocks))
    end
    show_time!(p.node, clock)
    chart_outcome(p, ext, t, run, s, X, div, blocks, steps, checks, validation, evidence; min_completed,
                  masses.max_admitted_log_mass_gap, warmup,
                  warn_divergent_fraction, began, saves, resumed = saved !== nothing, targets, groups, memory,
                  time = time_report(clock))
end

# What a checkpoint keeps of the run, besides where it stands and `tree_slots`, the layout of its running trajectories
# (from 0.1.74).
const RUN_KEYS = (:sampler, :schema, :names, :effects, :form, :coupled, :centres, :settings, :family, :seeds, :stage, :source,
                  :fitted, :initialization, :probe)

# A fresh run's start, before which its inputs are checked and after which the entries take over: the first stage, or
# the chart fitted from `draws`, then the entries and their first state. Returns the run (`RUN_KEYS`), the entries and
# that state.
function chart_start(p, ext, rngs, t::Target, n, d; init, draws, settings, family, first_stage, probe::Bool, targets,
                     grouped::Bool, refit_tasks, memory, clock::ChartTime)
    pool = draws === nothing ? pool_matrix(init, d, n) : nothing
    carried = draws === nothing ? nothing : draws_checked(draws, init, first_stage, d, n, memory.rows)
    # Two counter-based seeds a chain, drawn from its RNG in this order: the first stage's lane, then the warm-up's
    # chain, so that the two never read the same numbers. A start from draws runs no first stage but draws both, so a
    # chain's warm-up seed is the one a cold call with the same RNGs gives it.
    first_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    warmup_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    started = time_ns()
    if carried === nothing
        phase!(p, :first_stage, "Finding starting points")
        stage = ext.run_prewarmup(first_stage_updates(p.node), t, pool; chains = n, seeds = first_seeds, first_stage...,
                                  metric_rank = settings.metric_rank)
        initialization = Int(stage.gradients)
    else
        phase!(p, :preparing_draws, "Preparing saved draws")
        stage = nothing
        GD, initialization = carried_gradients(targets, carried)
        update_progress!(p.node, nothing; saved_draws = size(carried.D, 2))
    end
    timed!(clock, :first_stage, started)
    phase!(p, :building_entries, "Building sampling entries")
    started = time_ns()
    E = PreWarmupHMC.online_entries(t; chains = n, settings, family, groups = grouped, refit_tasks, memory.rows,
                                    memory.memory_limit_bytes)
    timed!(clock, :entries, started)
    started = time_ns()
    if carried === nothing
        phase!(p, :starting, "Starting chains")
        s = PreWarmupHMC.online_start(E, stage.x; metric = stage.metric)
        timed!(clock, :start, started)
        source, fitted = :learned, nothing
    else
        phase!(p, :starting, "Fitting the chart and starting chains from saved draws")
        # `draws_start`, in its two steps so the fit's numbers are reported: the chart from the draws, then the chains
        # started at the draws in that chart, or cold from them when it does not hold them (`carried_start`).
        fit = PreWarmupHMC.draws_chart(E, carried.D, GD; carried.metric)
        s = PreWarmupHMC.carried_start(E, fit, carried.log_step)
        source = Int(s.phase) == 2 && Bool(s.learned) ? :draws : :cold_fallback
        timed!(clock, :start, started)
        fitted = (; n_draws = size(carried.D, 2), used = Int(fit.used), numbers = copy(fit.numbers),
                  control = copy(fit.control), carried.metric, frame_sd = get(fit, :frame_sd, nothing),
                  metric_valid = get(fit, :metric_valid, nothing), metric_usable = get(fit, :metric_usable, 0),
                  metric_applied = s.metric_applied,
                  # the correction from the draws, in the chart's frame: a cold fallback discards it, and the state
                  # then holds the metric fitted from the starts in the model's coordinates
                  inverse_mass = source === :draws ? copy(s.inverse_mass) : ones(size(carried.D, 1)))
        source === :cold_fallback && @warn "completion_warmup_mcmc(...; adaptation = :chart, draws): " *
            (iszero(fit.control[1]) ?
             "the $(fitted.n_draws) draws gave no chart ($(fitted.used) had a finite position and gradient)" :
             "the chart fitted from the $(fitted.n_draws) draws does not hold the chains' starts") *
            "; the chains start cold from the draws and learn a chart in warm-up (completion.chart.source = " *
            ":cold_fallback, or :none if they learn none)"
    end
    # the first stage's numbers the result reports, and the gradients of each of its lanes
    numbers = stage === nothing ? nothing :
              (; gradients = Int(stage.gradients), gradients_by_lane = collect(Int, stage.gradients_by_lane),
               below = stage.below, level = stage.level, timed = stage.timed, status = stage.status)
    run = (; sampler = :chart_route, schema = CHECKPOINT_SCHEMA, names = copy(t.names), effects = copy(t.effects),
           form = copy(t.form), coupled = copy(t.coupled), centres = PreWarmupHMC.centre_identity(t), settings, family,
           seeds = (; first_stage = first_seeds, warmup = warmup_seeds), stage = numbers, source, fitted,
           initialization, probe = probe ? density_probe(t, carried === nothing ? stage.x : carried.D) : nothing,
           tree_slots = ext.TREE_SLOTS)
    run, E, s
end

# The result of a run that has finished (on its evidence, stopped, or failed): each counted chain's draws, with their
# log densities, gradients and ESS evaluated here, and the completion WarmupHMC's quorum sampler reports. Throws
# `WarmupHMC.CompletionQuorumError` with that outcome when the quorum is not met.
function chart_outcome(p, ext, t::Target, run, s, X, div, blocks, steps, checks, validation, evidence;
                       min_completed, max_admitted_log_mass_gap, warmup, warn_divergent_fraction, began, saves, resumed, targets, groups, memory,
                       time)
    phase!(p, :results, "Preparing results")
    n, d = length(X), length(t.names)
    stage = run.stage
    # The online run's gradients in lockstep, as the method counts its cost: `chains` a round of the stream and the
    # longest step-size search for every chain. A chain's own search can be shorter, so this count can exceed the
    # gradients the chains ask for: the route has no count of actual gradient requests.
    online_lockstep = ext.online_finished_gradients(s)
    counted = findall(s.counted)
    left = setdiff(1:n, counted)
    cut = Int(s.cut)
    costs = slot_costs(steps, s.counted, cut)
    # A counted chain's draws are its first `cut` kept draws, those the end's evidence read. The route reports no log
    # density or gradient at a kept draw; they are evaluated here, one gradient a draw (`result_gradient_calls`), the
    # chains on the targets' tasks.
    done, reported = Threads.Atomic{Int}(0), ReentrantLock()
    results = threaded_map(targets, counted) do target, i
        P = reduce(hcat, X[i][1:cut]; init = zeros(d, 0))
        G, g = zeros(d, cut), zeros(d)
        lp = map(1:cut) do j
            v = Float64(target.density(g, P[:, j]))
            G[:, j] .= g
            v
        end
        ess = [Float64(coordinate_ess_rhat(P[k, :], 1, cut)[1]) for k in 1:d]
        index = Threads.atomic_add!(done, 1) + 1
        p.node === nothing ||
            lock(() -> update_progress!(p.node, nothing; results = "$index of $(length(counted)) chains"), reported)
        sampling = costs.retained[i]
        (; posterior_position = P, posterior_gradient = G, posterior_log_density = lp, ess,
         stepsize = Float64(s.step[i]), n_divergent_samples = divergences_through(s, div, blocks, i, cut),
         total_evaluation_counter = nothing, sampling_evaluation_counter = sampling, chain_index = i, n_samples = cut)
    end
    result_gradients = cut * length(counted)
    # The ESS and the gradients at the results' draws are part of the call's cost, and so of its time; a resumed run's
    # time adds the seconds it took up to the save it resumed from.
    before = saves === nothing ? 0.0 : saves.before
    elapsed = before + (time_ns() - began) / 1e9
    scores = mass_scores(ext, s)
    chains = map(1:n) do i
        used = s.counted[i] ? cut : 0
        sampling = costs.all[i]   # every kept draw of the chain, those beyond `cut` and an omitted chain's included
        base = (; chain_index = i, status = s.counted[i] ? :completed : :stuck, n_samples = length(X[i]),
                n_retained_samples = used, kept_draws = length(X[i]), stepsize = Float64(s.step[i]),
                divergent_fraction = iszero(s.kept[i]) ? nothing : s.kept_divergent[i] / s.kept[i],
                # the route counts its gradients for the run, not by chain, except the first stage's lane (none
                # from draws: their gradients are the chart's, not a chain's)
                gradient_calls = nothing,
                initialization_gradient_calls = stage === nothing ? 0 : Int(stage.gradients_by_lane[i]),
                sampling_gradient_calls = sampling, total_evaluation_counter = nothing,
                sampling_evaluation_counter = sampling, scores[i]...)
        s.counted[i] ? base : merge(base, (; stuck_reason = left_out_reason(s, i)))
    end
    floor = something(min_completed, 1)
    ended_on_evidence = !s.stopped && s.status == 0 && evidence.evidence_met
    quorum_met = ended_on_evidence && length(counted) >= floor
    stop_reason = s.stopped ? :stopped : s.status != 0 ? :status : !evidence.evidence_met ? :diagnostics_unmet :
                  quorum_met ? (isempty(left) ? :all_completed : :evidence) : :quorum_unmet
    sampling_gradients = sum(costs.all; init = 0)
    retained_gradients = sum(costs.retained; init = 0)
    lockstep = run.initialization + online_lockstep + result_gradients
    n_samples_total = cut * length(counted)
    n_divergent_total = sum(r -> r.n_divergent_samples, results; init = 0)
    divergent_fraction = n_samples_total > 0 ? n_divergent_total / n_samples_total : nothing
    selection_warning = ""
    if ended_on_evidence && divergent_fraction !== nothing && divergent_fraction > warn_divergent_fraction
        pct = round(100 * divergent_fraction; digits = 2)
        selection_warning = "$(n_divergent_total) of $(n_samples_total) returned draws diverged ($(pct)%). " *
            "The warning threshold is $(100 * warn_divergent_fraction)%. Inspect the draws before using this fit."
        @warn selection_warning
    end
    low = findall(s.low_mass)
    if ended_on_evidence && !isempty(low)
        text = "$(length(low)) of $n chains were left out because the region they sampled holds a negligible share of the " *
            "posterior mass (`stuck_reason = :low_mass`): $(low_mass_text(scores, low)). The estimate of that mass " *
            "ignores correlations between coordinates. If the region could be a real mode, pass " *
            "`max_admitted_log_mass_gap = Inf` to keep every chain."
        @warn text
        selection_warning = isempty(selection_warning) ? text : selection_warning * "\n" * text
    end
    completion = (; policy = :chart_route, adaptation = :chart, min_completed = floor, max_admitted_log_mass_gap,
        n_requested = n, n_started = n, n_completed = length(counted), n_failed = 0, n_stuck = length(left),
        n_omitted = length(left), requested_chain_indices = collect(1:n), started_chain_indices = collect(1:n),
        completed_chain_indices = counted, failed_chain_indices = Int[], stuck_chain_indices = left,
        omitted_chain_indices = left, chains, quorum_met, stop_reason, elapsed_seconds = elapsed, time,
        n_samples = n_samples_total, n_divergent_samples = n_divergent_total, divergent_fraction,
        # WarmupHMC's `gradient_calls` and `attempt_gradient_calls` count actual gradient requests, which the route
        # does not count (above): `nothing`. The route's total is `lockstep_gradient_calls`.
        gradient_calls = nothing, attempt_gradient_calls = nothing, lockstep_gradient_calls = lockstep,
        initialization_gradient_calls = run.initialization, online_lockstep_gradient_calls = online_lockstep,
        result_gradient_calls = result_gradients, sampling_gradient_calls = sampling_gradients,
        retained_sampling_gradient_calls = retained_gradients,
        total_evaluation_counter = nothing, sampling_evaluation_counter = sampling_gradients,
        evidence..., cut, validation,
        stopped = Bool(s.stopped), status = Int(s.status),
        # where the chart came from: learned in warm-up after the first stage (`:learned`), fitted from `draws` and
        # held by the starts (`:draws`, only the step sizes adapted), or fitted from `draws` and not holding them, so
        # learned in warm-up from the draws' starts (`:cold_fallback`); or from nowhere, with the run in the model's own
        # coordinates (`:none`, whatever it started from). `draws` holds the fit from `draws`, `nothing` without it
        chart = (; run.family, control = copy(s.control), next_control = copy(s.next_control), learned = Bool(s.learned),
                 source = iszero(s.control[1]) ? :none : run.source, draws = run.fitted,
                 window = size(s.WX, 1), memory),
        first_stage = stage === nothing ? nothing :
                      (; stage.gradients, stage.below, stage.level, stage.timed, stage.status),
        seeds = (; first_stage = stage === nothing ? nothing : run.seeds.first_stage, run.seeds.warmup), run.settings,
        # the chains stepped at once on Julia's threads, a group each (one group: all chains in one call); the draws are
        # the same for every grouping
        groups = [collect(g) for g in groups],
        selection_warning, checks, warmup,
        # the run's saves with `checkpoint_dir` (`nothing` without): where, how many this call wrote, whether it
        # resumed a saved run, and the seconds that run had taken up to the save it resumed from
        checkpoint = saves === nothing ? nothing :
                     (; saves.plan.dir, resumed, saves = saves.count, elapsed_before = saves.before))
    outcome = (; results, completion)
    update_progress!(p.node, string(stop_reason); result_gradients, online_lockstep_gradients = online_lockstep)
    quorum_met || throw(WarmupHMC.CompletionQuorumError(outcome))
    outcome
end

end
