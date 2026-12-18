# The chart route behind WarmupHMC's quorum sampler: `WarmupHMC.completion_warmup_mcmc(rngs, t::Target;
# adaptation = :chart, ...)` runs PreWarmupHMC's own route (the first stage, then the warm-up that learns its chart and
# the pooled stream, through the entries) and returns the `(; results, completion)` WarmupHMC's completion returns.
# With `draws` it starts instead from carried draws: the chart fitted from them (`draws_chart`), the chains started at
# them (`carried_start`), and only the step sizes adapted in the stream. Without `adaptation = :chart` a call goes to
# WarmupHMC's own method, as before this extension.
module PreWarmupHMCWarmupHMCExt

using PreWarmupHMC: PreWarmupHMC, Target, default_family, default_settings, window_size
using WarmupHMC: WarmupHMC
using Treebars: ProgressNode, with_progress, update_progress!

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
    :checkpoint_dir => "the chart route writes no checkpoints; resume a run through PreWarmupHMC's entries " *
                       "(`online_step` takes and returns the whole state)",
    :resume => "the chart route writes no checkpoints to resume from",
    :overwrite => "the chart route writes no checkpoints",
    :scale_centering => "the chart route learns its own frame (the chart); scale centering belongs to the windowed " *
                        "adaptation",
    :callback => "the chart route has no warm-up windows; use `on_progress` to observe it or `stop_requested` to end it",
    :stuck_stepsize_ratio => "the chart route counts chains by its own rule (at least half the median number of " *
                             "kept draws, and 8, with every chain's draws agreeing)",
    :max_admitted_divergent_fraction => "the chart route counts chains by its own rule, not by their divergences",
    :max_admitted_log_mass_gap => "the chart route counts chains by its own rule, not by a mass comparison",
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

# The target's gradients at the draws, one evaluation a draw: NaN where the log density is not finite, so that the
# chart's fit leaves that draw out.
function draw_gradients(t::Target, D)
    GD, g = similar(D), zeros(size(D, 1))
    for j in axes(D, 2)
        v = Float64(t.density(g, D[:, j]))
        GD[:, j] .= isfinite(v) ? g : NaN
    end
    GD
end

# The draws' gradients and the target evaluations they cost: the caller's `GD` as given, nonfinite entries included,
# for none, or the target's at the draws, one evaluation a draw, when the caller gave none.
carried_gradients(t::Target, carried) =
    carried.GD === nothing ? (draw_gradients(t, carried.D), size(carried.D, 2)) : (carried.GD, 0)

# Why a chain that does not count was left out: its log density is not a number where it ended, it never ended its
# warm-up, or it kept too few draws to count.
left_out_reason(s, i) = !isfinite(s.F[i]) ? :not_finite : s.warming[i] != 0 ? :warming : :lagging

const NO_CHECKS = (; n = 0, first_ess = nothing, waiting_for_rhat = 0, waiting_for_rhat_all = 0)

# Only the cut identifies a fresh check. Between checks progress and R-hat retain their last values.
# This driver uses the standard end rule, including for starts from saved draws. Once the counted chains
# pass, use the entry's verdict for all chains: the row alone does not say whether every draw was finite.
function record_check(checks, s, r, settings)
    isnan(r.look_row[1]) && return checks
    (; n, first_ess, waiting_for_rhat, waiting_for_rhat_all) = checks
    n += 1
    if r.progress == 1   # the smaller of bulk and tail ESS has reached the target
        first_ess === nothing && (first_ess = n)
        if !(s.rhat < settings.rhat)
            waiting_for_rhat += 1
        elseif !r.finished || s.stopped
            waiting_for_rhat_all += 1
        end
    end
    (; n, first_ess, waiting_for_rhat, waiting_for_rhat_all)
end

# The leapfrog steps (one target gradient each) behind each chain's kept draws: `all` over every kept draw of the
# chain, counted or not, and `retained` over the first `cut` of a counted chain, those its result returns (0 for a
# chain that does not count). `steps[i]` holds chain i's kept draws' steps in order, `counted[i]` whether it counts.
function slot_costs(steps, counted, cut)
    all = [sum(steps[i]; init = 0) for i in eachindex(steps)]
    retained = [counted[i] ? sum(steps[i][1:cut]; init = 0) : 0 for i in eachindex(steps)]
    (; all, retained)
end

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

# online_look_row is new only on a check. Read the cut (always present then), not a diagnostic that may be NaN.
# The final step can carry a check too. Its counted set is the look's, even before the run has finished.
function report_step!(p, learning, s, r)
    row = r.look_row
    if learning
        p.node === nothing || update_progress!(p.node, nothing; learning = "$(Int(s.transitions)) transitions")
        s.phase == 3 && phase!(p, :stream, "Sampling")
        return
    end
    p.node === nothing && isnan(row[1]) && return
    warming = count(>(0.5), s.warming)
    if p.node !== nothing
        update_progress!(p.node, nothing; stream = "round $(Int(s.rounds)), $(Int(sum(s.kept))) draws kept",
                         warming = "$warming of $(length(s.warming)) chains")
    end
    isnan(row[1]) && return
    look = (; cut = Int(row[1]), n_counted = Int(row[2]), n_warming = warming,
            online_lockstep_gradient_calls = Int(row[3]), ess_bulk = row[4], ess_tail = row[5],
            rhat = row[6], rhat_all = row[7], z_agree = row[8])
    if p.node !== nothing
        all_chains = isnan(look.rhat_all) ? "" : ", all $(round(look.rhat_all; sigdigits = 5))"
        update_progress!(p.node, nothing;
            last_check = "$(look.cut) draws per chain, $(look.n_counted) chains counted",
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
        run_chart(ChartProgress(node, on_progress), rngs, t; kwargs...)
    end
end

function run_chart(p, rngs::AbstractVector, t::Target; init = missing, draws = nothing, min_completed = nothing,
                   settings = nothing, family = nothing, first_stage::NamedTuple = (;),
                   stop_requested = nothing, warn_divergent_fraction::Real = 0.01, kwargs...)
    refuse(kwargs)
    n, d = length(rngs), length(t.names)
    Base.require_one_based_indexing(rngs)
    n > 0 || throw(ArgumentError("At least one RNG is required."))
    min_completed === nothing || min_completed isa Integer && !(min_completed isa Bool) && 1 <= min_completed <= n ||
        throw(ArgumentError("`min_completed` must be an integer in 1:$n."))
    (isfinite(warn_divergent_fraction) && 0 <= warn_divergent_fraction <= 1) ||
        throw(ArgumentError("`warn_divergent_fraction` must be finite and in [0, 1]; pass 1.0 to suppress the warning"))
    stop_requested === nothing || applicable(stop_requested) ||
        throw(ArgumentError("stop_requested must be a callable with no arguments"))
    for k in keys(first_stage)
        k in FIRST_STAGE_KEYS || throw(ArgumentError("`first_stage` takes $(join(FIRST_STAGE_KEYS, ", ")); not `$k`"))
    end
    pool = draws === nothing ? pool_matrix(init, d, n) : nothing
    settings = something(settings, default_settings(t; chains = n))
    settings.chains == n || throw(ArgumentError("`settings.chains` is $(settings.chains); there are $n RNGs"))
    carried = draws === nothing ? nothing : draws_checked(draws, init, first_stage, d, n, window_size(settings))
    family = something(family, default_family(t))
    # Two counter-based seeds a chain, drawn from its RNG in this order: the first stage's lane, then the warm-up's
    # chain, so that the two never read the same numbers. A start from draws runs no first stage but draws both, so a
    # chain's warm-up seed is the one a cold call with the same RNGs gives it.
    first_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    warmup_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    began = time_ns()
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    if carried === nothing
        phase!(p, :first_stage, "Finding starting points")
        stage = ext.run_prewarmup(first_stage_updates(p.node), t, pool; chains = n, seeds = first_seeds, first_stage...,
                                  metric_rank = settings.metric_rank)
        initialization = Int(stage.gradients)
    else
        phase!(p, :preparing_draws, "Preparing saved draws")
        stage = nothing
        GD, initialization = carried_gradients(t, carried)
        update_progress!(p.node, nothing; saved_draws = size(carried.D, 2))
    end
    phase!(p, :building_entries, "Building sampling entries")
    E = PreWarmupHMC.online_entries(t; chains = n, settings, family)
    if carried === nothing
        phase!(p, :starting, "Starting chains")
        s = PreWarmupHMC.online_start(E, stage.x; metric = stage.metric)
        source, fitted = :learned, nothing
    else
        phase!(p, :starting, "Fitting the chart and starting chains from saved draws")
        # `draws_start`, in its two steps so the fit's numbers are reported: the chart from the draws, then the chains
        # started at the draws in that chart, or cold from them when it does not hold them (`carried_start`).
        fit = PreWarmupHMC.draws_chart(E, carried.D, GD; carried.metric)
        s = PreWarmupHMC.carried_start(E, fit, carried.log_step)
        source = Int(s.phase) == 2 && Bool(s.learned) ? :draws : :cold_fallback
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
            ":cold_fallback)"
    end
    checks = NO_CHECKS
    X = [Vector{Float64}[] for _ in 1:n]
    div = [Bool[] for _ in 1:n]
    steps = [Int[] for _ in 1:n]
    s.phase < 2 ? phase!(p, :learning, "Learning the chart") : phase!(p, :stream, "Sampling")
    while true
        stop = stop_requested !== nothing && stop_requested() === true
        learning = s.phase < 2
        s, r = PreWarmupHMC.online_step(E, warmup_seeds, s; stop)
        if p.node !== nothing || p.observer !== nothing
            report_step!(p, learning, s, r)
        end
        for k in 1:r.kept_count
            c = r.kept_chain[k]
            push!(X[c], r.kept_X[:, k])
            push!(div[c], r.kept_div[k] != 0)
            push!(steps[c], Int(r.kept_steps[k]))
        end
        checks = record_check(checks, s, r, settings)
        r.finished && break
    end
    phase!(p, :results, "Preparing results")
    # The online run's gradients in lockstep, as the method counts its cost: `chains` a round of the stream and the
    # longest step-size search for every chain. A chain's own search can be shorter, so this count can exceed the
    # gradients the chains ask for: the route has no count of actual gradient requests.
    online_lockstep = ext.online_finished_gradients(s)
    counted = findall(s.counted)
    left = setdiff(1:n, counted)
    cut = Int(s.cut)
    costs = slot_costs(steps, s.counted, cut)
    # A counted chain's draws are its first `cut` kept draws, those the end's evidence read. The route reports no log
    # density or gradient at a kept draw; they are evaluated here, one gradient a draw (`result_gradient_calls`).
    results = map(enumerate(counted)) do (index, i)
        P = reduce(hcat, X[i][1:cut]; init = zeros(d, 0))
        G, g = zeros(d, cut), zeros(d)
        lp = map(1:cut) do j
            v = Float64(t.density(g, P[:, j]))
            G[:, j] .= g
            v
        end
        ess = [Float64(ext.online_coordinate_diagnostics(P[k, :], 1, cut)[1]) for k in 1:d]
        p.node === nothing || update_progress!(p.node, nothing; results = "$index of $(length(counted)) chains")
        sampling = costs.retained[i]
        (; posterior_position = P, posterior_gradient = G, posterior_log_density = lp, ess,
         stepsize = Float64(s.step[i]), n_divergent_samples = count(div[i][1:cut]),
         total_evaluation_counter = nothing, sampling_evaluation_counter = sampling, chain_index = i, n_samples = cut)
    end
    result_gradients = cut * length(counted)
    # The ESS and the gradients at the results' draws are part of the call's cost, and so of its time.
    elapsed = (time_ns() - began) / 1e9
    chains = map(1:n) do i
        used = s.counted[i] ? cut : 0
        sampling = costs.all[i]   # every kept draw of the chain, those beyond `cut` and an omitted chain's included
        base = (; chain_index = i, status = s.counted[i] ? :completed : :stuck, n_samples = length(X[i]),
                n_retained_samples = used, kept_draws = length(X[i]), stepsize = Float64(s.step[i]),
                divergent_fraction = isempty(div[i]) ? nothing : count(div[i]) / length(div[i]),
                # the route counts its gradients for the run, not by chain, except the first stage's lane (none
                # from draws: their gradients are the chart's, not a chain's)
                gradient_calls = nothing,
                initialization_gradient_calls = stage === nothing ? 0 : Int(stage.gradients_by_lane[i]),
                sampling_gradient_calls = sampling, total_evaluation_counter = nothing,
                sampling_evaluation_counter = sampling)
        s.counted[i] ? base : merge(base, (; stuck_reason = left_out_reason(s, i)))
    end
    floor = something(min_completed, 1)
    ended_on_evidence = !s.stopped && s.status == 0
    quorum_met = ended_on_evidence && length(counted) >= floor
    stop_reason = !ended_on_evidence ? (s.stopped ? :stopped : :status) :
                  quorum_met ? (isempty(left) ? :all_completed : :evidence) : :quorum_unmet
    sampling_gradients = sum(costs.all; init = 0)
    retained_gradients = sum(costs.retained; init = 0)
    lockstep = initialization + online_lockstep + result_gradients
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
    completion = (; policy = :chart_route, adaptation = :chart, min_completed = floor,
        n_requested = n, n_started = n, n_completed = length(counted), n_failed = 0, n_stuck = length(left),
        n_omitted = length(left), requested_chain_indices = collect(1:n), started_chain_indices = collect(1:n),
        completed_chain_indices = counted, failed_chain_indices = Int[], stuck_chain_indices = left,
        omitted_chain_indices = left, chains, quorum_met, stop_reason, elapsed_seconds = elapsed,
        n_samples = n_samples_total, n_divergent_samples = n_divergent_total, divergent_fraction,
        # WarmupHMC's `gradient_calls` and `attempt_gradient_calls` count actual gradient requests, which the route
        # does not count (above): `nothing`. The route's total is `lockstep_gradient_calls`.
        gradient_calls = nothing, attempt_gradient_calls = nothing, lockstep_gradient_calls = lockstep,
        initialization_gradient_calls = initialization, online_lockstep_gradient_calls = online_lockstep,
        result_gradient_calls = result_gradients, sampling_gradient_calls = sampling_gradients,
        retained_sampling_gradient_calls = retained_gradients,
        total_evaluation_counter = nothing, sampling_evaluation_counter = sampling_gradients,
        ess_bulk = Float64(s.ess_bulk), ess_tail = Float64(s.ess_tail), rhat = Float64(s.rhat), cut,
        stopped = Bool(s.stopped), status = Int(s.status),
        # where the chart came from: learned in warm-up after the first stage (`:learned`), fitted from `draws` and
        # held by the starts (`:draws`, only the step sizes adapted), or fitted from `draws` and not holding them, so
        # learned in warm-up from the draws' starts (`:cold_fallback`); `draws` holds that fit, `nothing` without it
        chart = (; family, control = copy(s.control), next_control = copy(s.next_control), learned = Bool(s.learned),
                 source, draws = fitted),
        first_stage = stage === nothing ? nothing :
                      (; gradients = Int(stage.gradients), below = stage.below, level = stage.level,
                       timed = stage.timed, status = stage.status),
        seeds = (; first_stage = stage === nothing ? nothing : first_seeds, warmup = warmup_seeds), settings,
        selection_warning, checks)
    outcome = (; results, completion)
    update_progress!(p.node, string(stop_reason); result_gradients, online_lockstep_gradients = online_lockstep)
    quorum_met || throw(WarmupHMC.CompletionQuorumError(outcome))
    outcome
end

end
