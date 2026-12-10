# The chart route behind WarmupHMC's quorum sampler: `WarmupHMC.completion_warmup_mcmc(rngs, t::Target;
# adaptation = :chart, ...)` runs PreWarmupHMC's own route (the first stage, then the warm-up that learns its chart and
# the pooled stream, through the entries) and returns the `(; results, completion)` WarmupHMC's completion returns.
# Without `adaptation = :chart` a call goes to WarmupHMC's own method, as before this extension.
module PreWarmupHMCWarmupHMCExt

using PreWarmupHMC: PreWarmupHMC, Target, default_family, default_settings
using WarmupHMC: WarmupHMC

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
    :callback => "the chart route has no warm-up windows to call back at; pass `stop_requested` to end it",
    :stuck_stepsize_ratio => "the chart route counts chains by its own rule (at least half the median number of " *
                             "kept draws, and 8, with every chain's draws agreeing)",
    :max_admitted_divergent_fraction => "the chart route counts chains by its own rule, not by their divergences",
    :max_admitted_log_mass_gap => "the chart route counts chains by its own rule, not by a mass comparison",
    :progress => "the chart route does not draw a progress tree yet",
    :description => "it names the progress tree, which the chart route does not draw yet",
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
                        "example draws from the model's prior); its first $n columns start the chains"))
pool_matrix(init, d, n) = throw(ArgumentError("`init` must be a matrix of points (columns) or one vector per chain"))

const FIRST_STAGE_KEYS = (:seconds, :max_steps, :states, :rounds)

# Why a chain that does not count was left out: its log density is not a number where it ended, it never ended its
# warm-up, or it kept too few draws to count.
left_out_reason(s, i) = !isfinite(s.F[i]) ? :not_finite : s.warming[i] != 0 ? :warming : :lagging

# The leapfrog steps (one target gradient each) behind each chain's kept draws: `all` over every kept draw of the
# chain, counted or not, and `retained` over the first `cut` of a counted chain, those its result returns (0 for a
# chain that does not count). `steps[i]` holds chain i's kept draws' steps in order, `counted[i]` whether it counts.
function slot_costs(steps, counted, cut)
    all = [sum(steps[i]; init = 0) for i in eachindex(steps)]
    retained = [counted[i] ? sum(steps[i][1:cut]; init = 0) : 0 for i in eachindex(steps)]
    (; all, retained)
end

function chart_completion(rngs::AbstractVector, t::Target; init = missing, min_completed = nothing,
                          settings = nothing, family = nothing, first_stage::NamedTuple = (;),
                          stop_requested = nothing, kwargs...)
    refuse(kwargs)
    n, d = length(rngs), length(t.names)
    Base.require_one_based_indexing(rngs)
    n > 0 || throw(ArgumentError("At least one RNG is required."))
    min_completed === nothing || min_completed isa Integer && !(min_completed isa Bool) && 1 <= min_completed <= n ||
        throw(ArgumentError("`min_completed` must be an integer in 1:$n."))
    stop_requested === nothing || applicable(stop_requested) ||
        throw(ArgumentError("stop_requested must be a callable with no arguments"))
    for k in keys(first_stage)
        k in FIRST_STAGE_KEYS || throw(ArgumentError("`first_stage` takes $(join(FIRST_STAGE_KEYS, ", ")); not `$k`"))
    end
    pool = pool_matrix(init, d, n)
    settings = something(settings, default_settings(t; chains = n))
    settings.chains == n || throw(ArgumentError("`settings.chains` is $(settings.chains); there are $n RNGs"))
    family = something(family, default_family(t))
    # Two counter-based seeds a chain, drawn from its RNG in this order: the first stage's lane, then the warm-up's
    # chain, so that the two never read the same numbers.
    first_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    warmup_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    began = time_ns()
    stage = PreWarmupHMC.prewarmup(t, pool; chains = n, seeds = first_seeds, first_stage...)
    E = PreWarmupHMC.online_entries(t; chains = n, settings, family)
    s = PreWarmupHMC.online_start(E, stage.x)
    X = [Vector{Float64}[] for _ in 1:n]
    div = [Bool[] for _ in 1:n]
    steps = [Int[] for _ in 1:n]
    while true
        stop = stop_requested !== nothing && stop_requested() === true
        s, r = PreWarmupHMC.online_step(E, warmup_seeds, s; stop)
        for k in 1:r.kept_count
            c = r.kept_chain[k]
            push!(X[c], r.kept_X[:, k])
            push!(div[c], r.kept_div[k] != 0)
            push!(steps[c], Int(r.kept_steps[k]))
        end
        r.finished && break
    end
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    # The online run's gradients in lockstep, as the method counts its cost: `chains` a round of the stream and the
    # longest step-size search for every chain. The entries compute a chain's whole trajectory when it starts, so a
    # trajectory in flight at the end or at a learning barrier costs requests the lockstep count does not hold, and a
    # chain's own search fewer: the route has no count of actual gradient requests.
    online_lockstep = ext.online_finished_gradients(s)
    counted = findall(s.counted)
    left = setdiff(1:n, counted)
    cut = Int(s.cut)
    costs = slot_costs(steps, s.counted, cut)
    # A counted chain's draws are its first `cut` kept draws, those the end's evidence read. The route reports no log
    # density or gradient at a kept draw; they are evaluated here, one gradient a draw (`result_gradient_calls`).
    results = map(counted) do i
        P = reduce(hcat, X[i][1:cut]; init = zeros(d, 0))
        G, g = zeros(d, cut), zeros(d)
        lp = map(1:cut) do j
            v = Float64(t.density(g, P[:, j]))
            G[:, j] .= g
            v
        end
        ess = [Float64(ext.online_coordinate_diagnostics(P[k, :], 1, cut)[1]) for k in 1:d]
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
                # the route counts its gradients for the run, not by chain, except the first stage's lane
                gradient_calls = nothing, initialization_gradient_calls = Int(stage.gradients_by_lane[i]),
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
    lockstep = Int(stage.gradients) + online_lockstep + result_gradients
    completion = (; policy = :chart_route, adaptation = :chart, min_completed = floor,
        n_requested = n, n_started = n, n_completed = length(counted), n_failed = 0, n_stuck = length(left),
        n_omitted = length(left), requested_chain_indices = collect(1:n), started_chain_indices = collect(1:n),
        completed_chain_indices = counted, failed_chain_indices = Int[], stuck_chain_indices = left,
        omitted_chain_indices = left, chains, quorum_met, stop_reason, elapsed_seconds = elapsed,
        n_samples = cut * length(counted), n_divergent_samples = sum(r -> r.n_divergent_samples, results; init = 0),
        # WarmupHMC's `gradient_calls` and `attempt_gradient_calls` count actual gradient requests, which the route
        # does not count (above): `nothing`. The route's total is `lockstep_gradient_calls`.
        gradient_calls = nothing, attempt_gradient_calls = nothing, lockstep_gradient_calls = lockstep,
        initialization_gradient_calls = Int(stage.gradients), online_lockstep_gradient_calls = online_lockstep,
        result_gradient_calls = result_gradients, sampling_gradient_calls = sampling_gradients,
        retained_sampling_gradient_calls = retained_gradients,
        total_evaluation_counter = nothing, sampling_evaluation_counter = sampling_gradients,
        ess_bulk = Float64(s.ess_bulk), ess_tail = Float64(s.ess_tail), rhat = Float64(s.rhat), cut,
        stopped = Bool(s.stopped), status = Int(s.status),
        chart = (; family, control = copy(s.control), next_control = copy(s.next_control), learned = Bool(s.learned)),
        first_stage = (; gradients = Int(stage.gradients), below = stage.below, level = stage.level,
                       timed = stage.timed, status = stage.status),
        seeds = (; first_stage = first_seeds, warmup = warmup_seeds), settings,
        selection_warning = "")
    outcome = (; results, completion)
    quorum_met || throw(WarmupHMC.CompletionQuorumError(outcome))
    outcome
end

end
