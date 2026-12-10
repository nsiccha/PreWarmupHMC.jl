# WarmupHMC's quorum sampler with the chart route (ext/PreWarmupHMCWarmupHMCExt.jl): eight schools and the toy through
# `completion_warmup_mcmc(rngs, t; adaptation = :chart, ...)`, the fields of its result, the keywords it refuses by
# name, and its draws against the route called directly with the same seeds.
using Random

# The fields of a counted chain's result: those WarmupHMC's completion results and the chart route both have.
const CHART_RESULT_FIELDS = (:posterior_position, :posterior_gradient, :posterior_log_density, :ess, :stepsize,
                             :n_divergent_samples, :total_evaluation_counter, :sampling_evaluation_counter,
                             :chain_index, :n_samples)

# The route called directly: the seeds drawn from each RNG as the method draws them (the first stage's, then the
# warm-up's), the first stage, then the entries until they finish. Returns the last state, each chain's kept draws and
# the last look's row.
function chart_route_directly(rngs, t, pool; settings)
    n = length(rngs)
    first_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    warmup_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    stage = PreWarmupHMC.prewarmup(t, pool; chains = n, seeds = first_seeds)
    E = PreWarmupHMC.online_entries(t; chains = n, settings)
    s = PreWarmupHMC.online_start(E, stage.x)
    X = [Vector{Float64}[] for _ in 1:n]
    row = Float64[]
    while true
        s, r = PreWarmupHMC.online_step(E, warmup_seeds, s)
        for k in 1:r.kept_count
            push!(X[r.kept_chain[k]], r.kept_X[:, k])
        end
        isnan(r.look_row[1]) || (row = copy(r.look_row))
        r.finished && return s, X, row
    end
end

refusal(f) = try
    f()
    nothing
catch e
    e
end

@testset "completion_warmup_mcmc(...; adaptation = :chart)" begin
    if Base.find_package("WarmupHMC") === nothing || Base.find_package("ReactiveKernelMethods") === nothing
        @test_skip "WarmupHMC or ReactiveKernelMethods is not in this environment"
    else
        @eval using ReactiveKernelMethods, WarmupHMC
        complete(args...; kwargs...) = Base.invokelatest(WarmupHMC.completion_warmup_mcmc, args...; kwargs...)
        direct(args...; kwargs...) = Base.invokelatest(chart_route_directly, args...; kwargs...)

        eight_schools = @rkppl begin
            mu ~ Normal(0, 5)
            tau ~ HalfCauchy(5)
            theta[axes(y, 1)] .~ Normal.(mu, tau)
            y .~ Normal.(theta, sigma)
            theta_ls = log(tau)
        end
        binding = eight_schools(; sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]) |
                  (; y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
        plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
        t8 = Target(build_kernel(plan), plan; cells = (theta = (location = :mu, log_scale = :theta_ls, target = 1.0),))
        d8, n8 = length(t8.names), 8
        pool8 = randn(Xoshiro(5), d8, 2n8)

        @testset "eight schools: the result, and the same draws as the route called directly" begin
            out = complete([Xoshiro(100 + i) for i in 1:n8], t8; adaptation = :chart, init = pool8)
            c = out.completion
            @test c.adaptation === :chart && c.quorum_met && c.stop_reason in (:all_completed, :evidence)
            @test c.n_requested == n8 && length(c.chains) == n8 && c.completed_chain_indices == map(r -> r.chain_index, out.results)
            @test c.ess_bulk >= c.settings.ess && c.ess_tail >= c.settings.ess && c.rhat < c.settings.rhat
            # no count of actual gradient requests (WarmupHMC's unit): `nothing`; the lockstep total adds the stages
            @test c.gradient_calls === nothing && c.attempt_gradient_calls === nothing && c.elapsed_seconds > 0
            @test c.lockstep_gradient_calls ==
                  c.initialization_gradient_calls + c.online_lockstep_gradient_calls + c.result_gradient_calls
            @test c.result_gradient_calls == c.n_samples == sum(r -> r.n_samples, out.results)
            # every chain's kept draws count towards the sampling cost; a result's counter covers only its draws
            @test c.sampling_gradient_calls == c.sampling_evaluation_counter ==
                  sum(ch -> ch.sampling_gradient_calls, c.chains)
            @test c.retained_sampling_gradient_calls == sum(r -> r.sampling_evaluation_counter, out.results)
            @test c.retained_sampling_gradient_calls <= c.sampling_gradient_calls <= c.online_lockstep_gradient_calls
            @test all(ch -> ch.sampling_gradient_calls == ch.sampling_evaluation_counter, c.chains)
            for r in out.results
                @test propertynames(r) == CHART_RESULT_FIELDS
                @test size(r.posterior_position) == size(r.posterior_gradient) == (d8, c.cut) && r.n_samples == c.cut
                @test length(r.posterior_log_density) == c.cut && length(r.ess) == d8 && all(>(0), r.ess)
                g = zeros(d8)
                @test t8.density(g, r.posterior_position[:, end]) == r.posterior_log_density[end]
                @test g == r.posterior_gradient[:, end]
                @test r.sampling_evaluation_counter >= r.n_samples && r.total_evaluation_counter === nothing
            end
            for ch in c.chains
                @test ch.status === (ch.chain_index in c.completed_chain_indices ? :completed : :stuck)
                ch.status === :stuck && @test ch.stuck_reason in (:not_finite, :warming, :lagging)
            end
            s, X, row = direct([Xoshiro(100 + i) for i in 1:n8], t8, pool8; settings = c.settings)
            @test findall(s.counted) == c.completed_chain_indices && s.cut == c.cut
            @test c.online_lockstep_gradient_calls == Int(row[3])    # as the look that ended the run counted them
            @test all(r -> r.posterior_position == reduce(hcat, X[r.chain_index][1:s.cut]), out.results)
            @test c.seeds.first_stage == [Int64(rand(Xoshiro(100 + i), UInt32)) for i in 1:n8]
        end

        @testset "keywords the route cannot honour are refused by name, before any chain starts" begin
            rngs = [Xoshiro(i) for i in 1:4]
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8, n_draws = 100, checkpoint_dir = "x",
                                       scale_centering = true, progress = nothing, max_admitted_log_mass_gap = 10,
                                       nonlinear_adapt = true))
            @test e isa ArgumentError
            for k in ("n_draws", "checkpoint_dir", "scale_centering", "progress", "max_admitted_log_mass_gap",
                      "nonlinear_adapt")
                @test occursin("`$k`", e.msg)
            end
            @test rngs[1] == Xoshiro(1)                               # refused before a seed was drawn
            e = refusal(() -> complete(rngs, t8; adaptation = :chart))
            @test e isa ArgumentError && occursin("`init`", e.msg)
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8[:, 1:3]))
            @test e isa ArgumentError && occursin("at least 4 points", e.msg)
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8, min_completed = 5))
            @test e isa ArgumentError && occursin("min_completed", e.msg)
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8, first_stage = (; level = 1)))
            @test e isa ArgumentError && occursin("`level`", e.msg)
            # without `adaptation = :chart` the call is WarmupHMC's own, which alone knows this keyword's history
            e = refusal(() -> complete(rngs, t8; grace_seconds = 1))
            @test e isa ArgumentError && occursin("`grace_seconds` was removed", e.msg)
        end

        @testset "the sampling cost of a chain left out with kept draws" begin
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            # four slots: counted with three kept draws, left out with two, counted with one, left out with none
            costs = ext.slot_costs([[3, 4, 5], [2, 2], [7], Int[]], [true, false, true, false], 1)
            @test costs.all == [12, 4, 7, 0]          # the left-out slot's draws are paid for all the same
            @test costs.retained == [3, 0, 7, 0]      # a result returns only its first `cut` draws
        end

        @testset "the toy: a chain that cannot move is left out, and a quorum it cannot meet throws" begin
            y, s, c = [1.0, -2.0, 0.5, 3.0, 0.0], [1.0, 2.0, 0.5, 1.5, 3.0], [0.2, -1.0, 0.0, 0.7, 1.3]
            t = toy_target(y, s, c, [1.0, 1.0, 1.0, 1.0, 1.0]; stuck_above = 20.0)
            d, n = length(t.names), 4
            pool = randn(Xoshiro(7), d, n)                            # no new starts: the stage hands every lane on
            pool[1, 2] = 40.0                                         # where the model cannot be evaluated
            out = complete([Xoshiro(200 + i) for i in 1:n], t; adaptation = :chart, init = pool)
            @test out.completion.quorum_met && out.completion.stuck_chain_indices == [2]
            @test out.completion.chains[2].stuck_reason === :not_finite && 2 ∉ map(r -> r.chain_index, out.results)
            @test all(r -> propertynames(r) == CHART_RESULT_FIELDS, out.results)
            e = refusal(() -> complete([Xoshiro(200 + i) for i in 1:n], t; adaptation = :chart, init = pool,
                                       min_completed = n))
            @test e isa WarmupHMC.CompletionQuorumError && e.outcome.completion.stop_reason === :quorum_unmet
            @test e.outcome.completion.n_completed == n - 1 && e.outcome.completion.min_completed == n
            # a host that stops the run before its evidence gets no fit: the quorum is unmet whatever the count
            e = refusal(() -> complete([Xoshiro(200 + i) for i in 1:n], t; adaptation = :chart, init = pool,
                                       stop_requested = () -> true))
            @test e isa WarmupHMC.CompletionQuorumError && e.outcome.completion.stop_reason === :stopped
            @test isempty(e.outcome.results)
        end
    end
end
