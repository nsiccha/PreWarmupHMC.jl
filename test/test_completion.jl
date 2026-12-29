# WarmupHMC's quorum sampler with the chart route (ext/PreWarmupHMCWarmupHMCExt.jl): eight schools and the toy through
# `completion_warmup_mcmc(rngs, t; adaptation = :chart, ...)`, the fields of its result, the keywords it refuses by
# name, and its draws against the route called directly with the same seeds; and eight schools started from a fit's
# draws (`draws`), with the chart fitted from them and only the step sizes adapted, or cold when it does not hold.
using Random
if Base.find_package("WarmupHMC") !== nothing && Base.find_package("ReactiveKernelMethods") !== nothing
    import Treebars
end

# The fields of a counted chain's result: those WarmupHMC's completion results and the chart route both have.
const CHART_RESULT_FIELDS = (:posterior_position, :posterior_gradient, :posterior_log_density, :ess, :stepsize,
                             :n_divergent_samples, :total_evaluation_counter, :sampling_evaluation_counter,
                             :chain_index, :n_samples)

# The route called directly: the seeds drawn from each RNG as the method draws them (the first stage's, then the
# warm-up's), the first stage, then the entries until they finish. Returns the last state, each chain's kept draws and
# every fresh look with the number still warming at that step.
function chart_route_directly(rngs, t, pool; settings)
    n = length(rngs)
    first_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    warmup_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    stage = PreWarmupHMC.prewarmup(t, pool; chains = n, seeds = first_seeds)
    E = PreWarmupHMC.online_entries(t; chains = n, settings)
    s = PreWarmupHMC.online_start(E, stage.x)
    X = [Vector{Float64}[] for _ in 1:n]
    looks = []
    while true
        s, r = PreWarmupHMC.online_step(E, warmup_seeds, s)
        for k in 1:r.kept_count
            push!(X[r.kept_chain[k]], r.kept_X[:, k])
        end
        isnan(r.look_row[1]) || push!(looks, (copy(r.look_row), count(>(0.5), s.warming)))
        r.finished && return s, X, looks
    end
end

# The route from carried draws called directly: the warm-up seeds as the method draws them (after the first stage's,
# which it draws but does not use), `draws_start`, then the entries until they finish. Returns the state after the
# start, the last state, each chain's kept draws, the diagnostic rows and the total number of steps.
function draws_route_directly(rngs, t, D, GD; settings, stop_after_check = false)
    n = length(rngs)
    foreach(rng -> rand(rng, UInt32), rngs)
    warmup_seeds = [Int64(rand(rng, UInt32)) for rng in rngs]
    E = PreWarmupHMC.online_entries(t; chains = n, settings)
    s0 = PreWarmupHMC.draws_start(E, D, GD)
    s, X = s0, [Vector{Float64}[] for _ in 1:n]
    rows, calls = Vector{Float64}[], 0
    while true
        calls += 1
        s, r = PreWarmupHMC.online_step(E, warmup_seeds, s; stop = stop_after_check && !isempty(rows))
        isnan(r.look_row[1]) || push!(rows, copy(r.look_row))
        for k in 1:r.kept_count
            push!(X[r.kept_chain[k]], r.kept_X[:, k])
        end
        r.finished && return s0, s, X, rows, calls
    end
end

# Independent tally from the raw diagnostics of these finite draws, including the final check.
function expected_checks(rows, settings)
    enough(row) = row[4] >= settings.ess && row[5] >= settings.ess
    (; n = length(rows), first_ess = findfirst(enough, rows),
       waiting_for_rhat = count(row -> enough(row) && !(row[6] < settings.rhat), rows),
       waiting_for_rhat_all = count(row -> enough(row) && row[6] < settings.rhat && !(row[7] < settings.rhat), rows))
end

# Count flag reads independently of timing and compiler optimizations.
mutable struct TrackedFlags <: AbstractVector{Bool}
    flags::Vector{Bool}
    reads::Int
end
Base.size(v::TrackedFlags) = size(v.flags)
function Base.getindex(v::TrackedFlags, i::Int)
    v.reads += 1
    v.flags[i]
end

function divergence_state(div)
    kept_divergent = count.(div)
    n, none = length(div), fill(NaN, length(div))
    (; kept = length.(div), kept_divergent, n_kept_divergent = sum(kept_divergent), low_mass = falses(n), log_mass = none,
       log_mass_se = none, log_mass_ceiling = none)
end

# Read the two sets directly from the flags, including earlier looks in a saved run.
function scanned_divergences(ext, div, kept = length.(div))
    counted, cut, _ = ext.online_counted(kept)
    chains = findall(counted)
    common = [count(view(div[c], 1:cut)) for c in chains]
    each = [count(view(div[c], 1:kept[c])) for c in eachindex(div)]
    (; common = (; cut, chains = Tuple(chains), divergent = Tuple(common), n_divergent = sum(common; init = 0),
                   n_draws = cut * length(chains)),
       all = (; kept = Tuple(kept), divergent = Tuple(each), n_divergent = sum(each), n_draws = sum(kept)))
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
        direct_draws(args...; kwargs...) = Base.invokelatest(draws_route_directly, args...; kwargs...)
        cold8 = Ref{Any}(nothing)    # the first run's outcome: the existing fit the runs from draws start from
        # a fit's draws and gradients, at most 1,000 of them evenly spaced (the chart takes up to the window's rows)
        function fit_draws(fit)
            D = reduce(hcat, map(r -> r.posterior_position, fit.results))
            GD = reduce(hcat, map(r -> r.posterior_gradient, fit.results))
            keep = unique(round.(Int, range(1, size(D, 2); length = min(size(D, 2), 1000))))
            D[:, keep], GD[:, keep]
        end

        @testset "budget and checkpoint identity precede gradient preparation" begin
            plan0, built0 = toy_model()
            cell = (; location = :m, log_scale = :x_ls, target = 1.0, coupled = true)
            cells = (; x = cell)
            t = Target(built0, plan0; cells)
            P = PreWarmupHMC
            opts = (; chains = 4, memory_limit_bytes = 1)
            @test P.chart_memory(t; opts...) == P.chart_memory(built0, plan0; cells, opts...)
            @test_throws ArgumentError P.online_entries(t; opts...)
            err = refusal(() -> complete(Xoshiro.(1:4), t; adaptation = :chart, memory_limit_bytes = 1))
            @test err isa ArgumentError
            @test occursin("memory_limit_bytes", sprint(showerror, err))
            @test t.density.sampler === t.centres.pullback!.prepared === nothing
            ext = Base.get_extension(P, :PreWarmupHMCWarmupHMCExt)
            centres = P.centre_identity(t)
            saved = (; seeds = (; warmup = 1:4), t.names, t.effects, t.form, t.coupled, centres)
            @test isnothing(ext.resume_checked(saved, t, 4, nothing, nothing))
            different = merge(centres, (; names = reverse(centres.names)))
            @test_throws ArgumentError ext.resume_checked(merge(saved, (; centres = different)), t, 4, nothing, nothing)
            moved = merge(centres, (; cells = zero(centres.cells)))
            @test_throws ArgumentError ext.resume_checked(merge(saved, (; centres = moved)), t, 4, nothing, nothing)
            @test t.density.sampler === nothing
        end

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
            rngs = [Xoshiro(100 + i) for i in 1:n8]
            reference = copy.(rngs)
            events, live = [], String[]
            root = Treebars.initialize_progress!(:state; description = "host")
            function observe(event)
                push!(events, event)
                push!(live, Treebars.render_text(root))
                true    # observing never requests a stop
            end
            out = complete(rngs, t8; adaptation = :chart, init = pool8, progress = root,
                           description = "Schools", on_progress = observe)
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
                ch.status === :stuck && @test ch.stuck_reason in (:not_finite, :outside_chart, :warming, :lagging)
            end
            s, X, looks = direct(reference, t8, pool8; settings = c.settings)
            @test rngs == reference
            @test [e.phase for e in events if e.look === nothing] ==
                  [:first_stage, :building_entries, :starting, :learning, :stream, :results]
            @test occursin("Finding starting points", first(live)) && occursin("Schools", first(live))
            @test occursin("$(c.chart.window) rows", first(live)) && occursin("budget", first(live))
            @test occursin("Building sampling entries", live[2]) && occursin("first stage", live[2])
            @test occursin("Preparing results", last(live))
            @test occursin("last check", live[end - 1]) && occursin("bulk", live[end - 1])
            @test Treebars.is_finished(only(root.children))
            # the window, four lines preparing the target's programs (0.1.60), the first stage, learning, warming, time
            # (0.1.61), the stream and its divergences, the last check, lockstep gradients, ESS and R hat, the results
            # and their gradients
            @test length(only(root.children).children) <= 17
            Treebars.finalize_progress!(root)
            checks = filter(e -> e.look !== nothing, events)
            @test !isempty(checks) && length(checks) == length(looks)
            for (event, (values, warming)) in zip(checks, looks)
                l = event.look
                @test event.phase === :stream && l.n_warming == warming
                @test isequal([l.cut, l.n_counted, l.online_lockstep_gradient_calls, l.ess_bulk, l.ess_tail,
                               l.rhat, l.rhat_all, l.z_agree], values)
            end
            @test events[end - 1].look.cut == c.cut
            # every check's divergences cover its own cut and counted chains; the last check's are the results'
            for (l, d) in ((e.look, e.look.divergences) for e in checks)
                @test d.common.cut == l.cut && length(d.common.chains) == l.n_counted
                @test d.common.n_draws == l.cut * l.n_counted <= d.all.n_draws == sum(d.all.kept)
            end
            d = events[end - 1].look.divergences
            @test collect(d.common.chains) == c.completed_chain_indices
            @test collect(d.common.divergent) == map(r -> r.n_divergent_samples, out.results)
            @test (d.common.n_divergent, d.common.n_draws) == (c.n_divergent_samples, c.n_samples)
            @test collect(d.all.kept) == map(ch -> ch.kept_draws, c.chains)
            row = last(looks)[1]
            @test findall(s.counted) == c.completed_chain_indices && s.cut == c.cut
            @test c.online_lockstep_gradient_calls == Int(row[3])    # as the look that ended the run counted them
            @test all(r -> r.posterior_position == reduce(hcat, X[r.chain_index][1:s.cut]), out.results)
            @test c.seeds.first_stage == [Int64(rand(Xoshiro(100 + i), UInt32)) for i in 1:n8]
            @test c.chart.source === :learned && c.chart.draws === nothing
            cold8[] = out
        end

        @testset "eight schools from a fit's draws: the chart fitted from them, only the step sizes adapted" begin
            cold = cold8[].completion
            D, GD = fit_draws(cold8[])
            phases = Symbol[]
            out = complete([Xoshiro(100 + i) for i in 1:n8], t8; adaptation = :chart, draws = (; D, GD),
                           on_progress = e -> e.look === nothing && push!(phases, e.phase))
            @test phases == [:preparing_draws, :building_entries, :starting, :stream, :results]
            c = out.completion
            @test c.adaptation === :chart && c.quorum_met && c.stop_reason in (:all_completed, :evidence)
            @test c.ess_bulk >= c.settings.ess && c.ess_tail >= c.settings.ess && c.rhat < c.settings.rhat
            # the chart is the one fitted from the draws, held by the starts and never re-learned
            @test c.chart.source === :draws && c.chart.learned
            @test c.warmup.learning.status === :draws && c.warmup.learning.transitions == 0
            @test c.chart.draws.n_draws == c.chart.draws.used == size(D, 2)
            @test c.chart.control == c.chart.draws.control && c.chart.control[1] != 0
            @test length(c.chart.draws.numbers) == 7
            m = c.chart.draws
            @test m.metric === :diagonal && m.metric_usable == m.metric_applied == d8
            @test all(m.metric_valid) && all(>(0), m.frame_sd) && all(isfinite, m.inverse_mass)
            # no first stage; the warm-up seeds are a cold call's with the same RNGs
            @test c.first_stage === nothing && c.seeds.first_stage === nothing && c.seeds.warmup == cold.seeds.warmup
            # the caller's gradients cost the route nothing; the starts' evaluations are the online run's
            @test c.initialization_gradient_calls == 0 && all(ch -> ch.initialization_gradient_calls == 0, c.chains)
            @test c.lockstep_gradient_calls == c.online_lockstep_gradient_calls + c.result_gradient_calls
            for r in out.results
                @test propertynames(r) == CHART_RESULT_FIELDS && size(r.posterior_position) == (d8, c.cut)
            end
            s0, s, X, rows, _ = direct_draws([Xoshiro(100 + i) for i in 1:n8], t8, D, GD; settings = c.settings)
            @test c.checks == expected_checks(rows, c.settings)
            @test 1 <= c.checks.first_ess <= c.checks.n
            @test Int(s0.phase) == 2 && s0.control == c.chart.control
            @test s0.inverse_mass == s.inverse_mass == m.inverse_mass && s.metric_applied == d8
            @test findall(s.counted) == c.completed_chain_indices && s.cut == c.cut
            @test all(r -> r.posterior_position == reduce(hcat, X[r.chain_index][1:s.cut]), out.results)
            # without `GD` the route evaluates the target's gradients at the draws, one a draw: the same run
            out2 = complete([Xoshiro(100 + i) for i in 1:n8], t8; adaptation = :chart, draws = (; D))
            @test out2.completion.initialization_gradient_calls == size(D, 2)
            @test out2.completion.lockstep_gradient_calls == size(D, 2) + c.lockstep_gradient_calls
            @test out2.completion.chart.control == c.chart.control
            @test out2.completion.checks == c.checks
            @test map(r -> r.posterior_position, out2.results) == map(r -> r.posterior_position, out.results)
        end

        @testset "a forced final check is included even when it reads the same draws" begin
            D, GD = fit_draws(cold8[])
            settings = PreWarmupHMC.default_settings(t8; chains = n8)
            rngs = [Xoshiro(100 + i) for i in 1:n8]
            _, s, X, rows, calls = direct_draws(copy.(rngs), t8, D, GD; settings, stop_after_check = true)
            @test s.stopped && length(rows) == 2 && isequal(first(rows), last(rows))
            polls = Ref(0)
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, draws = (; D, GD), settings,
                                       stop_requested = () -> (polls[] += 1) == calls))
            @test e isa WarmupHMC.CompletionQuorumError
            c = e.outcome.completion
            @test c.stop_reason === :stopped && !c.quorum_met && c.checks == expected_checks(rows, settings)
            @test c.n_samples > 0 && c.cut == s.cut
            @test c.chart.draws.metric_applied == d8 && c.chart.draws.inverse_mass == s.inverse_mass
            @test c.initialization_gradient_calls == 0 && c.lockstep_gradient_calls ==
                  c.online_lockstep_gradient_calls + c.result_gradient_calls
            # Explicit unit replay and an immediate timeout: no searches or transitions.
            stopped = refusal(() -> complete(copy.(rngs), t8; adaptation = :chart,
                              draws = (; D, GD, metric = :unit), settings, stop_requested = () -> true))
            @test stopped isa WarmupHMC.CompletionQuorumError
            unit = stopped.outcome.completion
            @test unit.stop_reason === :stopped && unit.chart.source === :draws
            @test unit.chart.draws.metric === :unit && unit.chart.draws.metric_applied == 0
            @test unit.chart.draws.inverse_mass == ones(d8) && unit.chart.draws.frame_sd === nothing
            @test unit.lockstep_gradient_calls == n8 && unit.result_gradient_calls == 0
            @test all(r -> r.posterior_position == reduce(hcat, X[r.chain_index][1:s.cut]), e.outcome.results)
        end

        @testset "chains in groups on Julia's threads: the same outcome as all chains in one call" begin
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            # as many groups as threads and no more than the chains, each of at most the largest group's size
            @test ext.chain_groups(25, 16) == [i:min(i + 1, 25) for i in 1:2:25]
            @test ext.chain_groups(8, 3) == [1:3, 4:6, 7:8] && ext.chain_groups(8, 4) == [1:2, 3:4, 5:6, 7:8]
            @test ext.chain_groups(8, 1) == [1:8] && ext.chain_groups(4, 32) == [1:1, 2:2, 3:3, 4:4]
            settings = PreWarmupHMC.default_settings(t8; chains = n8)
            family = PreWarmupHMC.default_family(t8)
            # The route on `threads` of Julia's threads (`run_chart`'s own argument, `Threads.nthreads()` from
            # `completion_warmup_mcmc`): on one thread of Julia the groups' tasks run one after another, on more at once.
            # Returns its outcome (a quorum error's too), the events its observer saw, how often it asked whether to stop
            # (once a call of the entries) and how often by the call in which learning ended.
            function route(threads; stop_after = typemax(Int), kwargs...)
                events, polls, learned_at = [], Ref(0), Ref(0)
                stop = () -> (polls[] += 1) > stop_after
                function observe(event)
                    push!(events, event)
                    event.phase === :stream && event.look === nothing && (learned_at[] = polls[])
                    true
                end
                p = ext.ChartProgress(nothing, observe)
                out = try
                    Base.invokelatest(ext.run_chart, p, [Xoshiro(300 + i) for i in 1:n8], t8, threads;
                                      settings, family, stop_requested = stop, kwargs...)
                catch e
                    e isa WarmupHMC.CompletionQuorumError || rethrow()
                    e.outcome
                end
                out, events, polls[], learned_at[]
            end
            # Only elapsed time, groups and the associated memory budget and estimate can differ.
            function same((a, events_a), (b, events_b), _...)
                ca, cb = a.completion, b.completion
                @test propertynames(ca) == propertynames(cb)
                for k in propertynames(ca)
                    if k === :chart
                        ma, mb = ca.chart.memory, cb.chart.memory
                        @test ma.rows == ca.chart.window == cb.chart.window == mb.rows
                        @test ma.estimated_bytes < mb.estimated_bytes
                        @test isequal(merge(ca.chart, (; memory = nothing)), merge(cb.chart, (; memory = nothing)))
                    elseif k === :time
                        # where the time went: the seconds differ, the calls of each kind do not
                        @test map(x -> x.calls, ca.time) == map(x -> x.calls, cb.time)
                    elseif k ∉ (:elapsed_seconds, :groups)
                        @test (k, isequal(getproperty(ca, k), getproperty(cb, k))) == (k, true)
                    end
                end
                @test isequal(a.results, b.results)
                @test isequal(events_a, events_b)
            end
            one = route(1; init = pool8)
            @test one[1].completion.groups == [collect(1:n8)] && one[1].completion.quorum_met
            for threads in (2, 3, n8)
                many = route(threads; init = pool8)
                @test many[1].completion.groups == collect.(ext.chain_groups(n8, threads))
                same(one, many)
            end
            # a stop at the first call (it prepares nothing: no step-size search), one in learning, one early in the
            # stream and one halfway (no stretch runs in the call that stops; the last can end on the evidence of its
            # final look), and starts from draws
            calls_in_all, calls_in_learning = one[3], one[4]
            @test 2 < calls_in_learning < calls_in_all
            halfway = (calls_in_learning + calls_in_all) ÷ 2
            for stop_after in (0, calls_in_learning ÷ 2, calls_in_learning + 1, halfway)
                stopped = route(1; init = pool8, stop_after)
                stop_after > calls_in_learning + 1 ||
                    @test (stop_after, stopped[1].completion.stop_reason) == (stop_after, :stopped)
                # the stream began in the call in which learning ended
                @test (stop_after, any(e -> e.phase === :stream, stopped[2])) == (stop_after, stop_after >= calls_in_learning)
                same(stopped, route(3; init = pool8, stop_after))
            end
            D, GD = fit_draws(one[1])
            same(route(1; draws = (; D, GD)), route(3; draws = (; D, GD)))
            # a stop at the first call from draws starts no stream: the start's gradients only, no look
            for draws in ((; D, GD), (; D, GD, metric = :unit))
                stopped = route(1; draws, stop_after = 0)
                @test stopped[1].completion.stop_reason === :stopped && stopped[1].completion.result_gradient_calls == 0
                same(stopped, route(3; draws, stop_after = 0))
            end
            # the route's gradients at the draws, evaluated on the targets' tasks when the caller gives none
            same(route(1; draws = (; D)), route(3; draws = (; D)))
            # a run saved with `checkpoint_dir` and resumed on other threads draws what one unstopped run draws: from
            # the start's save (a stop at the first call, so the resume prepares it) and from one early in the stream,
            # each way round
            for stop_after in (0, calls_in_learning + 1), (before, after) in ((1, 3), (3, 1))
                dir = mktempdir()
                stopped = route(before; init = pool8, stop_after, checkpoint_dir = dir)[1]
                @test (stop_after, before, stopped.completion.stop_reason) == (stop_after, before, :stopped)
                resumed = route(after; checkpoint_dir = dir, resume = true, settings = nothing, family = nothing)[1]
                @test resumed.completion.checkpoint.resumed
                @test (stop_after, before, isequal(resumed.results, one[1].results),
                       isequal(resumed.completion.checks, one[1].completion.checks)) == (stop_after, before, true, true)
            end
            # `completion_warmup_mcmc` takes Julia's threads; with more than one, the groups run at once
            if Threads.nthreads() > 1
                rngs = [Xoshiro(300 + i) for i in 1:n8]
                out = complete(rngs, t8; adaptation = :chart, init = pool8, settings, family)
                @test out.completion.groups == collect.(ext.chain_groups(n8, Threads.nthreads()))
                @test isequal(out.results, one[1].results) && isequal(out.completion.checks, one[1].completion.checks)
            else
                @test_skip Threads.nthreads() > 1
            end
        end

        @testset "only fresh checks meeting both ESS targets count towards an R-hat wait" begin
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            settings = PreWarmupHMC.default_settings(t8; chains = 4, ess = 40.0, rhat = 1.05)
            function check(prev, bulk, tail, rhat, rhat_all = NaN; finished = false, stopped = false)
                row = [50.0, 3, 500, bulk, tail, rhat, rhat_all, NaN]
                r = (; look_row = row, progress = min(1.0, min(bulk, tail) / settings.ess), finished)
                ext.record_check(prev, (; rhat, stopped), r, settings)
            end
            @test check(ext.NO_CHECKS, 45, 50, 1.01, 1.03; finished = true) ==
                  (; n = 1, first_ess = 1, waiting_for_rhat = 0, waiting_for_rhat_all = 0)
            start = check(ext.NO_CHECKS, 40, 39, 1.06)
            @test start == (; n = 1, first_ess = nothing, waiting_for_rhat = 0, waiting_for_rhat_all = 0)
            met = check(start, 40, 40, 1.05)  # ESS is inclusive, R-hat is strict
            @test met == (; n = 2, first_ess = 2, waiting_for_rhat = 1, waiting_for_rhat_all = 0)
            @test ext.record_check(met, (; rhat = 1.05), (; look_row = fill(NaN, 8), progress = 1.0), settings) == met
            fell = check(met, 39, 50, 1.07)
            lagging = check(fell, 45, 50, 1.01, 1.05)
            @test lagging == (; n = 4, first_ess = 2, waiting_for_rhat = 1, waiting_for_rhat_all = 1)
            @test check(lagging, 45, 50, 1.01, 1.03; finished = true) == merge(lagging, (; n = 5))
            @test check(lagging, 45, 50, 1.01; finished = true, stopped = true).waiting_for_rhat_all == 2
            @test check(lagging, 45, 50, NaN).waiting_for_rhat == 2
        end

        @testset "the draws' gradients: the caller's cost no evaluation; missing ones, one a draw" begin
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            calls = Ref(0)
            counted = Target(t8.names, t8.effects, t8.form, (g, x) -> (calls[] += 1; t8.density(g, x)), t8.prior,
                             t8.pullback; coupled = t8.coupled)
            D = randn(Xoshiro(7), d8, 5)
            GD = fill(NaN, d8, 5)               # supplied values are kept as given, nonfinite ones included
            GD[:, 2] .= 1.0
            G, cost = Base.invokelatest(ext.carried_gradients, [counted], (; D, GD))
            @test calls[] == 0 && cost == 0 && isequal(G, GD)
            G, cost = Base.invokelatest(ext.carried_gradients, [counted], (; D, GD = nothing))
            @test calls[] == size(D, 2) && cost == size(D, 2)
            @test isequal(G, Base.invokelatest(ext.draw_gradients, [t8], D)) && all(isfinite, G)
            # on the tasks of several replicates, the same gradients
            @test isequal(G, Base.invokelatest(ext.draw_gradients, PreWarmupHMC.replicates(t8, 3), D))
        end

        @testset "draws that give no chart: the chains start cold from them, and the completion says so" begin
            D, _ = fit_draws(cold8[])
            draws = (; D, GD = fill(NaN, size(D)), log_step = 0.0)    # no draw has a finite gradient
            phases = Symbol[]
            out = @test_logs (:warn, r":cold_fallback") match_mode = :any complete(
                [Xoshiro(300 + i) for i in 1:n8], t8; adaptation = :chart, draws,
                on_progress = e -> e.look === nothing && push!(phases, e.phase))
            @test phases == [:preparing_draws, :building_entries, :starting, :learning, :stream, :results]
            c = out.completion
            @test c.chart.source === :cold_fallback && c.chart.draws.used == 0 && c.chart.draws.control[1] == 0
            @test c.chart.draws.metric_applied == c.chart.draws.metric_usable == 0
            @test c.chart.draws.inverse_mass == ones(d8) && !any(c.chart.draws.metric_valid)
            @test c.quorum_met && c.chart.learned            # the warm-up learned a chart from the draws' starts
            @test c.first_stage === nothing && c.initialization_gradient_calls == 0
        end

        # Two outcomes of one run: the same draws, checks, counts and chart, whatever calls the run was cut into. Only the
        # time and the checkpoint's own numbers may differ.
        function same_run(a, b)
            ca, cb = a.completion, b.completion
            @test map(r -> r.chain_index, a.results) == map(r -> r.chain_index, b.results)
            for (ra, rb) in zip(a.results, b.results)
                @test ra.posterior_position == rb.posterior_position && ra.posterior_gradient == rb.posterior_gradient
                @test ra.posterior_log_density == rb.posterior_log_density && ra.ess == rb.ess
                @test ra.stepsize == rb.stepsize && ra.n_divergent_samples == rb.n_divergent_samples
                @test ra.sampling_evaluation_counter == rb.sampling_evaluation_counter
            end
            for k in (:stop_reason, :cut, :checks, :warmup, :ess_bulk, :ess_tail, :rhat, :rhat_all, :n_samples, :n_divergent_samples,
                      :kstride, :stored_cut, :stored_cut_all, :cut_all, :criteria, :evidence_met, :validation,
                      :lockstep_gradient_calls, :initialization_gradient_calls, :online_lockstep_gradient_calls,
                      :result_gradient_calls, :sampling_gradient_calls, :retained_sampling_gradient_calls,
                      :completed_chain_indices, :chains, :seeds, :first_stage, :settings)
                @test isequal(ca[k], cb[k])
            end
            @test ca.chart.control == cb.chart.control && ca.chart.next_control == cb.chart.next_control
            @test ca.chart.source === cb.chart.source && isequal(ca.chart.draws, cb.chart.draws)
        end
        # An observer and a stop request that stop a run at the call after its `k`-th fresh check.
        function stopping_after_checks(k; phases = Symbol[])
            looks = Ref(0)
            (; on_progress = event -> (event.look === nothing ? push!(phases, event.phase) : (looks[] += 1)),
             stop_requested = () -> looks[] >= k)
        end
        lists_checkpoint(dir) = readdir(dir) == ["cp_latest.jls"]

        @testset "complete prefixes, including a lagging chain" begin
            driver = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
            settings = (; ess = 100.0, rhat = 1.01)
            rng = Xoshiro(1234)
            X = [[randn(rng, 3) for _ in 1:1024] for _ in 1:4]
            full(X, limits = settings) = driver.chart_evidence(ext, X, length.(X), 2, limits)
            clean = full(X)
            @test clean.evidence_met && clean.stored_cut == clean.stored_cut_all == 512
            row = [1024.0, 4, 0, clean.ess_bulk, clean.ess_tail, clean.rhat, clean.rhat_all, NaN]
            unit = driver.chart_evidence(ext, X, length.(X), 1, settings; row)
            @test unit.evidence_met && unit.stored_cut == unit.stored_cut_all == 1024
            @test unit.criteria == clean.criteria
            early = driver.chart_evidence(ext, X, zeros(Int, 4), 1, settings; row = fill(NaN, 8))
            @test !early.evidence_met && early.stored_cut == early.cut_all == 0
            @test all(isnothing, early.criteria) && isnan(early.ess_bulk)
            @test full(X, (; settings.ess, rhat = clean.rhat)).criteria.rhat === false
            @test full(X, (; ess = min(clean.ess_bulk, clean.ess_tail), settings.rhat)).evidence_met
            @test ext.online_ess_tests(100, 99, 1.0, 100, 1.01) == (true, false, true)
            @test ext.online_ess_tests(99, 100, 1.01, 100, 1.01) == (false, true, false)
            for lagging in (false, true)
                Y = deepcopy(X)
                lagging && resize!(Y[4], 384)
                chain = lagging ? 4 : 1
                for i in 2:2:length(Y[chain])
                    Y[chain][i][1] += 2
                end
                stored = [x[1:2:end] for x in Y]
                @test driver.chart_evidence(ext, stored, length.(stored), 1, settings).evidence_met
                bad = full(Y)
                @test !bad.evidence_met && bad.stored_cut == 512
                if lagging
                    @test bad.cut_all == 384 && bad.stored_cut_all == 192
                    @test bad.criteria.rhat && !bad.criteria.rhat_all && bad.rhat_all >= settings.rhat
                else
                    @test !bad.criteria.ess_bulk && !bad.criteria.ess_tail && !bad.criteria.rhat
                    @test isnan(bad.rhat_all) && bad.criteria.rhat_all === nothing
                end
                Y[chain][2][3] = NaN
                invalid = full(Y)
                @test !invalid.evidence_met
                @test lagging ? invalid.criteria.finite_all === false : invalid.criteria.finite === false
            end
        end

        @testset "a thinned screen can finish, continue, stop and resume at the same barrier" begin
            driver = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
            settings = PreWarmupHMC.default_settings(t8; chains = n8, ess = 40.0, rhat = 1.1, capacity = 128, look = 256)
            function sample(dir, threads; resume = true, observe = nothing, kwargs...)
                p = driver.ChartProgress(nothing, observe)
                Base.invokelatest(driver.run_chart, p, [Xoshiro(100 + i) for i in 1:n8], t8, threads;
                                  settings, init = pool8, checkpoint_dir = dir, resume, kwargs...)
            end
            path(dir) = joinpath(dir, driver.CHECKPOINT)
            good = mktempdir()
            guard = stopping_after_checks(20)
            ref = sample(good, 1; resume = false, guard.stop_requested, observe = guard.on_progress)
            c = ref.completion
            @test c.quorum_met && c.evidence_met && c.kstride > 1 && c.stored_cut == cld(c.cut, c.kstride)
            @test c.criteria.rhat_all && c.rhat_all < settings.rhat
            P = reduce(hcat, map(r -> r.posterior_position, ref.results))
            @test ReactiveKernelMethods.worst_ess_rhat(P, fill(true, length(ref.results)), c.cut) ==
                  (c.ess_bulk, c.ess_tail, c.rhat, true)
            same_run(sample(good, 2), ref)

            # Interrupt immediately before committing the passing look. Resume on other threads.
            dir, crash = mktempdir(), ErrorException("before confirmation")
            interrupt(event) = event.look === nothing || !(event.look.rhat_all < settings.rhat) || throw(crash)
            @test refusal(() -> sample(dir, 2; resume = false, checkpoint_interval = 1e-9, observe = interrupt)) === crash
            before = driver.deserialize(path(dir))
            @test !before.finished && before.state.kstride > 1
            same_run(sample(dir, 2), ref)

            # Shift intervening draws of alternating chains apart. Every stored point and future step stays
            # identical. The driver must reject the first passing screen and take another stretch if allowed.
            function shift!(saved)
                for chain in eachindex(saved.X), i in 2:2:length(saved.X[chain])
                    saved.X[chain][i][1] += isodd(chain) ? 100 : -100
                end
                saved
            end
            shift!(before)
            function partial(dir, threads, calls)
                polls = Ref(0)
                err = refusal(() -> sample(dir, threads; stop_requested = () -> (polls[] += 1) > calls))
                @test err isa WarmupHMC.CompletionQuorumError
                @test err.outcome.completion.stop_reason === :stopped && !err.outcome.completion.evidence_met
                err.outcome
            end
            other = mktempdir()
            driver.atomic_serialize(path(dir), before)
            driver.atomic_serialize(path(other), before)
            first_stop = partial(dir, 1, 1).completion
            @test first_stop.validation.rejected == 1 && !first_stop.criteria.rhat
            saved = driver.deserialize(path(dir))
            @test !saved.finished && saved.state.phase == 3 && saved.validation.next_at > sum(saved.state.kept)
            longer = partial(dir, 2, 1)
            @test longer.completion.online_lockstep_gradient_calls > first_stop.online_lockstep_gradient_calls
            same_run(longer, partial(other, 1, 2))

            # Earlier finished saves have only the screen. They have no resumable pre-finish state.
            legacy = Base.structdiff(driver.deserialize(path(good)), (; evidence = nothing, validation = nothing))
            driver.atomic_serialize(path(good), shift!(legacy))
            e = refusal(() -> sample(good, 1))
            @test e isa WarmupHMC.CompletionQuorumError && e.outcome.completion.stop_reason === :diagnostics_unmet
        end

        @testset "checkpoint_dir: a stopped run resumed from its save draws what one unstopped run draws" begin
            ref = cold8[]
            fresh(i0 = 100) = [Xoshiro(i0 + i) for i in 1:n8]
            # Stopped while it learns, at its first call: only the start was saved. The resume reads no RNG.
            dir = mktempdir()
            e = refusal(() -> complete(fresh(), t8; adaptation = :chart, init = pool8, checkpoint_dir = dir,
                                       stop_requested = () -> true))
            @test e isa WarmupHMC.CompletionQuorumError && e.outcome.completion.stop_reason === :stopped
            early = e.outcome.completion.warmup
            @test early.stage === early.learning.status === :learning && early.learning.transitions == 0
            @test early.pool === nothing && all(ch -> ch.participating === nothing, early.chains)
            # A resume must refuse a smaller budget before rebuilding the
            # entries, preserving the original state and all RNGs.
            mem = e.outcome.completion.chart.memory
            check_rngs = fresh()
            fail = refusal(() -> complete(check_rngs, t8; adaptation = :chart, checkpoint_dir = dir,
                                           resume = true, memory_limit_bytes = mem.estimated_bytes - 1))
            @test fail isa ArgumentError && occursin("memory_limit_bytes", fail.msg)
            @test check_rngs == fresh()
            cp = e.outcome.completion.checkpoint
            @test cp.dir == dir && !cp.resumed && cp.saves == 1 && cp.elapsed_before == 0 && lists_checkpoint(dir)
            tstop = e.outcome.completion.time
            driver = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            @test keys(tstop) == driver.TIME_KINDS && all(x -> x.seconds >= 0, tstop)
            @test map(k -> tstop[k].calls, (:target, :first_stage, :entries, :start, :first_step, :rounds,
                                            :segment_ends, :stream, :saves)) == (1, 1, 1, 1, 1, 0, 0, 0, 1)
            # the save holds the account up to it: the start, before the stopped call
            @test driver.deserialize(joinpath(dir, driver.CHECKPOINT)).time.first_step.calls == 0
            phases, other = Symbol[], fresh(900)
            out = complete(other, t8; adaptation = :chart, checkpoint_dir = dir, resume = true,
                           on_progress = event -> event.look === nothing && push!(phases, event.phase))
            @test other == fresh(900)
            @test phases == [:building_entries, :starting, :learning, :stream, :results]
            same_run(out, ref)
            # saved at the end of learning and at the end
            @test out.completion.checkpoint.resumed && out.completion.checkpoint.saves == 2
            @test out.completion.elapsed_seconds > out.completion.checkpoint.elapsed_before > 0
            # the account goes on from the save: one first stage and start; the target's preparation, the entries and
            # a first step call a process
            tres, segments = out.completion.time, out.completion.warmup.learning.segments
            @test (tres.first_stage.calls, tres.start.calls) == (1, 1)
            @test (tres.target.calls, tres.entries.calls, tres.first_step.calls) == (2, 2, 1)
            @test segments - 1 <= tres.segment_ends.calls <= segments && tres.stream.calls > 0
            # a save's own time enters the account once it is written, so the start's save is not in its own payload
            @test tres.saves.calls == 2

            # A save after every call leaves the run as it is: the start, one after each call but the last, and the
            # end. The run's calls: `L` up to the one in which learning ends, `N` in all.
            polls, stream_at = Ref(0), Ref(0)
            outp = complete(fresh(), t8; adaptation = :chart, init = pool8, checkpoint_dir = mktempdir(),
                            checkpoint_interval = 1e-9, stop_requested = () -> (polls[] += 1; false),
                            on_progress = event -> (event.phase === :stream && stream_at[] == 0 &&
                                                    (stream_at[] = polls[]); nothing))
            same_run(outp, ref)
            N, L = polls[], stream_at[]
            @test 0 < L && N - L >= 3 && outp.completion.checkpoint.saves == N + 1
            # every call of the entries is timed once, by kind: the calls up to the end of learning as learning's
            tp = outp.completion.time
            @test tp.first_step.calls + tp.rounds.calls + tp.segment_ends.calls == L
            # a thinned screen's finishing call is not polled
            @test N - L <= tp.stream.calls <= N - L + 1 && tp.saves.calls == N + 1

            # Interrupt twice, each time just after an unsuccessful routine check. A stop between checks
            # can pass on a new prefix and finish the run. Here the forced look reads the same draws.
            dir2 = mktempdir()
            e1 = refusal(() -> complete(fresh(), t8; adaptation = :chart, init = pool8, checkpoint_dir = dir2,
                                        stopping_after_checks(1)...))
            @test e1 isa WarmupHMC.CompletionQuorumError && e1.outcome.completion.stop_reason === :stopped
            @test e1.outcome.completion.checkpoint.saves == 3
            phases = Symbol[]
            e2 = refusal(() -> complete(fresh(900), t8; adaptation = :chart, checkpoint_dir = dir2, resume = true,
                                        stopping_after_checks(1; phases)...))
            @test e2 isa WarmupHMC.CompletionQuorumError && e2.outcome.completion.stop_reason === :stopped
            @test e2.outcome.completion.checkpoint.resumed && e2.outcome.completion.checkpoint.saves == 1
            @test 0 < e1.outcome.completion.cut < e2.outcome.completion.cut < ref.completion.cut
            @test phases == [:building_entries, :starting, :stream, :results]
            out2 = complete(fresh(900), t8; adaptation = :chart, checkpoint_dir = dir2, resume = true)
            same_run(out2, ref)
            @test out2.completion.checkpoint.saves == 1               # only the end

            # A host that dies (here its observer throws at the second check) leaves the save before that call,
            # and the resume replays it.
            dir3, looks, crash = mktempdir(), Ref(0), ErrorException("host died")
            e3 = refusal(() -> complete(fresh(), t8; adaptation = :chart, init = pool8, checkpoint_dir = dir3,
                                        checkpoint_interval = 1e-9,
                                        on_progress = event -> event.look === nothing || (looks[] += 1) < 2 ||
                                                               throw(crash)))
            @test e3 === crash && lists_checkpoint(dir3)          # no partial file is left beside the save
            out3 = complete(fresh(900), t8; adaptation = :chart, checkpoint_dir = dir3, resume = true)
            same_run(out3, ref)

            # A finished run's save returns its outcome without a step; the call's own keywords still apply.
            phases = Symbol[]
            again = complete(fresh(900), t8; adaptation = :chart, checkpoint_dir = dir3, resume = true,
                             on_progress = event -> event.look === nothing && push!(phases, event.phase))
            @test phases == [:starting, :results] && again.completion.checkpoint.saves == 0
            same_run(again, ref)
            k = length(ref.results)
            @test refusal(() -> complete(fresh(900), t8; adaptation = :chart, checkpoint_dir = dir3, resume = true,
                                         min_completed = k)) === nothing
            if k < n8
                e4 = refusal(() -> complete(fresh(900), t8; adaptation = :chart, checkpoint_dir = dir3,
                                            resume = true, min_completed = k + 1))
                @test e4 isa WarmupHMC.CompletionQuorumError && e4.outcome.completion.stop_reason === :quorum_unmet
            end

            # A start from draws, stopped after a check and resumed.
            D, GD = fit_draws(cold8[])
            # Saved draws all fit in this shorter window. A larger budget on
            # resume must still use the original window and reproduce the run.
            dir4 = mktempdir()
            sized = PreWarmupHMC.chart_memory(t8; chains = n8, groups = Threads.nthreads() > 1)
            rows = max(size(D, 2), sized.minimum_rows)
            budget = sized.fixed_bytes + rows * sized.bytes_per_row
            refd = complete(fresh(), t8; adaptation = :chart, draws = (; D, GD), memory_limit_bytes = budget)
            e5 = refusal(() -> complete(fresh(), t8; adaptation = :chart, draws = (; D, GD), checkpoint_dir = dir4,
                                        memory_limit_bytes = budget, stopping_after_checks(1)...))
            @test e5 isa WarmupHMC.CompletionQuorumError && e5.outcome.completion.checkpoint.saves == 2
            outd = complete(fresh(900), t8; adaptation = :chart, checkpoint_dir = dir4, resume = true)
            @test outd.completion.chart.window == e5.outcome.completion.chart.window == rows
            same_run(outd, refd)
            @test outd.completion.chart.source === :draws && outd.completion.first_stage === nothing

            # `overwrite` deletes the directory's checkpoints once the fresh run has started, not when its start is
            # refused; the fresh run reads its RNGs.
            touch(joinpath(dir3, "cp_window_1.jls"))
            @test refusal(() -> complete(fresh(), t8; adaptation = :chart, checkpoint_dir = dir3,
                                         overwrite = true)) isa ArgumentError     # no `init`
            @test readdir(dir3) == ["cp_latest.jls", "cp_window_1.jls"]
            rngs = fresh()
            outo = complete(rngs, t8; adaptation = :chart, init = pool8, checkpoint_dir = dir3, overwrite = true)
            same_run(outo, ref)
            @test !outo.completion.checkpoint.resumed && rngs != fresh() && lists_checkpoint(dir3)
        end

        @testset "checkpoint_dir: a smaller automatic budget does not refuse a resume" begin
            # The automatic budget is half of what a job's allowance leaves above the process's peak memory, and that
            # peak only rises, also while a call compiles before it is sized. So the first call gets its budget in bytes,
            # and only the resumes read an automatic one. Each call here stops at its first step, so the save stays the
            # run's start.
            grouped = Threads.nthreads() > 1
            leaving(f, bytes) = withenv(f, "KB_COMPUTE_MEMORY_GIB" => string((Sys.maxrss() + bytes) / 2.0^30))
            stopped(; kw...) = refusal(() -> complete([Xoshiro(100 + i) for i in 1:n8], t8; adaptation = :chart,
                                                      stop_requested = () -> true, kw...))
            sized = PreWarmupHMC.chart_memory(t8; chains = n8, groups = grouped)
            short = sized.fixed_bytes + div(15 * sized.requested, 16) * sized.bytes_per_row
            dir = mktempdir()
            e = stopped(; init = pool8, checkpoint_dir = dir, memory_limit_bytes = short)
            @test e isa WarmupHMC.CompletionQuorumError
            first = e.outcome.completion.chart
            @test sized.minimum_rows <= first.window < sized.requested      # shortened to fit
            need = first.memory.estimated_bytes
            refused() = !PreWarmupHMC.chart_memory(t8; chains = n8, groups = grouped, rows = first.window).fits
            for (left, warns) in ((0, true), (div(9 * need, 5), false))
                @test leaving(refused, left)                                # the automatic budget is too small
                logs, e = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
                    leaving(() -> stopped(; checkpoint_dir = dir, resume = true), left)
                end
                @test e isa WarmupHMC.CompletionQuorumError && e.outcome.completion.checkpoint.resumed
                again = e.outcome.completion.chart
                @test again.window == first.window && again.memory.fits
                @test any(l -> occursin("look available", l.message), logs) == warns
            end
            # The caller's own limit still refuses.
            e = stopped(; checkpoint_dir = dir, resume = true, memory_limit_bytes = need - 1)
            @test e isa ArgumentError && occursin("memory_limit_bytes", e.msg)
        end

        @testset "checkpoint_dir: WarmupHMC's directory rules, and a resume of another run is refused" begin
            fresh() = [Xoshiro(100 + i) for i in 1:n8]
            dir = mktempdir()
            done = complete(fresh(), t8; adaptation = :chart, init = pool8, checkpoint_dir = dir,
                            settings = PreWarmupHMC.default_settings(t8; chains = n8, ess = 40.0, rhat = 1.05))
            @test done.completion.checkpoint.saves >= 2 && lists_checkpoint(dir)
            shifted = Target(t8.names, t8.effects, t8.form, (g, x) -> t8.density(g, x) + 1.0, t8.prior, t8.pullback;
                             coupled = t8.coupled)
            foreign = mktempdir()     # a save of another sampler, as WarmupHMC's adaptive payload starts
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            Base.invokelatest(ext.atomic_serialize, joinpath(foreign, "cp_latest.jls"), (; schema_version = 6))
            older = mktempdir()     # this run's save as an older schema says it, as 0.1.47 wrote it (schema 1)
            saved = Base.invokelatest(ext.deserialize, joinpath(dir, "cp_latest.jls"))
            Base.invokelatest(ext.atomic_serialize, joinpath(older, "cp_latest.jls"),
                              merge(saved, (; schema = 2)))
            # an unfinished run's save as ReactiveKernelMethods 0.1.90 wrote it, whose tree has two vectors more, and one of
            # a layout with the same height and other names. A finished run's trees are never read.
            method_ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
            taller = vcat(saved.state.Ttree, zeros(2length(t8.names), n8))
            other_trees(; kw...) = (at = mktempdir(); Base.invokelatest(ext.atomic_serialize, joinpath(at, "cp_latest.jls"),
                                                                        merge(saved, (; kw...))); at)
            @test saved.tree_slots == method_ext.TREE_SLOTS
            before_74 = Base.structdiff(saved, NamedTuple{(:tree_slots,)})
            tall = mktempdir()
            Base.invokelatest(ext.atomic_serialize, joinpath(tall, "cp_latest.jls"),
                              merge(before_74, (; state = merge(saved.state, (; Ttree = taller)), finished = false)))
            renamed = other_trees(; tree_slots = reverse(saved.tree_slots), finished = false)
            # one with a number fewer, as ReactiveKernelMethods 0.1.98 has against 0.1.99, with its names and without
            kept_rows = setdiff(axes(saved.state.Ttree, 1), method_ext.TREE_N_SMALL)
            shorter = (; state = merge(saved.state, (; Ttree = saved.state.Ttree[kept_rows, :])), finished = false)
            short = other_trees(; shorter..., tree_slots = filter(!=(last(method_ext.TREE_SMALL)), saved.tree_slots))
            short_unnamed = other_trees(; shorter..., tree_slots = nothing)
            @test refusal(() -> complete(fresh(), t8; adaptation = :chart, resume = true,
                                         checkpoint_dir = other_trees(; tree_slots = ()))) === nothing
            rngs = fresh()
            for (target, kw, needle) in (
                    (t8, (; checkpoint_dir = dir), "`resume = true`"),               # a run is there: say what to do
                    (t8, (; checkpoint_dir = mktempdir(), resume = true), "holds no checkpoint"),
                    (t8, (; checkpoint_dir = dir, resume = true, overwrite = true), "exclude each other"),
                    (t8, (; resume = true), "need `checkpoint_dir`"),
                    (t8, (; overwrite = true), "need `checkpoint_dir`"),
                    (t8, (; checkpoint_interval = 60), "needs `checkpoint_dir`"),
                    (t8, (; checkpoint_dir = mktempdir(), checkpoint_interval = 0), "positive finite"),
                    (t8, (; checkpoint_dir = dir, resume = true, settings = PreWarmupHMC.default_settings(t8; chains = n8)),
                     "`settings` differ"),
                    (t8, (; checkpoint_dir = dir, resume = true, family = PreWarmupHMC.FewChartFamily(2)), "`family` differs"),
                    (shifted, (; checkpoint_dir = dir, resume = true), "another model or other data"),
                    (t8, (; checkpoint_dir = foreign, resume = true), "not written by the chart route"),
                    (t8, (; checkpoint_dir = tall, resume = true), "another version of ReactiveKernelMethods"),
                    (t8, (; checkpoint_dir = renamed, resume = true), "another version of ReactiveKernelMethods"),
                    (t8, (; checkpoint_dir = short, resume = true), "another version of ReactiveKernelMethods"),
                    (t8, (; checkpoint_dir = short_unnamed, resume = true), "another version of ReactiveKernelMethods"),
                    (t8, (; checkpoint_dir = older, resume = true), "has checkpoint schema 2; this PreWarmupHMC reads 3 and 4"))
                e = refusal(() -> complete(rngs, target; adaptation = :chart, init = pool8, kw...))
                @test e isa ArgumentError && occursin(needle, e.msg)
            end
            e = refusal(() -> complete(rngs[1:4], t8; adaptation = :chart, checkpoint_dir = dir, resume = true))
            @test e isa ArgumentError && occursin("has $n8 chains; there are 4 RNGs", e.msg)
            @test rngs == fresh() && lists_checkpoint(dir)                    # refused before an RNG was read
        end

        @testset "keywords the route cannot honour are refused by name, before any chain starts" begin
            rngs = [Xoshiro(i) for i in 1:4]
            # refused: callback controls a windowed run. Chart observation is read-only.
            scratch = mktempdir()
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8, n_draws = 100,
                                       checkpoint_dir = joinpath(scratch, "x"), scale_centering = true,
                                       callback = nothing, stuck_stepsize_ratio = 10, nonlinear_adapt = true))
            @test e isa ArgumentError
            for k in ("n_draws", "scale_centering", "callback", "stuck_stepsize_ratio", "nonlinear_adapt")
                @test occursin("`$k`", e.msg)
            end
            @test !occursin("`checkpoint_dir`", e.msg) && !ispath(joinpath(scratch, "x"))  # taken, but never reached
            # refused: a one-event observer, Treebars parent and string title are required when set.
            for kw in ((; on_progress = () -> true), (; progress = 42), (; description = 42))
                @test refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8, kw...)) isa ArgumentError
            end
            @test rngs[1] == Xoshiro(1)                               # refused before a seed was drawn
            e = refusal(() -> complete(rngs, t8; adaptation = :chart))
            @test e isa ArgumentError && occursin("`init`", e.msg)
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8[:, 1:3]))
            @test e isa ArgumentError && occursin("at least 4 points", e.msg)
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8, min_completed = 5))
            @test e isa ArgumentError && occursin("min_completed", e.msg)
            for bad_gap in (-1, NaN, true, "25")
                e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8, max_admitted_log_mass_gap = bad_gap))
                @test e isa ArgumentError && occursin("max_admitted_log_mass_gap", e.msg)
            end
            for bad_w in (-0.1, 1.5, NaN)
                e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8, warn_divergent_fraction = bad_w))
                @test e isa ArgumentError && occursin("warn_divergent_fraction", e.msg)
            end
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, init = pool8, first_stage = (; level = 1)))
            @test e isa ArgumentError && occursin("`level`", e.msg)
            # a start from draws: what it takes, checked before any RNG is read
            D = randn(Xoshiro(9), d8, 40)
            for (kw, needle) in (((; init = pool8, draws = (; D)), "`init` and `draws`"),
                                 ((; draws = (; D), first_stage = (; seconds = 1.0)), "`first_stage`"),
                                 ((; draws = (; D, logw = zeros(40))), "no `logw`"),
                                 ((; draws = (; D, metric = :unknown)), "metric"),
                                 ((; draws = (; D, weights = 1)), "not `weights`"),
                                 ((; draws = (; GD = D)), "needs `D`"),
                                 ((; draws = D), "NamedTuple"),
                                 ((; draws = (; D, log_step = zeros(3))), "one a chain"),
                                 ((; draws = (; D = D[1:2, :])), "2 coordinates"),
                                 ((; draws = (; D, GD = D[:, 1:3])), "gradients at the draws"))
                e = refusal(() -> complete(rngs, t8; adaptation = :chart, kw...))
                @test (e isa ArgumentError || e isa DimensionMismatch) && occursin(needle, sprint(showerror, e))
            end
            # The preflight precedes the first stage, model evaluation and seed draws.
            for start in ((; init = pool8), (; draws = (; D)))
                phases = Symbol[]
                e = refusal(() -> complete(rngs, t8; adaptation = :chart, start..., memory_limit_bytes = 1,
                                           on_progress = evt -> push!(phases, evt.phase)))
                @test e isa ArgumentError && occursin("Budget 1 bytes (memory_limit_bytes)", e.msg)
                @test isempty(phases)
            end
            rows = PreWarmupHMC.window_size(PreWarmupHMC.default_settings(t8; chains = 4))
            e = refusal(() -> complete(rngs, t8; adaptation = :chart, draws = (; D = zeros(d8, rows + 1))))
            @test e isa ArgumentError && occursin("learning window's $rows", e.msg)
            @test rngs[1] == Xoshiro(1)                               # refused before a seed was drawn
            # without `adaptation = :chart` the call is WarmupHMC's own, which alone knows this keyword's history
            e = refusal(() -> complete(rngs, t8; grace_seconds = 1))
            @test e isa ArgumentError && occursin("`grace_seconds` was removed", e.msg)
        end

        @testset "latest warm-up report before and after a chart join" begin
            driver = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
            run = (; source = :cold_fallback, settings = (; cap = 40, bulk = 10.0, tolerance = 1.1, flat_segments = 2))
            # Chain four joined after the tests. Its new density and step must not enter either test.
            members = [true, true, true, false]
            state = (; control = [1.0], learned_at = 40, learned = false, transitions = 40, segments = 8, held = 3.0,
                     in_since = 10.0,
                     last_move = 25.0, losses = 1.0, since = 25.0, mark = 12.5, ring = [0.0, 12.5], refit_at = 35.0,
                     rounds = 64, in_chart = trues(4),
                     pool_settled = false, warming = ones(4), pool_count = 20., metric_since = 2.,
                     step_count = 7., step_since = 4., pool_change = 0.02, pool_error = 0.1,
                     own_reports = [2., 1., 0., 0.], own_step = [1., 1., 100., 1.],
                     completed = [1., 8., 1., 1.], own_start = zeros(4),
                     own_metric_since = ones(4), own_step_since = ones(4))
            snapshot(s, m = members, refused = nothing) = driver.warmup_status(ext, run, s, m, refused)
            before = (; members, reports = 10)
            @test driver.warmup_members_after(nothing, before, state) == members
            @test driver.warmup_members_after(members, (; members = trues(4), reports = 11), state) == members
            @test driver.warmup_members_after(members, nothing, state) == members
            empty_report = snapshot(merge(state, (; completed = zeros(4))), nothing)
            @test empty_report.stage === :waiting_for_reports && empty_report.pool === nothing
            w = snapshot(state)
            @test w.learning.status === :cap && w.stage === :pooling && w.learning.progress == 1.0
            # while learning: what the end of learning waits for, read from the state the step's rule left
            l = snapshot(merge(state, (; learned_at = 0, transitions = 30))).learning
            @test l.status === :learning && (l.segments, l.chains_in_bulk, l.watched_from, l.moved_at) == (8, 3, 10, 25)
            @test (l.clean_losses, l.losses_needed, l.mark, l.mark_at, l.recent_losses, l.refit_at) ==
                  (1, 4, 12.5, 25, [0.0, 12.5], 35)
            @test l.progress == ext.online_learning(30.0, 10.0, 25.0, 1.0, 25.0, 2.0, 3 / 4, false) == 0.25
            cold = snapshot(merge(state, (; learned_at = 0, transitions = 5, segments = 1, held = 1.0, in_since = -1.0,
                                          last_move = -1.0, losses = 0.0, since = -1.0, ring = zeros(2)))).learning
            @test cold.watched_from === cold.moved_at === cold.mark === cold.mark_at === nothing && cold.progress == 0
            ltext = driver.learning_text(l)
            @test occursin("learning at 30 of 40 transitions, 8 segments", ltext) && occursin("watched from 10", ltext)
            @test occursin("chains moved at 25", ltext) && occursin("clean losses 1 of 4", ltext)
            @test occursin("loss mark 12.5 at 25", ltext) && occursin("recent losses 12.5 ·", ltext)
            @test occursin("evidence 25%", ltext) && occursin("evidence not watched yet", driver.learning_text(cold))
            @test driver.learning_text(w.learning) == "cap reached at 40 of 40 transitions, 8 segments"
            @test w.learning.charted && w.learning.refused === nothing && !occursin("no chart", ltext)
            # Without a chart: the last one refused, from the report of the call that fitted it, named by its reason.
            bare = merge(state, (; control = [0.0]))
            names = ["m", "tau", "x[1]"]
            fields = Symbol.(ext.ONLINE_TRACE_FIELDS)
            report(; at...) = Float64[get(values(at), k, NaN) for k in fields]
            after(refused = nothing, s = bare; at...) = driver.refused_after(refused, ext, names, s, report(; at...))
            fitted = (; transition = 35, chains_in_bulk = 3, candidate_outside = 0)
            worse = after(; fitted..., candidate_loss = 51.234, candidate_loss_at = 2, incumbent_loss = 7.5,
                          incumbent_loss_at = 3)
            @test worse === (; transitions = 35, reason = :worse_loss, chains_outside = 0, chains_in_bulk = 3,
                             loss = 51.234, parameter = "tau", diagonal_loss = 7.5, diagonal_parameter = "x[1]")
            outside = after(worse; fitted..., candidate_outside = 2)
            @test outside.reason === :chains_outside && outside.chains_outside == 2
            @test outside.loss === outside.parameter === nothing
            @test outside.diagonal_loss === outside.diagonal_parameter === nothing
            broken = after(; fitted..., candidate_loss = NaN, candidate_loss_at = 1, incumbent_loss = 2.0,
                           incumbent_loss_at = 1)
            @test broken.reason === :loss_not_finite && broken.parameter == "m" && isnan(broken.loss)
            @test after(; fitted...).reason === :no_draws
            @test after(worse; transition = 38) === worse              # a segment without a refit keeps the last
            @test after(worse, state; fitted..., chart_taken = 1) === nothing    # a chart taken ends the record
            text(refused, s = bare) = driver.learning_text(snapshot(s, members, refused).learning)
            early = merge(bare, (; learned_at = 0, transitions = 38))
            @test startswith(text(worse), "cap reached at 40 of 40 transitions, 8 segments · no chart, sampling in " *
                             "the model's coordinates: ") && occursin("35 transitions", text(worse))
            @test occursin("worst loss of 51.23 (tau); the plain diagonal's is 7.5 (x[1])", text(worse))
            @test startswith(text(worse, merge(bare, (; learned = true))), "learning ended on evidence at 40 of 40")
            @test occursin("no chart yet: ", text(worse, early)) && occursin("51.23 (tau)", text(worse, early))
            @test occursin("does not hold 2 of the 3 chains in the bulk", text(outside, early))
            @test occursin("no finite worst loss (m)", text(broken))
            @test occursin("no new draws", text(after(; fitted...)))
            @test occursin("too few draws to fit one", text(nothing, merge(early, (; refit_at = 0.0))))
            @test occursin("at 35 transitions, was refused (this checkpoint does not say why)", text(nothing))
            # The warning: once learning has ended without a chart, not before it has, nor after an early stop.
            warned(s, refused; cap = 40) = driver.warn_without_chart((; settings = (; cap)), s, refused)
            said = r"learning ended after 40 transitions without a chart.*51\.23 \(tau\).*:none"
            @test_logs (:warn, said) warned(bare, worse)
            @test_logs warned(early, worse)
            @test_logs warned(state, nothing)
            @test_logs warned(bare, nothing; cap = 0)                  # no learning asked for
            @test w.pool.metric.met && w.pool.step == (; reports = 7, required = 8, met = false)
            @test w.pool.steady && w.pool.enough && !w.pool.precise && w.pool.twice_error == 0.2
            @test w.chains isa Tuple && map(c -> c.reason, w.chains) == (:lagging, :pooling, :pooling, :joined)
            @test w.chains[1].step_lag && w.chains[1].metric_lag
            @test w.chains[3].participating === false && w.chains[3].step_lag === nothing
            @test all(ch -> ch.in_bulk === ch.step_ok === nothing, w.chains)
            one = snapshot(merge(state, (; own_reports = [2., 0., 0., 0.], pool_error = NaN)))
            @test !one.pool.enough && one.pool.twice_error === one.pool.precise === nothing
            @test snapshot(state, nothing).chains[1].reason === :unknown  # old checkpoint
            settled = merge(state, (; pool_settled = true, warming = [0., 1., 1., 1.],
                R = zeros(2, 4), F = [0., -100., 0., 1e9], PF = zeros(4), pool_log_step = 0.,
                settled_pooled = [1., 1., 0., 0.], ended_round = [64, 0, 0, 0]))
            b = snapshot(settled)
            @test b.stage === :settled && b.pool === nothing
            @test map(c -> c.reason, b.chains) == (:ready, :outside_bulk, :step_too_small, :joined)
            @test b.chains[2].step_ok && !b.chains[2].in_bulk && !b.chains[3].step_ok && b.chains[3].in_bulk
            @test b.chains[4].step_ok === b.chains[4].in_bulk === nothing
            done = snapshot(merge(settled, (; warming = zeros(4))))
            @test done.stage === :complete && all(ch -> ch.reason === :ready, done.chains)
            root = Treebars.initialize_progress!(:state)
            driver.show_warmup!(root, w)
            labels = length(root.children)
            @test occursin("step 7/8", Treebars.render_text(root))
            driver.show_warmup!(root, b)
            @test occursin("outside bulk 2", Treebars.render_text(root))
            @test !occursin("step 7/8", Treebars.render_text(root))
            driver.show_warmup!(root, done)
            @test length(root.children) == labels && !occursin("outside bulk", Treebars.render_text(root))
            clock = driver.ChartTime()
            driver.show_time!(root, clock)
            # one more line, updated in place from then on
            @test length(root.children) == labels + 1 && occursin("nothing timed yet", Treebars.render_text(root))
            # Use fixed totals for rounding. A live call can include a scheduler delay.
            fixed = driver.ChartTime((; rounds = (; calls = 2, seconds = 4.0),
                                       segment_ends = (; calls = 1, seconds = 30.0)))
            driver.show_time!(root, fixed)
            shown = Treebars.render_text(root)
            @test occursin("batches of rounds 2 × 2.0 s", shown) && occursin("segment ends 30 s", shown)
            @test length(root.children) == labels + 1 && !occursin("nothing timed yet", shown)
            for (kind, seconds) in ((:rounds, 2.0), (:rounds, 2.0), (:segment_ends, 30.0))
                driver.timed!(clock, kind, time_ns() - round(UInt64, 1e9 * seconds))
            end
            report = driver.time_report(clock)
            @test report.rounds.calls == 2 && report.rounds.seconds >= 4.0
            @test report.segment_ends.calls == 1 && report.segment_ends.seconds >= 30.0
            @test report.stream == (; calls = 0, seconds = 0.0)
            @test driver.time_report(driver.ChartTime(report)) == report
            # a saved account without a kind starts that kind at zero
            fewer = driver.time_report(driver.ChartTime(Base.structdiff(report, NamedTuple{(:rounds,)})))
            @test fewer.rounds == (; calls = 0, seconds = 0.0) && fewer.segment_ends == report.segment_ends
            Treebars.finalize_progress!(root)
        end

        # Independent normals: the plain diagonal is exact, so its loss is zero up to rounding, and every chart fitted
        # keeps a small error and loses. `prior_log_scale` is the effects' scale as the chart is told it.
        @testset "learning that takes no chart: the source, one warning, the live line, through stops and resumes" begin
            function independent(prior_log_scale)
                scales = [0.4, 1.0, 2.5, 1.0, 1.0]
                function density(g, x)
                    g .= .-x ./ scales .^ 2
                    -0.5 * sum(abs2, x ./ scales)
                end
                Target(["s[1]", "s[2]", "s[3]", "x[1]", "x[2]"], [4, 5], ones(2), density,
                       (mu, ls, q) -> (mu .= 0.0; ls .= prior_log_scale; 0.0),
                       (out, q, cmu, cls, cl) -> (fill!(out, 0.0); nothing))
            end
            ti = independent(0.0)
            si = PreWarmupHMC.OnlineSettings(chains = 4, cap = 40, ess = 30, look = 15, capacity = 64)
            pool_i = 0.5 .* randn(Xoshiro(1), 5, 8)
            dir = mktempdir()
            driver = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            # A run's outcome, returned or thrown, the messages about a missing chart, and the display's last text.
            # `threads`: how many groups the chains step in, whatever Julia's own number of threads.
            function run_i(t = ti; stop_at = nothing, threads = 1, kw...)
                root = Treebars.initialize_progress!(:state)
                stop() = stop_at !== nothing && occursin(stop_at, Treebars.render_text(root))
                logs, outcome = Test.collect_test_logs() do
                    try
                        Base.invokelatest(driver.run_chart, driver.ChartProgress(root, nothing),
                                          [Xoshiro(100 + i) for i in 1:4], t, threads; stop_requested = stop,
                                          warn_divergent_fraction = 1.0, kw...)
                    catch e
                        e isa WarmupHMC.CompletionQuorumError || rethrow()
                        e.outcome
                    end
                end
                shown = Treebars.render_text(root)
                Treebars.finalize_progress!(root)
                (; outcome, c = outcome.completion, shown,
                 said = [l.message for l in logs if occursin("without a chart", l.message)])
            end
            whole = run_i(; init = pool_i, settings = si)
            learning = whole.c.warmup.learning
            @test whole.c.quorum_met && whole.c.chart.control[1] == 0
            @test whole.c.chart.source === :none && whole.c.chart.draws === nothing
            @test learning.status === :cap && !learning.charted
            r = learning.refused
            @test r.reason === :worse_loss && r.transitions == learning.refit_at && r.chains_outside == 0
            @test 0 <= r.diagonal_loss < 1e-25 < r.loss < 1e-3
            @test r.parameter in ti.names && r.diagonal_parameter in ti.names
            @test length(whole.said) == 1 && occursin("($(r.parameter)); the plain diagonal's is", only(whole.said))
            @test occursin("no chart, sampling in the model's coordinates: the last chart fitted, at ", whole.shown)
            # With the chains in groups another entry ends the segments: the same run, refusal and warning.
            grouped = run_i(; init = pool_i, settings = si, threads = 3)
            @test length(grouped.c.groups) > 1 == length(whole.c.groups)
            same_run(grouped.outcome, whole.outcome)
            @test grouped.c.warmup.learning.refused == r && grouped.said == whole.said
            # As a caller starts it, on Julia's threads.
            called = refusal(() -> complete([Xoshiro(100 + i) for i in 1:4], ti; adaptation = :chart, init = pool_i,
                                            settings = si, stop_requested = () -> true))
            @test called isa WarmupHMC.CompletionQuorumError && called.outcome.completion.chart.source === :none
            # Told a scale that is not a number, no chart can hold a chain: the other reason, without losses.
            outside = run_i(independent(NaN); init = pool_i, settings = si)
            o = outside.c.warmup.learning.refused
            @test outside.c.chart.source === :none && o.reason === :chains_outside
            @test o.chains_outside == o.chains_in_bulk > 0 && o.loss === o.diagonal_loss === nothing
            @test occursin("does not hold $(o.chains_outside) of the $(o.chains_in_bulk) chains", only(outside.said))
            # Stopped once a chart has been refused: learning goes on, so nothing is said yet, but the display shows it.
            early = run_i(; init = pool_i, settings = si, checkpoint_dir = dir,
                          stop_at = "no chart yet: the last chart fitted")
            @test early.c.stop_reason === :stopped && early.c.chart.source === :none && isempty(early.said)
            @test early.c.warmup.learning.status === :learning
            @test early.c.warmup.learning.refused.reason === :worse_loss
            # Resumed and stopped as sampling starts: said once, as learning ends.
            middle = run_i(; checkpoint_dir = dir, resume = true, stop_at = "no chart, sampling")
            @test middle.c.stop_reason === :stopped && middle.said == whole.said
            # Resumed again, and the finished run reopened: each says it, and the run is the one never stopped.
            for _ in 1:2
                again = run_i(; checkpoint_dir = dir, resume = true)
                @test again.said == whole.said && occursin("no chart, sampling", again.shown)
                same_run(again.outcome, whole.outcome)
            end
            # A save from before 0.1.81 has no record of the refusal: the source is right, the reason is not made up.
            file = joinpath(dir, driver.CHECKPOINT)
            driver.atomic_serialize(file, Base.structdiff(driver.deserialize(file), NamedTuple{(:refused,)}))
            old = run_i(; checkpoint_dir = dir, resume = true)
            @test old.c.chart.source === :none && old.c.warmup.learning.refused === nothing
            @test occursin("was refused (this checkpoint does not say why)", only(old.said))
            # Started from draws that give no chart, and learning none either: `:none` too, with the draws' fit beside it.
            D = 0.5 .* randn(Xoshiro(2), 5, 40)
            fallen = run_i(; draws = (; D, GD = fill(NaN, size(D))), settings = si)
            @test fallen.c.chart.source === :none && fallen.c.chart.draws.used == 0 && length(fallen.said) == 1
            # `cap = 0` asks for no learning, so its end is not worth a warning.
            unlearned = run_i(; init = pool_i, settings = PreWarmupHMC.OnlineSettings(chains = 4, cap = 0, ess = 30,
                                                                                    look = 15, capacity = 64))
            @test unlearned.c.chart.source === :none && isempty(unlearned.said)
        end

        @testset "a fresh check with an undefined R-hat, then steps without checks" begin
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            events = []
            root = Treebars.initialize_progress!(:state)
            p = ext.ChartProgress(root, event -> push!(events, event))
            rkm = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
            div = [[trues(3); falses(7)], falses(8), falses(0)]
            state = (; rounds = 40, warming = [0.0, 0.0, 1.0], divergence_state(div)...)
            blocks = ext.divergence_index(div)
            row = [8.0, 2, 300, 5, 6, NaN, NaN, NaN]
            ext.report_step!(p, rkm, false, state, (; look_row = row), div, blocks)
            labels = length(root.children)
            fill!(row, NaN)
            for _ in 1:50
                ext.report_step!(p, rkm, false, state, (; look_row = row), div, blocks)
            end
            look = only(events).look
            @test look.cut == 8 && look.n_warming == 1 && isnan(look.rhat)
            @test length(root.children) == labels && occursin("8 draws per chain", Treebars.render_text(root))
            Treebars.finalize_progress!(root)
        end

        @testset "live divergences: the common cut beside all kept draws" begin
            driver = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
            flags(n, k) = [i <= k for i in 1:n]    # the first k of n draws diverged
            status(div) = driver.divergence_status(ext, divergence_state(div), div, driver.divergence_index(div))
            text(div) = driver.divergence_text(status(div))
            # four chains, the last with no draw: it does not count and has no share of its own
            div = [flags(20, 2), flags(25, 4), flags(30, 3), Bool[]]
            d = status(div)
            @test d.common == (; cut = 20, chains = (1, 2, 3), divergent = (2, 4, 3), n_divergent = 9, n_draws = 60)
            @test d.all == (; kept = (20, 25, 30, 0), divergent = (2, 4, 3, 0), n_divergent = 9, n_draws = 75)
            @test text(div) == "common cut 9 of 60 (15.0%): first 20 draws of 3 counted chains, 2 to 4 a chain, median 3 · " *
                               "all kept 9 of 75 (12.0%): 10.0% to 16.0% a chain, median 10.0%"
            # a chain that runs ahead and diverges at every further draw moves only the second set
            ahead = [div[1], div[2], [div[3]; trues(300)], div[4]]
            @test status(ahead).common == d.common
            @test status(ahead).all.n_divergent == 309 && status(ahead).all.n_draws == 375
            # one bad chain and a problem all chains share, with equal totals: the range and median tell them apart
            one, every = [flags(40, 40), flags(40, 0), flags(40, 0), flags(40, 0)], [flags(40, 10) for _ in 1:4]
            @test status(one).common.n_divergent == status(every).common.n_divergent == 40
            @test occursin("0 to 40 a chain, median 0", text(one)) && occursin("10 to 10 a chain, median 10", text(every))
            # below eight draws no chain counts; before the first draw there is nothing to divide
            @test text([flags(7, 1), flags(5, 0)]) ==
                  "no common cut yet · all kept 1 of 12 (8.33%): 0.0% to 14.3% a chain, median 7.14%"
            @test text([Bool[], Bool[]]) == "no kept draws yet"
        end

        @testset "live divergences follow a moving cut and changing membership" begin
            driver = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
            B = driver.DIVERGENCE_BLOCK
            div = [Bool[] for _ in 1:5]
            flags = [TrackedFlags(v, 0) for v in div]
            blocks = driver.divergence_index(flags)
            # Chain five joins, falls behind, then rejoins. The cut crosses complete blocks both ways.
            for lengths in ((0, 0, 0, 0, 0), (B-1, B+5, B+17, 3B+37, 7), (B, B+5, B+17, 3B+37, 7),
                            (B+1, B+5, B+17, 3B+37, 7), (3B+9, 3B+5, 3B+17, 4B, 7),
                            (3B+9, 3B+5, 3B+17, 4B, 2B-1), (3B+9, 3B+5, 3B+17, 4B, 2B),
                            (6B, 6B+1, 6B+2, 6B+3, 2B+1), (6B, 6B+1, 6B+2, 6B+3, 3B+1))
                for c in eachindex(div)
                    append!(div[c], (i % (c + 1) == 0 || i % B == 1 for i in length(div[c])+1:lengths[c]))
                end
                driver.index_divergences!(blocks, flags)
                @test [v.reads for v in flags] == [n ÷ B * B for n in lengths]
                @test blocks == driver.divergence_index(div)   # rebuild from these flags on resume
                state = divergence_state(div)
                query = [TrackedFlags(v, 0) for v in div]
                d = driver.divergence_status(ext, state, query, blocks)
                @test d == scanned_divergences(ext, div)
                @test all(v -> v.reads < B, query)
            end
        end

        @testset "the observer's exception fails only the sampler node" begin
            root = Treebars.initialize_progress!(:state)
            failure = ErrorException("host failed")
            e = refusal(() -> complete([Xoshiro(i) for i in 1:n8], t8; adaptation = :chart, init = pool8,
                                       progress = root, on_progress = _ -> throw(failure)))
            @test e === failure
            @test Treebars.is_failed(only(root.children)) && Treebars.is_running(root)
            Treebars.finalize_progress!(root)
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
            @test e.outcome.completion.checks == out.completion.checks
            @test 1 <= out.completion.checks.first_ess <= out.completion.checks.n
            # a host that stops the run before its evidence gets no fit: the quorum is unmet whatever the count
            events = []
            polls = Ref(0)
            function stop()
                polls[] += 1
                @test last(events).phase === :learning
                true
            end
            e = refusal(() -> complete([Xoshiro(200 + i) for i in 1:n], t; adaptation = :chart, init = pool,
                                       stop_requested = stop, on_progress = event -> push!(events, event)))
            @test polls[] == 1 && all(e -> e.look === nothing, events)
            @test last(events).phase === :results
            @test e isa WarmupHMC.CompletionQuorumError && e.outcome.completion.stop_reason === :stopped
            @test isempty(e.outcome.results)
            @test e.outcome.completion.checks ==
                  (; n = 0, first_ess = nothing, waiting_for_rhat = 0, waiting_for_rhat_all = 0)
            @test e.outcome.completion.divergent_fraction === nothing
        end

        @testset "divergent_fraction and warn_divergent_fraction on end-on-evidence completion" begin
            c8 = cold8[].completion
            @test c8.divergent_fraction == c8.n_divergent_samples / c8.n_samples
            # A strictly log-concave 3D target with a steep exponential wall mixes fast to R-hat < 1.01, yet at low
            # target acceptance (0.3) without chart adaptation produces kept divergences: end-on-evidence still
            # completes, reports divergent_fraction, and warns above warn_divergent_fraction.
            function wall_density(g, x)
                3.5 * x[1] > 60.0 && (fill!(g, NaN); return -Inf)
                w = 0.05 * exp(3.5 * x[1])
                lp = -0.5 * (x[1]^2 + x[2]^2 + x[3]^2) - w
                g[1] = -x[1] - 3.5 * w
                g[2] = -x[2]
                g[3] = -x[3]
                lp
            end
            tw = Target(["v", "x[1]", "x[2]"], [2, 3], ones(2), wall_density,
                        (mu, ls, q) -> (mu .= 0.0; ls .= 0.0; 0.0),
                        (out, q, cmu, cls, cl) -> (fill!(out, 0.0); nothing))
            pool_w = 0.3 .* randn(Xoshiro(5), 3, 8)
            s_low = PreWarmupHMC.OnlineSettings(chains = 4, cap = 0, ess = 30, look = 15, capacity = 64, target = 0.3)
            wall_events = Any[]
            out_w = @test_logs (:warn, r"returned draws diverged") match_mode = :any complete(
                [Xoshiro(i) for i in 1:4], tw; adaptation = :chart, init = pool_w,
                settings = s_low, warn_divergent_fraction = 0.0, on_progress = e -> push!(wall_events, e))
            @test out_w.completion.checks.n == count(e -> e.look !== nothing, wall_events)
            @test wall_events[end].phase === :results
            @test wall_events[end - 1].look.cut == out_w.completion.cut
            @test out_w.completion.n_divergent_samples == sum(r.n_divergent_samples for r in out_w.results)
            @test out_w.completion.n_samples == sum(r.n_samples for r in out_w.results)
            @test out_w.completion.quorum_met && out_w.completion.n_divergent_samples > 0
            @test out_w.completion.divergent_fraction == out_w.completion.n_divergent_samples / out_w.completion.n_samples
            @test occursin("returned draws diverged", out_w.completion.selection_warning)
            out_s = complete([Xoshiro(i) for i in 1:4], tw; adaptation = :chart, init = pool_w,
                             settings = s_low, warn_divergent_fraction = out_w.completion.divergent_fraction)
            @test isempty(out_s.completion.selection_warning)
            @test out_s.completion.cut == out_w.completion.cut
            @test out_s.completion.checks == out_w.completion.checks
            @test out_s.completion.divergent_fraction == out_w.completion.divergent_fraction
            @test map(r -> r.posterior_position, out_s.results) == map(r -> r.posterior_position, out_w.results)

            # The live divergence line through a stop, a resume and the finished save: it always describes the draws
            # kept so far, and at each end the ones the outcome holds.
            driver = Base.get_extension(PreWarmupHMC, :PreWarmupHMCWarmupHMCExt)
            dir = mktempdir()
            ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
            function check_saved(looks, finished)
                saved = driver.deserialize(joinpath(dir, driver.CHECKPOINT))
                @test saved.schema == 4 && saved.finished == finished
                @test saved.div isa Vector{Vector{Bool}}
                @test saved.state.kept == length.(saved.div)
                @test saved.state.kept_divergent == count.(saved.div)
                for d in looks
                    @test d == scanned_divergences(ext, saved.div, d.all.kept)
                end
                scanned_divergences(ext, saved.div)
            end
            function watched(; checks_before_stop = typemax(Int), kw...)
                root, looks, at_stream = Treebars.initialize_progress!(:state), Any[], Ref("")
                observe(e) = e.look !== nothing ? push!(looks, e.look.divergences) :
                             e.phase === :stream ? (at_stream[] = Treebars.render_text(root)) : nothing
                run() = complete([Xoshiro(i) for i in 1:4], tw; adaptation = :chart, checkpoint_dir = dir, progress = root,
                                 warn_divergent_fraction = 1.0, on_progress = observe,
                                 stop_requested = () -> length(looks) >= checks_before_stop, kw...)
                outcome = try
                    run()
                catch e
                    e isa WarmupHMC.CompletionQuorumError || rethrow()
                    e.outcome
                end
                shown = Treebars.render_text(root)
                Treebars.finalize_progress!(root)
                (; outcome, looks, at_stream = at_stream[], shown)
            end
            line(d) = driver.divergence_text(d)
            stopped = watched(; checks_before_stop = 1, init = pool_w, settings = s_low)
            cs, ds = stopped.outcome.completion, last(stopped.looks)
            @test ds == check_saved(stopped.looks, false)
            @test cs.stop_reason === :stopped && cs.n_divergent_samples > 0
            @test !occursin("divergences", stopped.at_stream)    # a fresh stream has made no call yet
            @test occursin(line(ds), stopped.shown)
            @test (ds.common.n_divergent, ds.common.n_draws, ds.common.cut) == (cs.n_divergent_samples, cs.n_samples, cs.cut)
            @test [n / k for (n, k) in zip(ds.all.divergent, ds.all.kept)] == map(ch -> ch.divergent_fraction, cs.chains)
            # the resume shows the saved draws before its first call, then goes on from them
            resumed = watched(; resume = true)
            cr, dr = resumed.outcome.completion, last(resumed.looks)
            @test dr == check_saved(resumed.looks, true)
            same_run(resumed.outcome, out_s)
            @test occursin(line(ds), resumed.at_stream) && occursin(line(dr), resumed.shown)
            @test cr.quorum_met && dr.all.n_draws > ds.all.n_draws
            @test (dr.common.n_divergent, dr.common.n_draws) == (cr.n_divergent_samples, cr.n_samples) ==
                  (out_w.completion.n_divergent_samples, out_w.completion.n_samples)
            reopened = watched(; resume = true)
            @test isempty(reopened.looks) && occursin(line(check_saved(reopened.looks, true)), reopened.shown)
            same_run(reopened.outcome, out_s)
        end
    end
end
