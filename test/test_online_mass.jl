# Chains stranded in a region of negligible posterior mass (ext/online_mass.jl): the scores beside WarmupHMC's own
# functions on the same draws, the rule and its limits, one look of the step entry on crafted draws, and whole chart
# runs on a target with a second mode.
using Random

# `C` chains of `n` draws in `d` coordinates as the entries store them, `capacity` columns a chain: AR(1) series with
# coefficient `phi`, chain c's log density lowered by `drop[c]` and its positions moved by `shift[c]`.
function stored_chains(rng, d, C, n, capacity; phi = 0.0, drop = zeros(C), shift = zeros(C))
    KS, KF = fill(NaN, d, capacity * C), fill(NaN, capacity * C)
    for c in 1:C
        x = randn(rng, d)
        for j in 1:n
            j == 1 || (x = phi .* x .+ sqrt(1 - phi^2) .* randn(rng, d))
            KS[:, (c - 1) * capacity + j] = x .+ shift[c]
            KF[(c - 1) * capacity + j] = -0.5 * sum(abs2, x) - drop[c]
        end
    end
    KS, KF
end

# A target of `d` coordinates with a Gaussian mode at the origin and a second one 12 away along five of the effects,
# whose log density is `drop` lower. The two have the same shape, so the second holds `exp(-drop)` of the first's mass,
# and no chain crosses between them.
function two_modes(d, drop)
    centre = [zeros(d - 5); fill(12.0, 5)]
    function density(g, x)
        near, far = -0.5 * sum(abs2, x), -0.5 * sum(abs2, x .- centre) - drop
        first = near >= far
        g .= first ? .-x : centre .- x
        max(near, far) + log1p(exp(-abs(near - far)))
    end
    Target(["v"; ["x[$i]" for i in 1:d-1]], collect(2:d), ones(d - 1), density,
           (mu, ls, q) -> (mu .= 0.0; ls .= 0.0; 0.0), (out, q, cmu, cls, cl) -> (fill!(out, 0.0); nothing))
end

@testset "chains stranded in a region of negligible mass" begin
    if Base.find_package("WarmupHMC") === nothing || Base.find_package("ReactiveKernelMethods") === nothing
        @test_skip "WarmupHMC or ReactiveKernelMethods is not in this environment"
    else
        @eval using ReactiveKernelMethods, ReactiveKernelsCpp, WarmupHMC
        P = PreWarmupHMC
        ext = Base.get_extension(P, :PreWarmupHMCReactiveKernelMethodsExt)
        driver = Base.get_extension(P, :PreWarmupHMCWarmupHMCExt)
        call(f, args...; kw...) = Base.invokelatest(f, args...; kw...)
        reference(X, lp) = call(WarmupHMC._log_mass_estimate, nothing, X, lp)
        # NaN here is `nothing` there
        same(a, b; rtol = 1e-9) = b === nothing ? isnan(a) : isapprox(a, b; rtol)

        @testset "block widths use split basic ESS with at most 250 lags" begin
            for x in (fill(0.3, 11), collect(1.0:11), collect(1.0:1000), randn(Xoshiro(4), 401))
                expected = call(WarmupHMC._mass_correlation_time, x)
                @test call(ext.online_mass_time, [x; NaN], length(x)) ≈ expected
            end
            # Only the middle draw differs. Both halves are constant, so the ESS is undefined.
            @test call(ext.online_mass_time, [zeros(5); 1.0; zeros(5)], 11) == Inf
        end

        @testset "the scores are WarmupHMC's" begin
            rng, errors = Xoshiro(3), 0
            for (d, n, phi) in ((3, 11, 0.0), (3, 64, 0.0), (2, 200, 0.5), (40, 400, 0.0), (40, 401, 0.3),
                                (200, 150, 0.0), (5, 1000, 0.9), (60, 300, 0.99))
                capacity, C = n + 7, 3
                KS, KF = stored_chains(rng, d, C, n, capacity; phi)
                counted = [true, false, true]
                got = call(ext.online_log_masses, KS, KF, counted, n)
                @test all(v -> isnan(v[2]), got)          # a chain that does not count is not judged
                for c in (1, 3)
                    own = (c - 1) * capacity .+ (1:n)
                    want = reference(KS[:, own], KF[own])
                    @test same(got[1][c], want.log_mass) && same(got[3][c], want.ceiling)
                    @test same(got[2][c], want.se; rtol = 1e-7)
                    errors += !isnan(got[2][c])
                end
            end
            @test 8 <= errors < 16         # cases with a standard error and cases without one were both compared
            # a drifting log density has no error, so the chain is read at its ceiling
            KS, KF = stored_chains(rng, 4, 1, 300, 300)
            KF .-= range(0, 500; length = 300)
            got, want = call(ext.online_log_masses, KS, KF, [true], 300), reference(KS, KF)
            @test want.se === nothing && isnan(got[2][1]) && same(got[1][1], want.log_mass) && same(got[3][1], want.ceiling)
            # no score: too few draws, a coordinate that never changes, a log density that is not finite
            KS, KF = stored_chains(rng, 4, 1, 300, 300)
            @test isnan(call(ext.online_log_masses, KS, KF, [true], 10)[1][1]) && reference(KS[:, 1:10], KF[1:10]) === nothing
            still = copy(KS)
            still[2, :] .= 0.3
            @test isnan(call(ext.online_log_masses, still, KF, [true], 300)[1][1]) && reference(still, KF) === nothing
            KF[7] = -Inf
            @test isnan(call(ext.online_log_masses, KS, KF, [true], 300)[1][1]) && reference(KS, KF) === nothing
        end

        @testset "the rule is WarmupHMC's, with a least number of chains" begin
            rng = Xoshiro(9)
            low(m, se, top, cutoff, least = 1; counted = trues(length(m))) =
                call(ext.online_low_mass, m, se, top, counted, cutoff, least)
            admission(cutoff) = call(WarmupHMC._CompletionAdmission, Inf, 1.0, cutoff)
            missing_or(x) = isnan(x) ? nothing : x
            hits = 0
            for _ in 1:400
                C = rand(rng, 2:6)
                m = 40 .* randn(rng, C)
                se = [rand(rng) < 0.25 ? NaN : 8 * rand(rng) for _ in 1:C]
                top = m .+ 30 .* rand(rng, C)
                cutoff = rand(rng, (0.0, 10.0, 25.0, Inf))
                got, best = low(m, se, top, cutoff), ext.online_mass_reference(m, se)
                want = map(1:C) do c
                    best == 0 && return false
                    a = (; log_mass = m[c], log_mass_se = missing_or(se[c]), log_mass_ceiling = top[c],
                           reference_log_mass = m[best], reference_log_mass_se = se[best])
                    call(WarmupHMC._low_mass, a, admission(cutoff))
                end
                @test got == want
                hits += count(want)
            end
            @test hits > 50
            m, se, top = [0.0, -40.0, 1.0, -60.0], fill(0.5, 4), [5.0, -35.0, 6.0, -55.0]
            @test low(m, se, top, 25.0, 2) == [false, true, false, true]
            @test !any(low(m, se, top, 25.0, 3))              # two would remain where three must: nobody is left out
            @test !any(low(m, se, top, Inf, 1))
            @test low(m, [0.5, 15.0, 0.5, 0.5], top, 25.0) == [false, false, false, true]   # within four errors
            @test !any(low(m, fill(NaN, 4), top, 25.0))       # without a chain with an error there is no reference
            # what is left, and the fewest draws of it
            @test ext.online_admitted([50, 40, 60, 9], [true, true, true, false], [false, true, false, false]) ==
                  ([true, false, true, false], 50)
            @test ext.online_mass_judged(25.0, 0.0) && !ext.online_mass_judged(Inf, 0.0) && !ext.online_mass_judged(25.0, 10.0)
        end

        # The whole look compiled for each target is checked by bench/online_coordinate_check.jl.
        @testset "the scores and the rule in C++" begin
            if Sys.which("clang++-21") === nothing && Sys.which("c++") === nothing
                @test_skip "needs a C++17 compiler"
            else
                isdefined(@__MODULE__, :with_compiled) || include(joinpath(@__DIR__, "..", "bench", "online_cpp_check.jl"))
                @eval const MASS_EXT = $ext
                @eval ReactiveKernelMethods.@kernel mass_point(KS, KF, counted, kept, n, cutoff, least, ess_carried) = begin
                    judged = MASS_EXT.online_mass_judged(cutoff, ess_carried)
                    masses = MASS_EXT.online_log_masses(KS, KF, counted, n)
                    log_mass = masses[1]
                    se = masses[2]
                    ceiling = masses[3]
                    low = MASS_EXT.online_low_mass(log_mass, se, ceiling, counted, cutoff, least)
                    admitted = MASS_EXT.online_admitted(kept, counted, low)
                    keep = admitted[1]
                    cut = admitted[2]
                end
                rng, d, C, capacity = Xoshiro(17), 5, 4, 210
                cases = map(((200, 0.0, 25.0, 2), (200, 0.9, 25.0, 2), (40, 0.0, 25.0, 2), (200, 0.0, 25.0, 4),
                             (200, 0.0, Inf, 2), (9, 0.0, 25.0, 2))) do (n, phi, cutoff, least)
                    KS, KF = stored_chains(rng, d, C, n, capacity; phi, drop = [0.0, 60.0, 0.0, 0.0], shift = [0.0, 5.0, 0.0, 0.0])
                    (; KS, KF, counted = [true, true, true, false], kept = [n + 3, n, n + 1, 4], n, cutoff, least, ess_carried = 0.0)
                end
                refs = map(cases) do c
                    masses = call(ext.online_log_masses, c.KS, c.KF, c.counted, c.n)
                    low = call(ext.online_low_mass, masses..., c.counted, c.cutoff, c.least)
                    keep, cut = call(ext.online_admitted, c.kept, c.counted, low)
                    (; judged = call(ext.online_mass_judged, c.cutoff, c.ess_carried), log_mass = masses[1], se = masses[2],
                       ceiling = masses[3], low, keep, cut)
                end
                # left out with its error or, without one, at its ceiling; kept where too few would remain, at `Inf`, unscored
                @test [findall(r.low) for r in refs] == [[2], [2], [], [], [], []]
                @test [isnan(r.se[1]) for r in refs] == [false, false, true, false, false, true]
                r = first(refs)
                entry = call(ReactiveKernelMethods.compile_state_transition, mass_point, ext.online_evaluate!,
                             first(cases); outputs = keys(r),
                             hints = (; r..., masses = (r.log_mass, r.se, r.ceiling), admitted = (r.keep, r.cut)))
                source = string(call(ReactiveKernelMethods.cpp_source, entry))
                structs = call(abi_structs, source)
                compare(f) = for (c, ref) in zip(cases, refs)
                    out = call(abi_call, f, structs, c, map(v -> v isa AbstractArray ? size(v) : (), ref))
                    for (name, b) in pairs(ref)
                        @test all(isapprox.(out[name], b; rtol = 1e-9, nans = true))
                    end
                end
                call(with_compiled, compare, source)
            end
        end

        d, C = 50, 8
        settings = P.OnlineSettings(chains = C, cap = 0, ess = 100, look = 50, capacity = 256)

        @testset "one look: the stranded chain is left out, a lagging one still holds the end" begin
            t = two_modes(d, 40.0)
            E = call(P.online_entries, t; chains = C, settings)
            seeds, K, n = collect(Int64, 1:C), settings.capacity, 200
            blank = call(P.online_start, E, zeros(d, C) .+ randn(Xoshiro(1), d, C))
            # the stream just after `n` kept draws a chain. Chain 2 is stranded; chain 5 lags with 12 draws.
            function look(; lagging = 0.0, stranded = 40.0, kwargs...)
                KS, KF = stored_chains(Xoshiro(21), d, C, n, K; drop = [0; stranded; zeros(C - 2)],
                                       shift = [0; stranded > 0 ? 12.0 : 0.0; zeros(2); lagging; zeros(C - 5)])
                kept = [fill(n, 4); lagging == 0 ? n : 12; fill(n, C - 5)]
                s = merge(blank, (; phase = 3, learned = true, warming = zeros(C), rounds = 256, kept, kstored = copy(kept),
                                    KS, KF))
                call(P.online_step, E, seeds, s; stop = true, kwargs...)
            end
            s, r = look()
            @test findall(s.low_mass) == [2] && findall(!, s.counted) == [2] && s.cut == n
            @test !s.stopped && s.status == 0 && r.look_row[2] == C - 1 && r.look_row[7] < settings.rhat
            @test s.log_mass[1] - s.log_mass[2] ≈ 40 atol = 10
            # asked not to, or needing every chain, the look counts it and the chains disagree
            for kw in ((; max_admitted_log_mass_gap = Inf), (; min_counted = C), (; max_admitted_log_mass_gap = 60))
                s, r = look(; kw...)
                @test !any(s.low_mass) && all(s.counted) && s.stopped && s.rhat > 1.2
            end
            @test all(isnan, look(; max_admitted_log_mass_gap = Inf)[1].log_mass)     # not even scored
            # a daily update whose carried draws count has its own end
            carried = (; ess_carried = 50.0, mean_c = zeros(d), sd_c = ones(d))
            @test all(isnan, look(; carried)[1].log_mass)
            # the lagging chain, far from the others as on dyes: not counted, so not judged, and its veto stands
            s, r = look(; lagging = 50.0)
            @test findall(s.low_mass) == [2] && findall(!, s.counted) == [2, 5] && isnan(s.log_mass[5])
            @test s.stopped && r.look_row[6] < settings.rhat && r.look_row[7] > 1.2
            # equal weights: both modes stay, whatever R-hat says
            s, _ = look(; stranded = 1e-9)
            @test !any(s.low_mass) && s.stopped
            for bad in (-1, NaN, true)
                @test_throws ArgumentError look(; max_admitted_log_mass_gap = bad)
            end
            @test_throws ArgumentError look(; min_counted = 0)
        end

        # A chart run from starts of which `far` are in the second mode, on `threads` groups.
        function run(t, far; threads = 1, observe = nothing, kwargs...)
            init = 0.5 .* randn(Xoshiro(4), d, C)
            init[d-4:d, far] .+= 12.0
            call(driver.run_chart, driver.ChartProgress(nothing, observe), [Xoshiro(40 + i) for i in 1:C], t, threads;
                 settings, init, kwargs...)
        end
        refused(f) = try
            f()
            nothing
        catch e
            e
        end
        # stop at the first call after `k` looks
        function after_looks(k)
            looks = Any[]
            (; observe = e -> (e.look === nothing || push!(looks, e.look); nothing), stop_requested = () -> length(looks) >= k), looks
        end

        @testset "a chain in a minor mode no longer keeps the run from ending" begin
            t, looks = two_modes(d, 40.0), Any[]
            out = @test_logs (:warn, r"1 of 8 chains were left out .*`stuck_reason = :low_mass`.*chain 3 \(") match_mode = :any run(
                t, [3]; observe = e -> (e.look === nothing || push!(looks, e.look); nothing))
            c = out.completion
            @test c.quorum_met && c.evidence_met && c.stop_reason === :evidence && c.stuck_chain_indices == [3]
            @test c.max_admitted_log_mass_gap == 25.0 && c.rhat < settings.rhat && c.rhat_all < settings.rhat
            left, kept = c.chains[3], c.chains[1]
            @test left.status === :stuck && left.stuck_reason === :low_mass && left.kept_draws >= c.cut
            @test left.reference_log_mass - left.log_mass ≈ 40 atol = 12
            @test left.reference_log_mass - left.log_mass > 4 * hypot(left.log_mass_se, left.reference_log_mass_se)
            @test !haskey(kept, :stuck_reason) && kept.log_mass isa Float64
            @test looks[end].low_mass == (3,) && looks[end].n_counted == C - 1
            @test occursin("stuck_reason = :low_mass", c.selection_warning)
            @test all(r -> maximum(abs, r.posterior_position) < 8, out.results)       # none from the second mode
            # the same draws and verdicts in two groups, stopped after a look, saved and resumed
            dir = mktempdir()
            hooks, _ = after_looks(1)
            e = refused(() -> run(t, [3]; threads = 2, checkpoint_dir = dir, hooks...))
            @test e isa WarmupHMC.CompletionQuorumError && e.outcome.completion.stop_reason === :stopped
            saved = driver.deserialize(joinpath(dir, driver.CHECKPOINT))
            @test saved.schema == 4 && !saved.finished && any(!iszero, saved.state.KF)
            function agrees(got)
                g = got.completion
                isequal(got.results, out.results) && isequal(g.chains, c.chains) && isequal(g.checks, c.checks) &&
                    (g.cut, g.rhat, g.rhat_all, g.ess_bulk) == (c.cut, c.rhat, c.rhat_all, c.ess_bulk)
            end
            resumed(dir; kw...) = call(driver.run_chart, driver.ChartProgress(nothing, nothing), [Xoshiro(i) for i in 1:C], t, 2;
                                       checkpoint_dir = dir, resume = true, kw...)
            @test agrees(resumed(dir))
            # a save from before 0.1.84 has neither log densities nor scores: they are evaluated once
            older = mktempdir()
            lacking = (:KF, :low_mass, :log_mass, :log_mass_se, :log_mass_ceiling)
            driver.atomic_serialize(joinpath(older, driver.CHECKPOINT),
                merge(saved, (; schema = 3, state = Base.structdiff(saved.state, NamedTuple{lacking}))))
            @test agrees(resumed(older))
            @test driver.deserialize(joinpath(older, driver.CHECKPOINT)).schema == 4
            # the finished save returns the same outcome without a step
            @test agrees(resumed(older))
            # a store that thins keeps each draw's log density beside it
            s = driver.deserialize(joinpath(older, driver.CHECKPOINT)).state
            K = settings.capacity
            @test all(s.KF[(i-1)*K+j] ≈ t.density(zeros(d), s.KS[:, (i-1)*K+j]) for i in 1:C for j in 1:s.kstored[i])
        end

        @testset "a run that must not end that way goes on" begin
            for (drop, far, kw) in ((0.0, [3, 6], (;)),                              # two modes of equal weight
                                    (40.0, [3], (; min_completed = C)),               # every chain is needed
                                    (40.0, [1, 2, 3, 6, 7], (;)),                     # fewer than half would remain
                                    (40.0, [3], (; max_admitted_log_mass_gap = Inf))) # switched off
                hooks, looks = after_looks(6)
                e = refused(() -> run(two_modes(d, drop), far; hooks..., kw...))
                @test e isa WarmupHMC.CompletionQuorumError && e.outcome.completion.stop_reason === :stopped
                @test length(looks) >= 6 && all(l -> l.rhat > 1.05, looks) && isempty(looks[end].low_mass)
                # An early look can leave some of five out: one whose error the draws do not give yet stays, counts
                # towards the half that must remain, and keeps R-hat high.
                @test all(l -> isempty(l.low_mass) || (length(far) > C ÷ 2 && l.low_mass ⊊ far && l.n_counted >= C ÷ 2), looks)
                @test !any(ch -> get(ch, :stuck_reason, nothing) === :low_mass, e.outcome.completion.chains)
            end
        end
    end
end
