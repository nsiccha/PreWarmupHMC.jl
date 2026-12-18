# Native workspace type sharing across models, cell sets, dimensions, row counts and chart families:
# Target(built, plan; cells) and the native entry bindings must keep model-specific PreparedSampler/PreparedQuery
# types, hand-written closure types, and chart-family types out of ReactiveKernelMethods JuliaWorkspace signatures.
using Test, LinearAlgebra, Random
using PreWarmupHMC, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelMethods

isdefined(@__MODULE__, :CENTRE_MODEL) || include("centre_model.jl")

const SPEC_MODEL_A = @rkppl begin
    mu ~ Normal(0.0, 2.0)
    log_sigma ~ Normal(0.0, 1.0)
    sigma = exp(log_sigma)
    z[axes(y, 1)] .~ Normal.(mu, sigma)
    y .~ Normal.(z, 0.5)
end

const SPEC_MODEL_B = @rkppl begin
    mu ~ Normal(0.0, 2.0)
    slope ~ Normal(0.0, 1.0)
    log_sigma ~ Normal(0.0, 1.0)
    log_obs ~ Normal(-0.5, 0.5)
    sigma = exp(log_sigma)
    obs_sd = exp(log_obs)
    loc = mu .+ slope .* x
    z[axes(y, 1)] .~ Normal.(loc, sigma)
    y .~ Normal.(z, obs_sd)
end

function spec_hand_target(::Val{tag}, J::Int, p::Int; constant_prior::Bool) where tag
    d = p + J
    names = vcat(["theta[$k]" for k in 1:p], ["eff[$j]" for j in 1:J])
    effects = collect(p + 1:d)
    form = ones(Float64, J)
    if constant_prior
        density = (g, x) -> begin
            fill!(g, 0.0)
            lp = 0.0
            for k in 1:p
                lp -= 0.5 * x[k]^2; g[k] = -x[k]
            end
            for j in 1:J
                i = p + j; z = x[i] - 0.1 * x[1] - Float64(tag) * 0.01
                lp -= 0.5 * z^2; g[i] = -z; g[1] += 0.1 * z
            end
            lp
        end
        prior = (mu, ls, x) -> (fill!(mu, 0.0); fill!(ls, 0.0); 0.0)
        pullback = (out, x, cmu, cls, clambda) -> (fill!(out, 0.0); nothing)
        return Target(names, effects, form, density, prior, pullback)
    else
        density = (g, x) -> begin
            fill!(g, 0.0)
            lp = 0.0
            for k in 1:p
                lp -= 0.5 * x[k]^2; g[k] = -x[k]
            end
            m = x[1]; s = exp(0.2 * x[2])
            for j in 1:J
                i = p + j; z = (x[i] - m) / s
                lp -= 0.5 * z^2 + 0.2 * x[2]
                g[i] = -z / s; g[1] += z / s; g[2] += 0.2 * (z^2 - 1.0)
            end
            lp
        end
        prior = (mu, ls, x) -> (fill!(mu, x[1]); fill!(ls, 0.2 * x[2]); 0.0)
        pullback = (out, x, cmu, cls, clambda) -> (fill!(out, 0.0); out[1] = sum(cmu); out[2] = 0.2 * sum(cls); nothing)
        return Target(names, effects, form, density, prior, pullback)
    end
end

function spec_draws(t::Target, M::Int; seed::Int = 11)
    rng = Xoshiro(seed)
    d = length(t.names)
    D = 0.25 * randn(rng, d, M)
    GD = zeros(d, M)
    g = zeros(d)
    for k in 1:M
        t.density(g, D[:, k])
        GD[:, k] .= g
    end
    D, GD
end

@testset "native workspace specialization sharing" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    rng = Xoshiro(314)
    y1 = randn(rng, 5)
    x2 = collect(range(-1.0, 1.0; length = 6))
    y2 = 0.4 .* x2 .+ randn(rng, 6)

    b1 = SPEC_MODEL_A() | (; y = y1)
    p1 = b1 isa ReactiveKernelsPPL.StructuralPlan ? b1 : bind_data(b1)
    k1 = build_kernel(p1)
    b2 = SPEC_MODEL_B(; x = x2) | (; y = y2)
    p2 = b2 isa ReactiveKernelsPPL.StructuralPlan ? b2 : bind_data(b2)
    k2 = build_kernel(p2)

    t1_plain = Target(k1, p1; cells = (; z = (; location = 0.0, log_scale = 0.0, target = 1.0)))
    t1_brm = Target(k1, p1; cells = (; z = (; location = :mu, log_scale = :log_sigma, target = 1.0)))
    t2_plain = Target(k2, p2; cells = (; z = (; location = 0.0, log_scale = 0.0, target = 1.0)))
    t2_brm = Target(k2, p2; cells = (; z = (; location = :loc, log_scale = :log_sigma, target = 1.0)),
                    noise_log_scale = :log_obs)

    # Distinct @rkppl models share identical Target types (no PreparedSampler/PreparedQuery type parameters).
    @test typeof(t1_plain) === typeof(t2_plain)
    @test typeof(t1_brm) === typeof(t2_brm)
    @test t1_plain.density isa PreWarmupHMC.PreparedSamplerDensity
    @test t1_plain.prior isa PreWarmupHMC.ConstantPrior
    @test t1_plain.pullback isa PreWarmupHMC.ZeroPullback
    @test t1_brm.prior isa PreWarmupHMC.PreparedQueryPrior
    @test t1_brm.pullback isa PreWarmupHMC.PreparedQueryPullback

    # Distinct @rkppl models with centre features (including multi-level) also share identical Target types.
    bc1 = CENTRE_MODEL(; noise = 0.3) | (; y = [0.2, -0.4, 0.1])
    pc1 = bc1 isa ReactiveKernelsPPL.StructuralPlan ? bc1 : bind_data(bc1)
    tc1 = Target(build_kernel(pc1), pc1;
                 cells = (; z = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true,
                                 centre_features = (:bend,))))
    bc2 = LEVEL_CENTRE_MODEL(; k = 2, m = 2, n = 3) | (; u = [0.1, -0.2], v = [0.3, -0.1], y = [0.2, -0.4, 0.1])
    pc2 = bc2 isa ReactiveKernelsPPL.StructuralPlan ? bc2 : bind_data(bc2)
    tc2 = Target(build_kernel(pc2), pc2;
                 cells = (; a = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true),
                            b = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true,
                                   centre_features = (:lift_b,)),
                            z = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true,
                                   centre_features = (:lift_z,))))
    @test typeof(tc1) === typeof(tc2)
    @test tc1.centres.values! isa PreWarmupHMC.PreparedCentreValues
    @test tc1.centres.pullback! isa PreWarmupHMC.PreparedCentrePullback

    # Hand-written closure Targets with distinct closure types, dimensions, row counts, and chart families
    # still share identical outer entry workspace types with each other and with @rkppl Targets.
    hA = spec_hand_target(Val(1), 5, 2; constant_prior = true)
    hB = spec_hand_target(Val(2), 7, 3; constant_prior = false)
    @test typeof(hA) !== typeof(hB)
    @test typeof(hA) !== typeof(t1_plain)

    mksettings(t) = PreWarmupHMC.default_settings(t; chains = 2, capacity = 64, ess = 16.0, rhat = 1.05,
                                                  segment = 4, max_depth = 4)
    E_eff_1 = PreWarmupHMC.online_entries(t1_plain; chains = 2, settings = mksettings(t1_plain),
                                          family = PreWarmupHMC.EffectChartFamily(), rows = 64)
    E_eff_2 = PreWarmupHMC.online_entries(t2_brm; chains = 2, settings = mksettings(t2_brm),
                                          family = PreWarmupHMC.EffectChartFamily(), rows = 80)
    E_eff_h = PreWarmupHMC.online_entries(hB; chains = 2, settings = mksettings(hB),
                                          family = PreWarmupHMC.EffectChartFamily(), rows = 64)
    E_few_1 = PreWarmupHMC.online_entries(t1_brm; chains = 2, settings = mksettings(t1_brm),
                                          family = PreWarmupHMC.FewChartFamily(4), rows = 64)
    E_few_2 = PreWarmupHMC.online_entries(t2_brm; chains = 2, settings = mksettings(t2_brm),
                                          family = PreWarmupHMC.FewChartFamily(4), rows = 64)
    E_few_h = PreWarmupHMC.online_entries(hA; chains = 2, settings = mksettings(hA),
                                          family = PreWarmupHMC.FewChartFamily(4), rows = 64)

    for (E, t, M) in ((E_eff_1, t1_plain, 48), (E_eff_2, t2_brm, 48), (E_eff_h, hB, 48),
                      (E_few_1, t1_brm, 48), (E_few_2, t2_brm, 48), (E_few_h, hA, 48))
        D, GD = spec_draws(t, M)
        fit = PreWarmupHMC.draws_chart(E, D, GD; metric = :diagonal)
        @test fit.used == M && fit.control[1] == 1.0 && all(isfinite, fit.control)
        fr = PreWarmupHMC.frame_draws(E, fit.control, D)
        @test fr.holds && size(fr.R) == size(D) && all(isfinite, fr.R)
        fit_u = PreWarmupHMC.draws_chart(E, D, GD; metric = :unit)
        @test isequal(fit_u.control, fit.control)
        # Verify frame_draws matches the plain Julia Effects chart map on EffectChartFamily.
        if E === E_eff_1 || E === E_eff_2 || E === E_eff_h
            chart = PreWarmupHMC.chart_from_vector(fit.control[2:end], length(t.effects), length(t.shared))
            want_R = reduce(hcat, [PreWarmupHMC.model_to_frame(t, chart, D[:, i]) for i in 1:M])
            @test maximum(abs.(fr.R .- want_R)) < 1e-12
        end
    end

    # Outer chart/frame/start/carried entry workspaces share exact concrete typeof(ws) across every model,
    # cell set, dimension, row count, and chart family.
    all_entries = (E_eff_1, E_eff_2, E_eff_h, E_few_1, E_few_2, E_few_h)
    for field in (:draws_prepared, :scaled_draws_prepared, :frame_prepared, :start_prepared, :carried_prepared)
        ref_type = typeof(getproperty(E_eff_1, field).workspace)
        for E in all_entries
            @test typeof(getproperty(E, field).workspace) === ref_type
        end
    end

    # Inner refit and map workspaces share exact typeof(ws) across models, cell sets, dims, and row counts.
    eff_refit_type = typeof(ext.entry_part(E_eff_1, :refit, :binding).refit.state.prepared[64].workspace)
    @test typeof(ext.entry_part(E_eff_2, :refit, :binding).refit.state.prepared[64].workspace) === eff_refit_type
    @test typeof(ext.entry_part(E_eff_h, :refit, :binding).refit.state.prepared[64].workspace) === eff_refit_type
    for map_kind in (:frame_rows, :sits)
        eff_map_type = typeof(ext.entry_part(E_eff_1, :maps, :binding).frame_rows.maps.prepared[(map_kind, 64)].workspace)
        @test typeof(ext.entry_part(E_eff_2, :maps, :binding).frame_rows.maps.prepared[(map_kind, 80)].workspace) === eff_map_type
        @test typeof(ext.entry_part(E_eff_h, :maps, :binding).frame_rows.maps.prepared[(map_kind, 64)].workspace) === eff_map_type
    end

    few_refit_type = typeof(ext.entry_part(E_few_1, :refit, :binding).refit.state.prepared[64].workspace)
    @test typeof(ext.entry_part(E_few_2, :refit, :binding).refit.state.prepared[64].workspace) === few_refit_type
    @test typeof(ext.entry_part(E_few_h, :refit, :binding).refit.state.prepared[64].workspace) === few_refit_type
    for map_kind in (:frame_rows, :sits)
        few_map_type = typeof(ext.entry_part(E_few_1, :maps, :binding).frame_rows.maps.prepared[(map_kind, 64)].workspace)
        @test typeof(ext.entry_part(E_few_2, :maps, :binding).frame_rows.maps.prepared[(map_kind, 64)].workspace) === few_map_type
        @test typeof(ext.entry_part(E_few_h, :maps, :binding).frame_rows.maps.prepared[(map_kind, 64)].workspace) === few_map_type
    end

    # Lazy EffectChartRefit: scoring 48 draws with rows=200 prepares only the power-of-two bucket 64, never 200.
    E_lazy = PreWarmupHMC.online_entries(t1_plain; chains = 2, settings = mksettings(t1_plain),
                                         family = PreWarmupHMC.EffectChartFamily(), rows = 200)
    D48, GD48 = spec_draws(t1_plain, 48)
    fit_lazy = PreWarmupHMC.draws_chart(E_lazy, D48, GD48; metric = :diagonal)
    @test fit_lazy.used == 48 && fit_lazy.control[1] == 1.0
    @test !ext.entry_built(E_lazy, :bindings, :binding)
    lazy_keys = sort!(collect(keys(ext.entry_part(E_lazy, :refit, :binding).refit.state.prepared)))
    @test lazy_keys == [64]
    # So does the few-directions chart's (0.1.49): it reads the 48 weighted rows padded to 64, not the 200.
    E_lazy_few = PreWarmupHMC.online_entries(t1_brm; chains = 2, settings = mksettings(t1_brm),
                                             family = PreWarmupHMC.FewChartFamily(4), rows = 200)
    D48b, GD48b = spec_draws(t1_brm, 48)
    fit_lazy_few = PreWarmupHMC.draws_chart(E_lazy_few, D48b, GD48b; metric = :diagonal)
    @test fit_lazy_few.used == 48 && fit_lazy_few.control[1] == 1.0
    @test sort!(collect(keys(ext.entry_part(E_lazy_few, :refit, :binding).refit.state.prepared))) == [64]

    # Opt-in refit threading (0.1.34) preserves exact workspace types and matches single-threaded refit.
    E_thr = PreWarmupHMC.online_entries(t1_plain; chains = 2, settings = mksettings(t1_plain),
                                        family = PreWarmupHMC.EffectChartFamily(), rows = 200, refit_tasks = 2)
    fit_thr = PreWarmupHMC.draws_chart(E_thr, D48, GD48; metric = :diagonal)
    @test typeof(E_thr.scaled_draws_prepared.workspace) === typeof(E_lazy.scaled_draws_prepared.workspace)
    @test typeof(ext.entry_part(E_thr, :refit, :binding).refit) === typeof(ext.entry_part(E_lazy, :refit, :binding).refit)
    @test fit_thr.control ≈ fit_lazy.control rtol = 1e-11 atol = 1e-12
    @test fit_thr.inverse_mass ≈ fit_lazy.inverse_mass rtol = 1e-11 atol = 1e-12

    # NUTS segment, ReactiveOnlineNUTS, and step-size search bind their gradient oracles via bind_julia_oracle
    # and share identical workspace types across distinct targets and chart families.
    nuts_eff = PreWarmupHMC.segment_online_nuts(t1_plain; max_depth = 4, family = PreWarmupHMC.EffectChartFamily())
    nuts_few = PreWarmupHMC.segment_online_nuts(t2_brm; max_depth = 4, family = PreWarmupHMC.FewChartFamily(4))
    for rank in (0, 2)
        p_eff = ext.segment_prepared(nuts_eff, 4, rank)
        p_few = ext.segment_prepared(nuts_few, 4, rank)
        @test p_eff.oracle isa ReactiveKernelMethods._BoundJuliaOracle
        @test p_few.oracle isa ReactiveKernelMethods._BoundJuliaOracle
        @test typeof(p_eff.native) === typeof(p_few.native)
        # The one-leapfrog-step NUTS the entries run binds its oracle the same way, so its prepared type is shared too.
        a_eff = ext.advance_prepared(nuts_eff, rank)
        a_few = ext.advance_prepared(nuts_few, rank)
        @test a_eff.oracle isa ReactiveKernelMethods._BoundJuliaOracle
        @test typeof(a_eff) === typeof(a_few)
    end

    rnuts_1 = PreWarmupHMC.reactive_online_nuts(t1_plain; max_depth = 4)
    rnuts_2 = PreWarmupHMC.reactive_online_nuts(t2_brm; max_depth = 4)
    @test rnuts_1.oracle isa ReactiveKernelMethods._BoundJuliaOracle
    @test rnuts_2.oracle isa ReactiveKernelMethods._BoundJuliaOracle
    @test typeof(rnuts_1.native) === typeof(rnuts_2.native)

    srch_eff = ext.online_native_search(t1_plain, nuts_eff.frame, nuts_eff.control_length, 2)
    srch_few = ext.online_native_search(t2_brm, nuts_few.frame, nuts_few.control_length, 2)
    @test srch_eff.oracle isa ReactiveKernelMethods._BoundJuliaOracle
    @test srch_few.oracle isa ReactiveKernelMethods._BoundJuliaOracle
    @test typeof(srch_eff.ws) === typeof(srch_few.ws)

    # Every native step/group/coordinate binding in `E.bindings` shares identical concrete types across distinct
    # @rkppl models, hand-written closures, cell sets, dimensions, row counts, and chart families.
    ref_bindings_type = typeof(E_eff_1.bindings)
    for E in all_entries
        @test typeof(E.bindings) === ref_bindings_type
    end
end
