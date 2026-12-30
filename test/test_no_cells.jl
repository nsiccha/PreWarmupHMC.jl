# A model without cells: only shared parameters, no effects (J = 0), such as a pooled
# regression. `online_rkppl_model` and `Target` take `cells = (;)`, the chart is the shared values' Gaussian alone,
# and the entries run to their end and emit as with effects. Every emitted entry, compiled and called beside the
# native one through every phase, is compared in bench/online_entries_check.jl (`entries_cpp(; J = 0)`).
using ReactiveKernelsCpp
using Random, Statistics
using ReactiveKernelMethods

@testset "a model without cells" begin
    poisreg = @rkppl begin
        a ~ Normal(0.0, 5.0)
        b ~ Normal(0.0, 1.0)
        y .~ Poisson.(exp.(a .+ b .* x))
    end
    x, y = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], [1, 2, 2, 4, 5, 8, 11, 17]
    plan = poisreg(; x) | (; y)
    built = build_kernel(plan)

    # The posterior's means, standard deviations and correlation by quadrature on a fine grid.
    lnorm(v, m, s) = -0.5 * ((v - m) / s)^2
    as, bs = range(-2, 2.5; length = 901), range(-0.5, 1.5; length = 801)
    lp = [lnorm(a, 0, 5) + lnorm(b, 0, 1) + sum(i -> y[i] * (a + b * x[i]) - exp(a + b * x[i]), eachindex(y))
          for a in as, b in bs]
    w = exp.(lp .- maximum(lp))
    w ./= sum(w)
    ref_mean = [sum(w .* as), sum(w .* bs')]
    ref_sd = [sqrt(sum(w .* (as .- ref_mean[1]) .^ 2)), sqrt(sum(w .* (bs' .- ref_mean[2]) .^ 2))]
    ref_cor = sum(w .* (as .- ref_mean[1]) .* (bs' .- ref_mean[2])) / prod(ref_sd)

    model = PreWarmupHMC.online_rkppl_model(built, plan; cells = (;))
    @test model.names == ["a", "b"] && isempty(model.effects) && model.shared == [1, 2] && isempty(model.form)
    t = PreWarmupHMC.Target(built, plan; cells = (;))
    @test isempty(t.effects) && t.shared == [1, 2]
    # `nothing`, as BayesianRegressionModels' rk_centering_cells gives for a model without cells, means the same
    model_n = PreWarmupHMC.online_rkppl_model(built, plan; cells = nothing)
    @test model_n.names == model.names && isempty(model_n.effects) && model_n.shared == model.shared
    t_n = PreWarmupHMC.Target(built, plan; cells = nothing)
    @test isempty(t_n.effects) && t_n.shared == t.shared

    EXT_NC = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    field(name) = findfirst(==(name), EXT_NC.ONLINE_TRACE_FIELDS)
    # online_rkppl_model defines the model's functions at run time, which this testset's code cannot call: the entries
    # run in the latest world.
    Base.invokelatest() do
        chains = 4
        settings = PreWarmupHMC.default_settings(model; chains)
        @test PreWarmupHMC.default_family(model) isa PreWarmupHMC.EffectChartFamily
        # the dataset's inputs: no effects, and the control of the model's own coordinates (flag, m, L = I)
        inputs = PreWarmupHMC.online_entry_inputs(model, settings)
        @test isempty(inputs.step.effects) && inputs.step.shared == [1, 2]
        @test inputs.step.default_control == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        for source in (model, t)
            E = PreWarmupHMC.online_entries(source; chains, settings)
            X0 = 2 .* rand(Xoshiro(1), 2, chains) .- 1
            seeds = collect(Int64, 1000 .+ (1:chains))
            s = PreWarmupHMC.online_start(E, X0)
            kept, refits, calls = Matrix{Float64}[], 0, 0
            while calls < 2000
                s, r = PreWarmupHMC.online_step(E, seeds, s)
                calls += 1
                push!(kept, r.kept_X[:, 1:r.kept_count])
                # a refit's trace: the shared values' loss, and NaN for the effects' losses and spreads (there are none)
                if !isnan(r.trace[field("population_loss_max")])
                    refits += 1
                    @test all(isnan, r.trace[field.(["effect_loss_max", "effect_loss_median", "rho_min", "rho_max"])])
                end
                r.finished && break
            end
            K = reduce(hcat, kept)
            @test s.status == 0 && !s.stopped && refits > 0
            # a chart was learned: flag, m (2) and L (2 x 2)
            @test s.next_control[1] == 1.0 && length(s.next_control) == 7
            @test all(abs.(vec(mean(K; dims = 2)) .- ref_mean) .< 0.3 .* ref_sd)
            @test all(abs.(vec(std(K; dims = 2)) ./ ref_sd .- 1) .< 0.2)
            @test abs(cor(K[1, :], K[2, :]) - ref_cor) < 0.1
            # tomorrow's run starts from today's chart
            @test PreWarmupHMC.carried_start(E, X0, s.next_control, log.(s.step)).phase == 2
        end
        # The entries emit as with effects (the start entry here; every entry in bench/online_entries_check.jl).
        Ec = PreWarmupHMC.online_entries(model; chains, settings, prepare = false)
        @test !isempty(string(ReactiveKernelMethods.cpp_source(Ec.start; bindings = (; vg_model = Ec.bindings.vg_model))))
        @test !isempty(string(ReactiveKernelMethods.cpp_source(Ec.entry_inputs; bindings = Ec.entry_inputs_bindings)))
    end
end
