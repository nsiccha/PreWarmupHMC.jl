using ReactiveKernelMethods, Random

@testset "Fixed metric from saved draws" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    n = 64
    D = repeat([1.0 -1.0 1.0 -1.0; 4.0 4.0 -4.0 -4.0], 1, n ÷ 4) .* sqrt((n - 1) / n)
    GD = -D ./ [1.0, 16.0]
    calls = Ref(0)
    function density(g, x)
        calls[] += 1
        g[1], g[2] = -x[1], -x[2] / 16
        dot(g, x) / 2
    end
    prior(mu, ls, x) = (fill!(mu, 0); fill!(ls, 0); 0.0)
    pullback(out, x, cmu, cls, clambda) = fill!(out, 0)
    t = Target(["shared", "effect"], [2], [1.0], density, prior, pullback)
    settings = PreWarmupHMC.OnlineSettings(; chains = 4, window = 48, ess = 24, capacity = 128, look = 12, rhat = 1.05)
    E = PreWarmupHMC.online_entries(t; chains = 4, settings, groups = true)
    training = PreWarmupHMC.online_entries(t; chains = 4, settings, rows = 80)
    fit = PreWarmupHMC.draws_chart(training, D, GD; metric = :diagonal)
    @test calls[] == 0 && fit.used == n && fit.metric_usable == 2 && all(fit.metric_valid)
    @test fit.frame_sd ≈ [1, 4] rtol = 1e-4
    @test fit.inverse_mass ≈ ((n - 1) .* fit.frame_sd .^ 2 .+ 1) ./ n
    @test E.rows < n < training.rows
    s0 = PreWarmupHMC.carried_start(E, fit)
    @test calls[] == s0.n_model_evaluations == 4 && s0.phase == 2
    @test s0.inverse_mass == fit.inverse_mass && s0.metric_applied == 2
    @test s0.inverse_mass !== fit.inverse_mass && s0.control !== fit.control
    @test_throws ArgumentError PreWarmupHMC.draws_start(training, D, GD; metric = :unknown)
    @test_throws DimensionMismatch PreWarmupHMC.carried_start(E, merge(fit, (; inverse_mass = [2.0])))
    invalid = merge(fit, (; inverse_mass = [3.0, Inf], metric_valid = Bool[false, true]))
    rejected = PreWarmupHMC.carried_start(E, invalid)
    @test rejected.phase == 2 && rejected.metric_applied == 0 && rejected.inverse_mass == ones(2)

    # A bad chart drops even an otherwise usable diagonal. Cold and bare-control
    # starts after a scaled start must not inherit the previous call's metric.
    bad = merge(fit, (; control = zeros(length(fit.control))))
    @test isequal(PreWarmupHMC.carried_start(E, bad), PreWarmupHMC.online_start(E, fit.X0))
    unit = PreWarmupHMC.carried_start(E, fit.X0, fit.control)
    @test unit.phase == 2 && unit.inverse_mass == ones(2) && unit.metric_applied == 0

    # The coordinator exposes the searched steps and first pending trajectories.
    # Replay both from their original counter and the fitted metric.
    seeds = Int64[111, 222, 333, 444]
    r, _ = PreWarmupHMC.online_coordinate(E, seeds, s0)
    @test r.phase == 3 && r.n_first_step > 0
    b = E.bindings
    fc = ext.online_frame_control(fit.control, E.inputs.effects, E.inputs.shared, E.inputs.form, E.inputs.data)
    nuts = PreWarmupHMC.segment_online_nuts(t; max_depth = settings.max_depth)
    differs = false
    for c in eachindex(seeds)
        p = b.variates(seeds[c], 0, 1, 2, 0)[1][:, 1]
        step, _ = b.search_frame(p, s0.R[:, c], fit.inverse_mass, fc, ext.online_search_settings(E.inputs.target),
                                 exp(E.inputs.log_first_step), E.inputs.target, 220, 1e6, 1e-250, 1e-290)
        @test r.step[c] ≈ step
        args = (nuts, s0.R[:, c], s0.F[c], s0.G[:, c], r.step[c], fit.control, seeds[c], 1, 1)
        next = ext.segment_run(args...; inverse_mass = fit.inverse_mass)
        @test r.PR[:, c] == next.positions[:, 1] && r.Pacc[c] == next.acceptance_rates[1]
        differs |= r.Pacc[c] != ext.segment_run(args...).acceptance_rates[1]
    end
    @test differs

    # Resume serially and as two groups. Each batch must return the same
    # draws in model coordinates, including when a pending trajectory crosses it.
    chart = PreWarmupHMC.chart_from_vector(fit.control[2:end], 1, 1)
    serial = s0
    kept = 0
    for batch in 1:500
        previous = serial
        serial, report = PreWarmupHMC.online_step(E, seeds, previous)
        if batch == 2
            @test isequal(PreWarmupHMC.online_step(E, seeds, deepcopy(previous)), (serial, report))
        end
        for mask in (Bool[1, 0, 1, 0], Bool[0, 1, 0, 1])
            part = PreWarmupHMC.online_group(E, seeds, r, mask)
            r = PreWarmupHMC.online_absorb(E, r, part, mask)
        end
        r, grouped = PreWarmupHMC.online_coordinate(E, seeds, r)
        @test all(k -> isequal(serial[k], r[k]), ext.ONLINE_STATE)
        @test r.inverse_mass == fit.inverse_mass && r.control == fit.control && r.metric_applied == 2
        k = report.kept_count
        @test k == grouped.kept_count && report.kept_X[:, 1:k] == grouped.kept_X[:, 1:k]
        if k > 0
            kept += k
            for c in unique(report.kept_chain[1:k])
                j = findlast(==(c), report.kept_chain[1:k])
                @test report.kept_X[:, j] ≈ PreWarmupHMC.frame_to_model(t, chart, serial.R[:, c])
            end
        end
        report.finished && break
    end
    @test serial.phase == 4 && kept > 0 && serial.n_first_step > 0
    @test s0.phase == 2 && all(isnan, s0.log_step) && all(iszero, s0.next_t)

    # More coordinates than draws, effects on both sides of the shared coordinate.
    # A refit retaining every default still needs the residual scale in frame order.
    dim, rows = 35, 32
    effects = setdiff(1:dim, 3)
    wide = Target(string.(1:dim), effects, ones(dim-1), (g, x) -> error("unneeded density"), prior, pullback)
    maps = ext.online_chart_maps(wide, PreWarmupHMC.EffectChartFamily(); data = (;))
    defaults = PreWarmupHMC.online_control(wide, PreWarmupHMC.Chart(wide))
    refits = Ref(0)
    refit(X, G, w, levels, previous) = (refits[] += 1; (defaults, zeros(7)))
    scorer = PreWarmupHMC.online_entries(wide; chains = 4, settings, bindings = (; maps.frame_rows, maps.sits, refit))
    W = randn(Xoshiro(23), dim, rows) .* collect(1:dim)
    W[2, :] .= 0.7
    wide_fit = PreWarmupHMC.draws_chart(scorer, W, zeros(size(W)); metric = :diagonal)
    @test refits[] == 1 && wide_fit.metric_usable == dim - 1
    @test !wide_fit.metric_valid[2] && wide_fit.inverse_mass[2] == 1 && wide_fit.frame_sd[2] == 0
    expected = vec(std(W; dims = 2))
    expected[effects] .*= sqrt(2)
    @test wide_fit.frame_sd ≈ expected

    # Constant, overflowing and underflowing variances do not corrupt their neighbours.
    R = [0.7 1e200 1e-200 -2.0; 0.7 -1e200 -1e-200 2.0; NaN NaN NaN NaN]
    mass, sd, valid = ext.online_frame_metric(R, [1.0, 0.5, 0.0], 1)
    @test valid == Bool[0, 0, 0, 1] && mass[1:3] == ones(3) && sd[4] ≈ sqrt(8)
    @test all(isone, first(ext.online_frame_metric(R, [1.0, 0.0, 0.0], 1)))
end
