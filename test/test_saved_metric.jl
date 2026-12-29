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
    @test fit.inverse_mass ≈ [1.0, 16.0] rtol = 1e-4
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

    # The coordinator exposes the searched steps and the first trajectories, which start at the stream's first round.
    # Replay both from their original counter and the fitted metric. A trajectory advances one leapfrog step a round
    # (learning in rounds): each chain's tree is pinned to the fitted metric, and run to its end from the coordinator's
    # state it gives the draw of the segment with that metric.
    seeds = Int64[111, 222, 333, 444]
    r, _ = PreWarmupHMC.online_coordinate(E, seeds, s0)
    @test r.phase == 3 && r.n_first_step > 0
    b = E.bindings
    fc = ext.online_frame_control(fit.control, E.inputs.effects, E.inputs.shared, E.inputs.form, E.inputs.data)
    R_fit, _, G_fit = b.frame_rows(permutedims(D), permutedims(GD), zeros(n), fc)
    @test fit.inverse_mass ≈ vec(std(R_fit; dims = 1) ./ std(G_fit; dims = 1)) rtol = 1e-12
    nuts = PreWarmupHMC.segment_online_nuts(t; max_depth = settings.max_depth)
    D_max = E.inputs.max_depth
    differs = false
    for c in eachindex(seeds)
        p = b.variates(seeds[c], 0, 1, 2, 0)[1][:, 1]
        step, _ = b.search_frame(p, s0.R[:, c], fit.inverse_mass, s0.metric_directions, s0.metric_variances, fc,
                                 ext.online_search_settings(E.inputs.target), exp(E.inputs.log_first_step),
                                 E.inputs.target, 220, 1e6, 1e-250, 1e-290)
        @test r.step[c] ≈ step
        args = (nuts, s0.R[:, c], s0.F[c], s0.G[:, c], r.step[c], fit.control, seeds[c], 1, 1)
        next = ext.segment_run(args...; inverse_mass = fit.inverse_mass)
        @test r.Tim[:, c] == fit.inverse_mass && r.Tcontrol[:, c] == fit.control && r.Tt[c] == 1 && r.Pn[c] == 0
        @test r.PR[:, c] == s0.R[:, c]
        # fresh, not merely zeros: since ReactiveKernelMethods 0.1.99 a tree says which coordinates its momenta are in
        @test r.Ttree[:, c] == ext.online_fresh_tree(size(r.Ttree, 1))
        tree = ext.online_tree_take(r.Ttree, c, size(r.R, 1))
        U = ext.online_unvec(r.TU[:, c], 2, size(r.TS, 1))
        v = b.variates(seeds[c], r.Tt[c], 1, 2, D_max)
        q, lp, g, steps = r.PR[:, c], r.PF[c], r.PG[:, c], 0
        while true
            out = ext.segment_advance(nuts, tree, v, 1, q, lp, g, r.step[c], r.Tim[:, c], U, r.TS[:, c],
                                      r.Tcontrol[:, c], D_max, 1000.0)
            tree, q, lp, g, steps = out.tree, copy(out.position), out.logdensity, copy(out.gradient), steps + 1
            if out.done
                @test q == next.positions[:, 1] && out.acceptance_rate == next.acceptance_rates[1]
                @test out.n_states == steps
                differs |= out.acceptance_rate != ext.segment_run(args...).acceptance_rates[1]
                break
            end
            steps < 2^D_max || error("chain $c's tree did not end")
        end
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
        groups = ([1, 3], [2, 4])
        r = PreWarmupHMC.online_join(E, r, [PreWarmupHMC.online_group(E, seeds, r, g) for g in groups], groups)
        r, grouped = PreWarmupHMC.online_coordinate(E, seeds, r)
        @test all(k -> isequal(serial[k], r[k]), ext.ONLINE_STATE)
        @test r.inverse_mass == fit.inverse_mass && r.control == fit.control && r.metric_applied == 2
        k = report.kept_count
        @test k == grouped.kept_count && report.kept_X[:, 1:k] == grouped.kept_X[:, 1:k]
        if k > 0
            kept += k
            for c in unique(report.kept_chain[1:k])
                j = findlast(==(c), report.kept_chain[1:k])
                @test report.kept_X[:, j] ≈ PreWarmupHMC.frame_value_and_gradient(t, fit.control, serial.R[:, c])[3]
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
    defaults = [1.0; PreWarmupHMC.chart_vector(PreWarmupHMC.Chart(wide))]
    refits = Ref(0)
    refit(X, G, w, chains, levels, previous) = (refits[] += 1; (defaults, zeros(7)))
    scorer = PreWarmupHMC.online_entries(wide; chains = 4, settings, bindings = (; maps.frame_rows, maps.sits, refit))
    W = randn(Xoshiro(23), dim, rows) .* collect(1:dim)
    W[2, :] .= 0.7
    GW = -W ./ (collect(1:dim) .^ 2)
    GW[4, :] .= 0.0
    wide_fit = PreWarmupHMC.draws_chart(scorer, W, GW; metric = :diagonal)
    @test refits[] == 1 && wide_fit.metric_usable == dim - 2
    @test !wide_fit.metric_valid[2] && wide_fit.inverse_mass[2] == 1 && wide_fit.frame_sd[2] == 0
    @test !wide_fit.metric_valid[4] && wide_fit.inverse_mass[4] == 1 && wide_fit.frame_sd[4] > 0
    expected = vec(std(W; dims = 2))
    expected[effects] .*= sqrt(2)
    @test wide_fit.frame_sd ≈ expected
    expected_mass = collect(Float64, 1:dim) .^ 2
    expected_mass[effects] .*= 2
    valid_cols = setdiff(1:dim, (2, 4))
    @test all(wide_fit.metric_valid[valid_cols]) && wide_fit.inverse_mass[valid_cols] ≈ expected_mass[valid_cols]

    # Zero gradients leave frame_sd intact and fall back cleanly to unit mass.
    zero_grad = PreWarmupHMC.draws_chart(scorer, W, zeros(size(W)); metric = :diagonal)
    @test zero_grad.metric_usable == 0 && !any(zero_grad.metric_valid)
    @test zero_grad.inverse_mass == ones(dim) && zero_grad.frame_sd ≈ expected

    # Tight frame coordinate (reusing `scorer`): no additive 1/n_eff floor.
    W_tight = copy(W)
    W_tight[2, :] .= randn(Xoshiro(24), rows)
    W_tight[3, :] .*= 0.01 / std(W_tight[3, :])
    GW_tight = -W_tight ./ (collect(1:dim) .^ 2)
    GW_tight[3, :] .= -W_tight[3, :] ./ 1e-4
    tight_fit = PreWarmupHMC.draws_chart(scorer, W_tight, GW_tight; metric = :diagonal)
    @test all(tight_fit.metric_valid)
    @test tight_fit.inverse_mass[3] ≈ 1e-4 rtol = 1e-12

    # Strongly correlated coordinates (p > n, reusing `scorer`): gradient-aware sd(r)/sd(g)
    # cuts held-out quadratic preconditioning loss far below position-only variance.
    rho = 0.98
    L2 = [1.0 0.0; rho sqrt(1 - rho^2)]
    inv2 = inv(L2 * L2')
    function make_corr(rng, m)
        Z = randn(rng, dim, m)
        X, GX = copy(Z), -copy(Z)
        for j in (1, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34)
            idx = [j, j + 1]
            X[idx, :] = L2 * Z[idx, :]
            GX[idx, :] = -inv2 * X[idx, :]
        end
        X, GX
    end
    W_tr, GW_tr = make_corr(Xoshiro(41), rows)
    W_te, GW_te = make_corr(Xoshiro(42), 128)
    fit_corr = PreWarmupHMC.draws_chart(scorer, W_tr, GW_tr; metric = :diagonal)
    fc_corr = ext.online_frame_control(fit_corr.control, scorer.draws_inputs.effects,
                                       scorer.draws_inputs.shared, scorer.draws_inputs.form,
                                       scorer.draws_inputs.data)
    R_tr, _, G_tr = maps.frame_rows(permutedims(W_tr), permutedims(GW_tr), zeros(rows), fc_corr)
    R_te, _, G_te = maps.frame_rows(permutedims(W_te), permutedims(GW_te), zeros(128), fc_corr)
    bm_loss(m) = mean(sum((R_te ./ sqrt.(m)' .+ G_te .* sqrt.(m)') .^ 2; dims = 2))
    @test all(fit_corr.metric_valid)
    @test fit_corr.inverse_mass ≈ vec(std(R_tr; dims = 1) ./ std(G_tr; dims = 1)) rtol = 1e-12
    @test bm_loss(fit_corr.inverse_mass) < 0.5 * bm_loss(fit_corr.frame_sd .^ 2)

    # Curved 2D banana on `training` / `E` (already compiled): a linear chart cannot remove
    # the quadratic ridge, so gradient-aware `inverse_mass` stays sharply below `frame_sd .^ 2`
    # and installs verbatim through `carried_start`.
    rng_c = Xoshiro(43)
    z1, z2 = randn(rng_c, n), randn(rng_c, n)
    x1, x2 = z1, z1 .^ 2 .+ 0.1 .* z2
    rc = (x2 .- x1 .^ 2) ./ 0.1
    D_c = vcat(x1', x2')
    GD_c = vcat((-x1 .+ 2 .* x1 .* rc ./ 0.1)', (-rc ./ 0.1)')
    fit_c = PreWarmupHMC.draws_chart(training, D_c, GD_c; metric = :diagonal)
    s_c = PreWarmupHMC.carried_start(E, fit_c)
    @test all(fit_c.metric_valid) && fit_c.inverse_mass[1] < 0.25 * fit_c.frame_sd[1]^2
    @test s_c.phase == 2 && s_c.metric_applied == 2 && s_c.inverse_mass == fit_c.inverse_mass

    # Constant, overflowing and underflowing positions or gradients do not corrupt their neighbours.
    R = [0.7 1e200 1e-200 -2.0 -2.0 -2.0 -2.0;
         0.7 -1e200 -1e-200 2.0 2.0 2.0 2.0;
         NaN NaN NaN NaN NaN NaN NaN]
    G = [0.5 0.5 0.5 0.3 1e200 1e-200 0.5;
         -0.5 -0.5 -0.5 0.3 -1e200 -1e-200 -0.5;
         NaN NaN NaN NaN NaN NaN NaN]
    mass, sd, valid = ext.online_frame_metric(R, G, [1.0, 0.5, 0.0], 1)
    @test valid == Bool[0, 0, 0, 0, 0, 0, 1] && mass[1:6] == ones(6) && mass[7] ≈ 4.0
    @test sd[1] == 0.0 && all(k -> sd[k] ≈ sqrt(8), 4:7)
    mass1, sd1, valid1 = ext.online_frame_metric(R, G, [1.0, 0.0, 0.0], 1)
    @test all(isone, mass1) && all(isnan, sd1) && !any(valid1)
end
