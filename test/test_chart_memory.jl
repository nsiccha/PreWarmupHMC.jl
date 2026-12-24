using Test, Random, LinearAlgebra, PreWarmupHMC, ReactiveKernelMethods

# Independent Gaussian effects conditional on the first shared coordinates.
# A common mode in the shared block exercises the non-diagonal factor too.
function wide_gaussian(p, J)
    function density(g, x)
        g .= .-x
        total = sum(view(x, 1:p))
        common = total * 5 / (6p)
        g[1:p] .+= common
        lp = -0.5 * dot(x, x) + 0.5 * total * common
        for j in 1:J
            r = x[p + j] - x[j]
            lp += 0.5 * x[p + j]^2 - 8r^2
            g[p + j] = -16r
            g[j] += 16r
        end
        lp
    end
    prior(mu, ls, x) = (fill!(mu, 0.0); fill!(ls, 0.0); 0.0)
    pullback(out, x, cmu, cls, clambda) = (fill!(out, 0.0); nothing)
    Target(string.(1:p+J), p+1:p+J, ones(J), density, prior, pullback; coupled = trues(J))
end

@testset "chart storage before entry construction" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    P = PreWarmupHMC
    C = 16
    for (p, J) in ((64, 3), (65, 0), (65, 3), (8_000, 700))
        t = wide_gaussian(p, J)
        m = P.chart_memory(t; chains = C, memory_limit_bytes = 16 * 2^30)
        @test m.fits
        @test m.estimated_bytes == m.chart_bytes + m.store_bytes + m.workspace_bytes + m.window_bytes + m.refit_bytes
        @test m.estimated_bytes <= m.memory_limit_bytes
        @test m.rows == min(16_000, m.feasible_rows)
        @test m.minimum_rows == 2 * C * 5 + m.min_rows
        for F in (0, 4)
            init, minimum = ext.few_chart_level_sizes(J, p, 8, F, F, 1)
            @test minimum == 2 * (1 + F + min(J, 8))
            if p <= 64
                @test length(init) == 1 + 2J + J * min(8, J) + J*p + p + p*p + (F == 0 ? 0 : 2 + J*F)
            else
                @test length(init) <= 3 + 10J + J*F + 64*(J+p) + 11p
            end
            init[1] = 1.0
            @test ext.few_control_valid_features(init, J, p, F)
            c = ext.few_control_unpack_features(init, J, min(J, 8), p, F)
            @test ext.few_control_pack_features(init, c...) == init
            if p > 64
                init[end-p+1] = 0.0
                @test !ext.few_control_valid_features(init, J, p, F)
            end
        end
        # The estimate for one fewer byte must never silently truncate a
        # requested size. Automatic selection may shrink by exactly one row.
        limit = m.fixed_bytes + 512 * m.bytes_per_row
        E = P.online_entries(t; chains = C, memory_limit_bytes = limit)
        @test E.rows == 512 && E.memory.estimated_bytes == limit
        @test E.inputs.min_rows == m.min_rows && length(E.inputs.default_control) == m.control_length
        @test isempty(getfield(E, :built))
        @test P.chart_memory(t; chains = C, memory_limit_bytes = limit - 1).rows == 511
        @test !P.chart_memory(t; chains = C, memory_limit_bytes = limit - 1, saved_rows = 512).fits
        settings = P.default_settings(t; chains = C, window = 512)
        @test P.online_entries(t; chains = C, settings, memory_limit_bytes = limit).rows == 512
        @test_throws ArgumentError P.online_entries(t; chains = C, settings, memory_limit_bytes = limit - 1)
        @test_throws ArgumentError P.online_entries(t; chains = C, rows = 512, memory_limit_bytes = limit - 1)
        floor = m.fixed_bytes + m.minimum_rows * m.bytes_per_row
        @test P.chart_memory(t; chains = C, memory_limit_bytes = floor).rows == m.minimum_rows
        @test_throws ArgumentError P.online_entries(t; chains = C, memory_limit_bytes = floor - 1)
        @test P.chart_memory(t; chains = C, groups = true).fixed_bytes > m.fixed_bytes
        @test_throws ArgumentError P.online_entries(t; chains = C, memory_limit_bytes = 0)
    end
end

@testset "projected location, shared factor and held-out losses" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    rng = Xoshiro(17)
    p, J, K, N, n = 70, 3, 2, 512, 96
    d = p + J
    t = wide_gaussian(p, J)
    T = randn(rng, N+n, p) .+ sqrt(5/p) .* randn(rng, N+n)
    X = hcat(T, T[:, 1:J] + 0.25randn(rng, N+n, J))
    GX = similar(X)
    lp = [t.density(view(GX, i, :), view(X, i, :)) for i in axes(X, 1)]
    methods = ext.few_methods(t; directions = K, rows = N)
    w = ones(N)
    c, _ = ext.few_refit(methods, X[1:N, :], GX[1:N, :], w, ext.few_omega(J, J))
    @test size(c.B) == (p + J, J) && size(c.Lp) == (p, 10)
    @test any(!=(1.0), c.Lp[1:8, end])
    control = ext.few_control_pack_features(ext.online_default_control(t, PreWarmupHMC.FewChartFamily(K)),
                                            c.dl, c.UF, c.e, c.B, c.m, c.Lp, c.DF)
    @test ext.few_control_valid(control, J, p)
    @test ext.few_chart_of(control, J, K, p).B == c.B
    R, G = zeros(n, d), zeros(n, d)
    for i in 1:n
        r = ext.few_inverse(methods, c, X[N+i, :])
        u = ext.few_frame(methods, c, r)
        @test u.x ≈ X[N+i, :] atol = 1e-10
        R[i, :], G[i, :] = r, u.g
    end
    baseline = ext.online_diagonal_fit(X[1:N, :], GX[1:N, :], w)
    loss = ext.online_diagonal_loss(X[N+1:end, :], GX[N+1:end, :], trues(n), baseline..., t.effects, t.shared)
    candidate = ext.online_new_draw_loss(R, G, trues(n), t.effects, t.shared)
    @test all(candidate .< loss)
    r = R[1, :]
    u = ext.few_frame(methods, c, r)
    jac = zeros(d, d)
    for i in 1:d
        h = zeros(d)
        h[i] = 1e-6
        a, b = ext.few_frame(methods, c, r + h), ext.few_frame(methods, c, r - h)
        @test u.g[i] ≈ (a.f - b.f) / 2e-6 atol = 2e-7
        jac[:, i] .= (a.x - b.x) / 2e-6
    end
    @test u.f - u.lp ≈ logabsdet(jac)[1] atol = 1e-7
    # Row maps use the inverse transpose when carrying gradients out of the frame.
    maps = ext.online_chart_maps(t, PreWarmupHMC.FewChartFamily(K); data = (;))
    fc = ext.online_frame_control(control, t.effects, t.shared, t.form, (;))
    rr, f, gg = maps.frame_rows(X[N+1:end, :], GX[N+1:end, :], lp[N+1:end], fc)
    @test rr ≈ R && gg ≈ G
    x, g, l = maps.model_rows(rr, gg, f, fc)
    @test x ≈ X[N+1:end, :] && g ≈ GX[N+1:end, :] && l ≈ lp[N+1:end]

    # Carry the fit to independent posterior positions. Only the step sizes
    # adapt. Reach the kept stream and check the whole prepared sampler.
    C = 4
    E = PreWarmupHMC.online_entries(t; chains = C, family = PreWarmupHMC.FewChartFamily(K), rows = N)
    fit = PreWarmupHMC.draws_chart(E, permutedims(X[1:N, :]), permutedims(GX[1:N, :]); metric = :diagonal)
    @test fit.used == N && fit.metric_usable == d
    starts = merge(fit, (; X0 = permutedims(X[N+1:N+C, :])))
    state = PreWarmupHMC.carried_start(E, starts)
    @test state.phase == 2 && state.learned && state.metric_applied == d
    seeds = Int64[111, 222, 333, 444]
    for _ in 1:32
        state, _ = PreWarmupHMC.online_step(E, seeds, state)
        sum(state.kept) > 0 && break
    end
    @test sum(state.kept) > 0 && all(isfinite, state.X)
    @test state.control == fit.control && state.inverse_mass == fit.inverse_mass
    @test Base.summarysize((E, state)) <= E.memory.estimated_bytes
end

@testset "empty effects and capped projections" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    rng = Xoshiro(83)
    p, N = 72, 192
    for J in (0, 68)
        t = wide_gaussian(p, J)
        methods = ext.few_methods(t; directions = 0, rows = N)
        T = randn(rng, N, p) .+ sqrt(5/p) .* randn(rng, N)
        X = hcat(T, T[:, 1:J] + 0.25randn(rng, N, J))
        GX = similar(X)
        for i in axes(X, 1)
            t.density(view(GX, i, :), view(X, i, :))
        end
        c, _ = ext.few_refit(methods, X, GX, ones(N), ext.few_omega(J, min(J, 8)))
        @test size(c.B) == (p + J, min(J, 64))
        if J == 0
            c.m[1] = -1.0 # a shared mean can equal the feature header
        end
        control = ext.few_control_pack_features(ext.online_default_control(t, PreWarmupHMC.FewChartFamily(0)),
                                                c.dl, c.UF, c.e, c.B, c.m, c.Lp, c.DF)
        @test ext.few_directions_of(control, J, p) == 0
        @test ext.few_control_valid(control, J, p)
        r = ext.few_inverse(methods, c, X[1, :])
        @test ext.few_frame(methods, c, r).x ≈ X[1, :] atol = 1e-10
    end
end

@testset "planning a wide automatic pool without evaluating a point" begin
    P = PreWarmupHMC
    C, J, d = 16, 405, 838
    budget = 8 * 2^30
    never(args...) = error("sizing must not evaluate the target")
    function layout(width)
        centres = (; width, declared = 0, maximum = width, levels = [1:200, 201:J],
                    sites = (:a, :b), candidates = [Symbol(:v, i) for i in 1:width])
        Target(string.(1:d), collect(1:J), zeros(J), never, never, never; coupled = trues(J), centres)
    end
    opts = (; chains = C, groups = true, memory_limit_bytes = budget)
    plans = [P.chart_memory(layout(W); opts...) for W in (32, 292, 552)]
    a, m, b = plans
    @test a.control_length == m.control_length == b.control_length
    @test a.bytes_per_row == m.bytes_per_row == b.bytes_per_row
    @test m.fixed_bytes - a.fixed_bytes == b.fixed_bytes - m.fixed_bytes > 0
    @test m.fits && m.rows == m.feasible_rows >= m.minimum_rows == 194
    @test (m.candidate_count, m.active_width, m.levels) == (292, 8, 2)
    @test m.estimated_bytes <= budget < m.estimated_bytes + m.bytes_per_row
    @test m.minimum_bytes == m.fixed_bytes + m.minimum_rows * m.bytes_per_row
    t = layout(292)
    # No manual sizing call or opt-in flag is required.
    try
        E = P.online_entries(t; chains = C, groups = true)
        @test E.memory.fits && E.memory.control_length == m.control_length
        @test isempty(getfield(E, :built))
    catch err
        # A small CI runner may have less than the mandatory storage.
        @test err isa ArgumentError
        @test occursin("needs $(m.minimum_bytes) bytes", sprint(showerror, err))
    end
    sized = P.online_entries(t; opts...)
    @test sized.rows == m.rows
    @test length(sized.inputs.default_control) == m.control_length
    @test P.chart_memory(t; opts..., rows = 16000).alternative == (; rows = m.rows, estimated_bytes = m.estimated_bytes)
    @test_throws ArgumentError P.online_entries(t; opts..., rows = m.rows + 1)
    @test_throws ArgumentError P.online_entries(t; chains = C, groups = true, memory_limit_bytes = m.minimum_bytes - 1)
    @test P.online_entries(t; chains = C, groups = true, memory_limit_bytes = m.minimum_bytes).rows == 194
    @test !P.chart_memory(t; opts..., saved_rows = m.rows + 1).fits
    @test P.chart_memory(t; opts..., family = P.FewChartFamily(8; centre_slots = 0)).active_width == 0
    @test P.chart_memory(t; opts..., family = P.FewChartFamily(8; centre_slots = 16)).active_width == 16
    for slots in (17, 292, typemax(Int))
        family = P.FewChartFamily(8; centre_slots = slots)
        @test_throws ArgumentError P.online_entries(t; chains = C, family, memory_limit_bytes = typemax(Int))
    end
    # Declared terms are mandatory even when their count exceeds both limits.
    declared = (; width = 312, declared = 20, maximum = 312, levels = [1:200, 201:J])
    fixed = Target(t.names, t.effects, t.form, never, never, never; coupled = trues(J), centres = declared)
    @test P.chart_memory(fixed; opts...).active_width == 20
end

@testset "a joint model of thousands of effects learns on a 64 GiB machine" begin
    P = PreWarmupHMC
    J, p, W, C = 3_816, 79, 35, 24
    never(args...) = error("sizing must not evaluate the target")
    centres = (; width = W, declared = 0, maximum = W, levels = [1:J], sites = Tuple(Symbol(:c, i) for i in 1:12),
                candidates = [Symbol(:v, i) for i in 1:W])
    t = Target(string.(1:p+J), collect(p+1:p+J), ones(J), never, never, never; coupled = trues(J), centres)
    # The automatic budget is half the available memory.
    m = P.chart_memory(t; chains = C, memory_limit_bytes = 30 * 2^30)
    @test m.fits && m.active_width == 8 && m.rows >= 4_000
    @test m.minimum_rows == 274 && m.minimum_bytes < 10 * 2^30
    # The offered slots add less to a row than the rest of it costs.
    none = P.chart_memory(t; chains = C, memory_limit_bytes = 30 * 2^30, family = P.FewChartFamily(8; centre_slots = 0))
    @test none.bytes_per_row < m.bytes_per_row < 1.5 * none.bytes_per_row
end
