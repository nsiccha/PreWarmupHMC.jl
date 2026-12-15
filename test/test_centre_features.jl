using Test, LinearAlgebra, Random
using PreWarmupHMC, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelMethods

isdefined(@__MODULE__, :CENTRE_MODEL) || include("centre_model.jl")

@testset "chart learning uses validation and independent chain blocks" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    @test ext.online_training_weights([1.0, 0.4, 0.2], [20.0, 15.0, 10.0], 20.0) == [0.0, 0.4, 0.2]
    @test ext.online_select_chart(1.0, 3.0, NaN, NaN) == (true, true, 1.0, 3.0)
    @test ext.online_select_chart(1.0, 3.0, 3.0, 2.0) == (true, true, 1.0, 3.0)
    @test ext.online_select_chart(1.0, 3.0, 2.0, 1.0) == (false, true, 2.0, 1.0)
    @test ext.online_select_chart(NaN, 1.0, 2.0, 1.0) == (false, true, 2.0, 1.0)
    @test ext.online_select_chart(NaN, NaN, NaN, NaN)[1:2] == (false, false)
    # One row per chain: repeating the same correlated trajectory inside a
    # block cannot artificially reduce the diagnostic's uncertainty.
    rng = Xoshiro(42)
    C, n = 16, 5
    means = randn(rng, C)
    X = reshape(repeat(means; inner = n), :, 1)
    G = -X
    mask = trues(C * n)
    reference = ext.online_learning_moments(X, G, mask, [1], n, C)
    @test ext.online_learning_shift(reference, reference) == (false, true)
    shifted = ext.online_learning_moments(X .+ 4.0, G .- 4.0, mask, [1], n, C)
    @test ext.online_learning_shift(reference, shifted) == (true, true)
    spread = reshape(repeat([isodd(c) ? -1.0 : 1.0 for c in 1:C]; inner = n), :, 1)
    narrow = ext.online_learning_moments(spread, -spread, mask, [1], n, C)
    wider = ext.online_learning_moments(10spread, -10spread, mask, [1], n, C)
    @test first(ext.online_learning_shift(narrow, wider))
    # Squared tails make the uncertainty of raw variance differences large:
    # with many shared coordinates they can miss even a tenfold contraction.
    # Each chain here contains only repeated, perfectly correlated positions.
    normal = repeat(X, 1, 16)
    wide_normal = ext.online_learning_moments(10normal, -10normal, mask, collect(1:16), n, C)
    narrow_normal = ext.online_learning_moments(normal, -normal, mask, collect(1:16), n, C)
    @test first(ext.online_learning_shift(wide_normal, narrow_normal))
    @test first(ext.online_learning_shift(narrow_normal, wide_normal))
    one = ext.online_learning_moments(reshape([1.0], 1, 1), reshape([-1.0], 1, 1), [true], [1], 1, 1)
    @test !last(ext.online_learning_shift(one, one))
    # The bound is Student's t quantile at the paired chains' degrees of freedom, however few the chains: at 1 and 2
    # degrees of freedom it has closed forms. With 4 chains and 40 shared values (upper 0.01 / 320) it is 32.8, where
    # the normal quantile's first two t corrections gave 16.8 and the test reset the evidence 7 times its 1% design.
    tq = PreWarmupHMC.online_t_quantile
    @test tq(1e-4, 1.0, 4) ≈ cot(pi * 1e-4) rtol = 1e-12
    u = 0.01 / 320
    @test tq(u, 2.0, 3) ≈ (1 - 2u) / sqrt(2u * (1 - u)) rtol = 1e-12
    @test round(tq(u, 3.0, 4); digits = 1) == 32.8
    repeated = ext.online_learning_moments(repeat(X; inner = (2, 1)), repeat(G; inner = (2, 1)),
                                            trues(2C*n), [1], 2n, C)
    @test repeated[:, 1:4] ≈ reference[:, 1:4]
end

@testset "cell-local nonlinear chart centres" begin
    binding = CENTRE_MODEL(; noise = 0.3) | (; y = [0.2, -0.4, 0.1])
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true)
    cells = (; z = merge(cell, (; centre_features = (:bend,))))
    t = Target(built, plan; cells)
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    J, p, d, K = length(t.effects), length(t.shared), length(t.names), 2
    @test PreWarmupHMC.centre_width(t) == 1
    @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, (; centre_features = (:forbidden,)))))
    @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, (; centre_features = (:bend, :bend)))))
    @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, (; coupled = false, centre_features = (:bend,)))))
    x = collect(range(-0.2, 0.5; length = d))
    x[t.shared] .= 0.7
    values = zeros(J, 1)
    t.centres.values!(values, x)
    @test values ≈ fill(0.49, J, 1)
    cot = reshape(collect(1.0:J), J, 1)
    pb = zeros(d)
    t.centres.pullback!(pb, x, cot)
    @test pb[t.shared] ≈ [1.4 * sum(cot)]
    @test iszero(pb[t.effects])

    rng = Xoshiro(142)
    chart = ext.FewChart(fill(0.2, J), 0.2randn(rng, J, K), randn(rng, J), 0.2randn(rng, J, p),
                         zeros(p), Matrix{Float64}(I, p, p), randn(rng, J, 1))
    methods = ext.few_methods(t; directions = K, rows = 32)
    r = 0.3randn(rng, d)
    mapped = ext.few_frame(methods, chart, r)
    @test ext.few_inverse(methods, chart, mapped.x) ≈ r atol = 2e-12
    # Explicit perturbations also check the derivative through the nonlinear
    # feature, which the old linear-only chart could not represent.
    h = 1e-6
    gfd = zeros(d)
    jac = zeros(d, d)
    for i in 1:d
        up, down = copy(r), copy(r)
        up[i] += h
        down[i] -= h
        a = ext.few_frame(methods, chart, up)
        b = ext.few_frame(methods, chart, down)
        gfd[i] = (a.f - b.f) / (2h)
        jac[:, i] .= (a.x - b.x) / (2h)
    end
    @test mapped.g ≈ gfd rtol = 2e-6 atol = 2e-7
    @test mapped.f - mapped.lp ≈ logabsdet(jac)[1] atol = 2e-8

    family = PreWarmupHMC.FewChartFamily(K)
    default = ext.online_default_control(t, family)
    control = ext.few_control_pack_features(default, chart.dl, chart.UF, chart.e, chart.B, chart.m, chart.Lp, chart.DF)
    @test ext.few_control_valid(control, J, p)
    @test ext.few_chart_of(control, J, K, p).DF == chart.DF
    @test ext.few_width_of(control, J, p) == 1
    @test ext.few_directions_of(control, J, p) == K
    fc = ext.online_frame_control(control, t.effects, t.shared, t.form, (;))
    bindings = ext.online_chart_bindings(t, family; rows = 32, settings = PreWarmupHMC.OnlineSettings(chains = 4))
    rows = permutedims(mapped.x)
    grads = permutedims(mapped.gx)
    framed = bindings.frame_rows(rows, grads, [mapped.lp], fc)
    @test vec(framed[1]) ≈ r atol = 2e-12
    @test vec(framed[3]) ≈ mapped.g atol = 2e-12
    restored = bindings.model_rows(framed[1], framed[3], framed[2], fc)
    @test restored[1] ≈ rows atol = 2e-12
    @test restored[2] ≈ grads atol = 2e-12
    @test bindings.sits(rows, fc)
    Ef = PreWarmupHMC.online_entries(t; chains = 4, settings = PreWarmupHMC.OnlineSettings(chains = 4),
                                     family, rows = 8)
    fd = PreWarmupHMC.frame_draws(Ef, control, reshape(mapped.x, d, 1), reshape(mapped.gx, d, 1))
    @test fd.holds
    @test vec(fd.R) ≈ r atol = 2e-12
    @test vec(fd.G) ≈ mapped.g atol = 2e-12
    @test fd.loss ≈ (r .+ mapped.g) .^ 2 atol = 2e-12
    for (index, bad) in ((1, 0.0), (2, 0.0), (3, 2.0), (4, -1.0), (length(control), NaN))
        invalid = copy(control)
        invalid[index] = bad
        bad_fc = ext.online_frame_control(invalid, t.effects, t.shared, t.form, (;))
        @test !bindings.sits(rows, bad_fc)
    end

    # A basis with an unused slot and a repeated column has finite, predictive
    # coefficients. Only a cell's own feature values enter its regression.
    T = randn(rng, 100, 1)
    F = zeros(100, 2 * J)
    Y = zeros(100, J)
    for j in 1:J
        F[:, j] .= j .* T[:, 1].^2
        F[:, J + j] .= j == 1 ? 0.0 : F[:, j]
        Y[:, j] .= j .+ T[:, 1] .+ 0.4 .* F[:, j]
    end
    coef = ext.few_basis_fit(T, F, Y, ones(100), 0.0)
    @test all(isfinite, coef)
    @test maximum(abs, ext.few_basis_residual(T, F, Y, ones(100), ones(J), 0.0)) < 1e-7

    # At the first eligible fit there can be more shared slopes than observations.
    # The ridge suppresses those slopes but leaves the intercept and the feature identifiable.
    nsmall, psmall = 8, 12
    Ts = randn(Xoshiro(25), nsmall, psmall)
    Fs = reshape(repeat([-1.0, 1.0], 4), nsmall, 1)
    ws = ones(nsmall)
    support = ext.online_support(ws, psmall, 1.0 + 1 + K)
    @test support == 0.0 && ext.few_chart_feature_sizes(J, psmall, K, 1)[2] == nsmall
    ridge = ext.online_ridge(support)
    small = ext.few_basis_fit(Ts, Fs, 3.0 .+ 2.0 .* Fs, ws, ridge)
    @test small[[1, end], 1] ≈ [3.0, 2.0] atol = 1e-7
    @test maximum(abs, small[2:end-1, 1]) < 1e-7
    # Without a feature the same ridge rows also regularize the padded QR solve.
    A = ext.few_ridge_rows(hcat(ws, Ts), Ts, ws, ridge)
    plain = ext.few_lstsq(A, ext.few_pad_rows(fill(3.0, nsmall, 1), size(A, 1)))
    @test vec(plain) ≈ [3.0; zeros(psmall)] atol = 1e-7
    msmall, Lsmall = ext.few_gaussian(Ts, -Ts, ws, support)
    @test msmall ≈ zeros(psmall) atol = 1e-10
    @test Lsmall ≈ Matrix{Float64}(I, psmall, psmall) atol = 1e-10

    # Exact conditional Gaussian with a quadratic centre. The gradients fix
    # its precision and natural term even when positions are off posterior.
    Z = randn(rng, 256, J)
    Th = randn(rng, 256, 1)
    FF = repeat(Th.^2, 1, J)
    lambda = 3.0
    natural = collect(range(-0.2, 0.4; length = J))
    gradient = -(1 + lambda) .* Z .+ permutedims(natural) .- lambda .* FF
    fit = ext.few_effects_fit_features(Z, gradient, ones(size(Z)), Th, FF, ones(256), ext.few_omega(J, J), K, 0.0)
    @test Diagonal(fit[1]) + fit[2] * fit[2]' ≈ lambda * I rtol = 2e-6 atol = 2e-6
    @test fit[3] ≈ natural atol = 2e-6
    @test maximum(abs, fit[4]) < 2e-6
    @test fit[6] ≈ fill(-lambda, J, 1) atol = 2e-6

    # Closed runtime-data kernels query the same graph as Target, including its
    # first-order pullback. Changing observations does not change the basis.
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells)
    @test Base.invokelatest(model.features.prepared, x, model.data) ≈ values
    @test Base.invokelatest(model.feature_pullback.prepared, x, cot, model.data) ≈ pb
    @test_throws ArgumentError PreWarmupHMC.online_rkppl_model(built, plan;
        cells = (; z = merge(cell, (; centre_features = (:forbidden,)))))
end

@testset "a coupled cell without centre features keeps the linear few chart" begin
    binding = CENTRE_MODEL(; noise = 0.3) | (; y = [0.2, -0.4, 0.1])
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true)
    plain = Target(built, plan; cells = (; z = cell))
    featured = Target(built, plan; cells = (; z = merge(cell, (; centre_features = (:bend,)))))
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    J, p, d, K = length(plain.effects), length(plain.shared), length(plain.names), 2
    @test PreWarmupHMC.centre_width(plain) == 0
    # Both empty feature kernels give the frame's exemplar: the native one (few_empty_features) is checked by the
    # frame below, the model graph's here.
    x = collect(range(-0.2, 0.5; length = d))
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells = (; z = cell))
    @test size(Base.invokelatest(model.features.prepared, x, model.data)) == size(ext.few_feature_values_hint(J, 0))

    rng = Xoshiro(143)
    chart = ext.FewChart(fill(0.2, J), 0.2randn(rng, J, K), randn(rng, J), 0.2randn(rng, J, p), zeros(p),
                         Matrix{Float64}(I, p, p))
    r = 0.3randn(rng, d)
    # A learned chart's frame and inverse. Prepared with a J x 0 exemplar for the empty kernel's 0 x 0 value, both
    # threw a DimensionMismatch on every target without centre features, from the first chart the warm-up learned.
    methods = ext.few_methods(plain; directions = K, rows = 32)
    mapped = ext.few_frame(methods, chart, r)
    @test ext.few_inverse(methods, chart, mapped.x) ≈ r atol = 2e-12
    # Without features the chart is the linear one: on the featured target, the same chart with a zero feature
    # coefficient maps the same way.
    zeroed = ext.FewChart(chart.dl, chart.UF, chart.e, chart.B, chart.m, chart.Lp, zeros(J, 1))
    same = ext.few_frame(ext.few_methods(featured; directions = K, rows = 32), zeroed, r)
    @test same.f ≈ mapped.f
    @test same.g ≈ mapped.g
    @test same.x ≈ mapped.x
    @test same.gx ≈ mapped.gx
    # The warm-up's frame, which reads the chart from its control (the linear layout, no feature header).
    family = PreWarmupHMC.FewChartFamily(K)
    control = ext.few_control_pack(ext.online_default_control(plain, family), chart.dl, chart.UF, chart.e, chart.B,
                                   chart.m, chart.Lp)
    @test ext.few_width_of(control, J, p) == 0
    framed = ext.online_frame_function(plain, family)(control, r)
    @test framed[1] ≈ mapped.f
    @test framed[2] ≈ mapped.g
    @test framed[3] ≈ mapped.x
end

const MULTICELL_CENTRE_MODEL = @rkppl begin
    theta ~ Normal(0, 1)
    z[1:n] .~ Normal.(0, 1)
    a[1:m] .~ Normal.(0, 1)
    bend = theta * theta
    local_bend = theta .* u
    prediction_z = z .+ bend
    prediction_a = a .+ bend .+ local_bend
    y .~ Normal.(prediction_z, 0.5)
    v .~ Normal.(prediction_a, 0.5)
end

@testset "feature slots are cell-local across runtime layouts" begin
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true)
    cells = (; z = merge(cell, (; centre_features = (:bend,))),
               a = merge(cell, (; centre_features = (:bend, :local_bend))))
    # Explicit dimension inputs give RKPPL a runtime packed layout. Array
    # axes resolved at binding time instead describe a fixed layout.
    binding = MULTICELL_CENTRE_MODEL(; n = 3, m = 2, u = [2.0, -0.5]) | (; y = zeros(3), v = zeros(2))
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    t = Target(built, plan; cells)
    @test PreWarmupHMC.centre_width(t) == 2
    x = zeros(length(t.names))
    x[t.shared] .= 0.7
    expected = hcat(fill(0.49, 5), [0.0, 0.0, 0.0, 1.4, -0.35])
    values = zeros(5, 2)
    t.centres.values!(values, x)
    @test values ≈ expected
    cot = ones(5, 2)
    pulled = zeros(length(x))
    t.centres.pullback!(pulled, x, cot)
    @test pulled[t.shared] ≈ [5 * 1.4 + 2.0 - 0.5]
    @test iszero(pulled[t.effects])
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells)
    @test Base.invokelatest(model.features.prepared, x, model.data) ≈ expected
    @test Base.invokelatest(model.feature_pullback.prepared, x, cot, model.data) ≈ pulled

    # Reuse the first model's prepared feature and pullback with different
    # cell lengths. The model's data record supplies the new runtime layout.
    binding2 = MULTICELL_CENTRE_MODEL(; n = 4, m = 1, u = [3.0]) | (; y = zeros(4), v = zeros(1))
    plan2 = binding2 isa ReactiveKernelsPPL.StructuralPlan ? binding2 : bind_data(binding2)
    model2 = PreWarmupHMC.online_rkppl_model(build_kernel(plan2), plan2; cells)
    expected2 = hcat(fill(0.49, 5), [0.0, 0.0, 0.0, 0.0, 2.1])
    @test Base.invokelatest(model.features.prepared, x, model2.data) ≈ expected2
    pulled2 = Base.invokelatest(model.feature_pullback.prepared, x, cot, model2.data)
    @test pulled2[t.shared] ≈ [5 * 1.4 + 3.0]
    @test iszero(pulled2[t.effects])
end

# A cell's centre features may read another cell's effects: the few chart then charts the read cell first, in levels
# (src/target.jl `centre_levels`, ext/few_levels.jl).
@testset "centre features that read another cell's effects chart that cell first" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    data = (; u = [0.3, -0.2], v = [0.1, 0.5, -0.4], y = [0.2, -0.1, 0.4, 0.0])
    binding = LEVEL_CENTRE_MODEL(; k = 2, m = 3, n = 4) | data
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    plain = (; location = 0.0, log_scale = 0.0, target = 0.0)
    coupled = merge(plain, (; coupled = true))
    reading(features) = merge(coupled, (; centre_features = features))
    two = (; a = plain, b = reading((:lift_b,)))
    three = (; a = plain, b = reading((:lift_b,)), z = reading((:lift_z,)))
    t2, t3 = Target(built, plan; cells = two), Target(built, plan; cells = three)
    # A read cell comes before the cell reading it; cells no feature reads share the last level.
    @test t2.centres.levels == [[1, 2], [3, 4, 5]]
    @test t3.centres.levels == [[1, 2], [3, 4, 5], [6, 7, 8, 9]]
    @test Target(built, plan; cells = (; b = two.b, a = two.a)).centres.levels == [[4, 5], [1, 2, 3]]
    @test Target(built, plan; cells = (; a = plain, b = two.b, z = coupled)).centres.levels ==
          [[1, 2], [3, 4, 5, 6, 7, 8, 9]]
    @test PreWarmupHMC.centre_level_count(t3) == 3
    @test PreWarmupHMC.default_family(t3) == PreWarmupHMC.FewChartFamily(8, 1, 3)
    # Branches can share a dependency. Map the consumer after its deepest dependency, alongside unrelated cells.
    levels = PreWarmupHMC.centre_levels([:z, :b, :c, :a, :free], [(:fz,), (:fb,), (:fc,), (), ()],
                                        [[2, 4, 3], [4], [4], Int[], Int[]])
    @test levels == [3, 2, 2, 1, 3]
    @test PreWarmupHMC.centre_level_positions(levels, [1:2, 3:3, 4:5, 6:7, 8:8]) == [[6, 7], [3, 4, 5], [1, 2, 8]]
    # Refused with the cells and features named: a feature reading its own cell's effects (the chart of those effects
    # cannot move their centre with themselves), and cells whose features read each other.
    refused(cells) = try
        Target(built, plan; cells)
        nothing
    catch err
        err
    end
    own = refused((; a = plain, b = reading((:own_b,))))
    @test own isa ArgumentError && occursin("cell b", own.msg) && occursin("own_b", own.msg)
    cycle = refused((; a = reading((:lift_a,)), b = reading((:lift_b,))))
    @test cycle isa ArgumentError && occursin("cycle", cycle.msg) && occursin("lift_a", cycle.msg) &&
          occursin("lift_b", cycle.msg)
    @test_throws ArgumentError PreWarmupHMC.online_rkppl_model(built, plan; cells = (; a = plain, b = reading((:own_b,))))

    # A chart in levels: each level's directions in their own block of columns.
    function level_chart(t, Kb, rng)
        J, p, L = length(t.effects), length(t.shared), PreWarmupHMC.centre_level_count(t)
        UF = zeros(J, L * Kb)
        for (l, idx) in enumerate(t.centres.levels)
            k = min(Kb, length(idx))
            UF[idx, (l - 1) * Kb .+ (1:k)] .= 0.4 .* randn(rng, length(idx), k)
        end
        ext.FewChart(fill(0.3, J), UF, randn(rng, J), 0.2randn(rng, J, p), zeros(p), Matrix{Float64}(I, p, p),
                     randn(rng, J, 1))
    end
    # A fit makes the level kernels on first use, while its own function runs, and that function's world is the one it
    # started in: the refit may call only functions that existed then (a function defined by the kernels' generation
    # is too new for it). This makes the kernels and refits in one call, as a fit does.
    function refit_in_one_world(t, family, fc, X, GX)
        empty!(ext.FEW_LEVEL_KERNELS)
        bindings = ext.online_chart_bindings(t, family; rows = size(X, 1),
                                             settings = PreWarmupHMC.OnlineSettings(chains = 4))
        bindings.refit(X, GX, ones(size(X, 1)), 4, fc)
    end
    for t in (t2, t3)
        L = PreWarmupHMC.centre_level_count(t)
        J, p, d, Kb = length(t.effects), length(t.shared), length(t.names), 2
        rng = Xoshiro(150 + L)
        chart = level_chart(t, Kb, rng)
        methods = ext.few_methods(t; directions = Kb, rows = 32)
        r = 0.3randn(rng, d)
        mapped = ext.few_frame(methods, chart, r)
        # Back from the model point, which holds every level, the features are read there: a frame map that read a
        # level's features anywhere else would not come back.
        @test ext.few_inverse(methods, chart, mapped.x) ≈ r atol = 2e-12
        h = 1e-6
        gfd, jac = zeros(d), zeros(d, d)
        for i in 1:d
            up, down = copy(r), copy(r)
            up[i] += h
            down[i] -= h
            a, b = ext.few_frame(methods, chart, up), ext.few_frame(methods, chart, down)
            gfd[i] = (a.f - b.f) / (2h)
            jac[:, i] .= (a.x - b.x) / (2h)
        end
        @test mapped.g ≈ gfd rtol = 2e-6 atol = 2e-7
        @test mapped.f - mapped.lp ≈ logabsdet(jac)[1] atol = 2e-8

        family = PreWarmupHMC.configured_family(t, PreWarmupHMC.FewChartFamily(Kb))
        @test family.levels == L
        required = ext.online_min_rows(t, family)
        @test required == 2 * (1 + PreWarmupHMC.centre_width(t) + Kb)
        control = ext.few_control_pack_features(ext.online_default_control(t, family), chart.dl, chart.UF, chart.e,
                                                chart.B, chart.m, chart.Lp, chart.DF)
        @test ext.few_control_valid_levels(control, J, p, 1, L)
        framed = ext.online_frame_function(t, family)(control, r)
        @test framed[1] ≈ mapped.f && framed[2] ≈ mapped.g && framed[3] ≈ mapped.x
        fc = ext.online_frame_control(control, t.effects, t.shared, t.form, (;))
        bindings = ext.online_chart_bindings(t, family; rows = 32, settings = PreWarmupHMC.OnlineSettings(chains = 4))
        rows, grads = permutedims(mapped.x), permutedims(mapped.gx)
        into = bindings.frame_rows(rows, grads, [mapped.lp], fc)
        @test vec(into[1]) ≈ r atol = 2e-12
        @test only(into[2]) ≈ mapped.f
        @test vec(into[3]) ≈ mapped.g atol = 2e-12
        back = bindings.model_rows(into[1], into[3], into[2], fc)
        @test back[1] ≈ rows atol = 2e-12
        @test back[2] ≈ grads atol = 2e-12
        @test only(back[3]) ≈ mapped.lp
        @test bindings.model_points(permutedims(r), fc) ≈ rows atol = 2e-12
        @test bindings.sits(rows, fc)
        Ef = PreWarmupHMC.online_entries(t; chains = 4, settings = PreWarmupHMC.OnlineSettings(chains = 4),
                                         family, rows = 8)
        fd = PreWarmupHMC.frame_draws(Ef, control, reshape(mapped.x, d, 1), reshape(mapped.gx, d, 1))
        @test fd.holds
        @test vec(fd.R) ≈ r atol = 2e-12
        @test vec(fd.G) ≈ mapped.g atol = 2e-12
        @test fd.loss ≈ (r .+ mapped.g) .^ 2 atol = 2e-12

        # The refit fits each level on its own effects: no direction mixes two levels.
        N = 32
        X = 0.5 .* randn(rng, N, d)
        GX = similar(X)
        for b in 1:N
            g = zeros(d)
            t.density(g, X[b, :])
            GX[b, :] .= g
        end
        # At the first eligible row count the ridge is active, with Kb directions per level.
        early, _ = bindings.refit(X, GX, Float64.(1:N .<= required), 4, fc)
        @test ext.few_control_valid_levels(early, J, p, 1, L)
        @test bindings.sits(X, ext.online_frame_control(early, t.effects, t.shared, t.form, (;)))
        refitted, numbers = bindings.refit(X, GX, ones(N), 4, fc)
        @test refit_in_one_world(t, family, fc, X, GX)[1] ≈ refitted
        @test ext.few_control_valid_levels(refitted, J, p, 1, L)
        fitted = ext.few_record_features(refitted, t.effects, t.shared, t.form, (;), 1)
        for (l, idx) in enumerate(t.centres.levels), l2 in 1:L
            l2 == l || @test iszero(fitted.UF[idx, (l2 - 1) * Kb .+ (1:Kb)])
        end
        # `a` declares no features: its slot is padding without spread, whose coefficient is 0, not rounding noise
        # divided by the floored scale (which differed between native and JAX by up to 14).
        @test iszero(fitted.DF[t.centres.levels[1], :])
        @test !iszero(fitted.DF[t.centres.levels[2], :])
        @test all(isfinite, numbers[6:7])
        @test bindings.sits(X, ext.online_frame_control(refitted, t.effects, t.shared, t.form, (;)))
    end

    # Exact conditional Gaussians level by level: the gradients fix each level's precision, natural term and feature
    # coefficient, as with one level (above), the second level's feature reading the first level's effects.
    rng = Xoshiro(160)
    N, J = 256, 5
    Z, Th = randn(rng, N, J), randn(rng, N, 1)
    FF = zeros(N, J)
    FF[:, 3:5] .= Th .* sum(Z[:, 1:2]; dims = 2)
    lambda = [2.0, 2.0, 3.0, 3.0, 3.0]
    natural = collect(range(-0.2, 0.4; length = J))
    G = -(1 .+ permutedims(lambda)) .* Z .+ permutedims(natural) .- permutedims(lambda) .* FF
    fit = ext.few_level_start(Z, Th, FF, 4)
    fit = ext.few_level_fit_put(fit, Z, G, ones(N, J), Th, FF, ones(N), 2, [1, 2], 0, 0.0)
    fit = ext.few_level_fit_put(fit, Z, G, ones(N, J), Th, FF, ones(N), 2, [3, 4, 5], 2, 0.0)
    @test Diagonal(fit[1]) + fit[2] * fit[2]' ≈ Diagonal(lambda) rtol = 2e-6 atol = 2e-6
    @test fit[3] ≈ natural atol = 2e-6
    @test fit[6][3:5] ≈ fill(-3.0, 3) atol = 2e-6
    @test iszero(fit[2][1:2, 3:4]) && iszero(fit[2][3:5, 1:2])

    # A change in the units of a feature can put its standard deviation below the scale floor.
    # Its slope still matters, both in the original regression and when a level is packed beside padding.
    tiny = 1e-13 .* FF
    basis = ext.few_basis_fit(Th, tiny, FF, ones(N), 0.0)
    @test 1e-13 .* basis[3, 3:5] ≈ ones(3) atol = 2e-6
    scaled = ext.few_level_start(Z, Th, tiny, 4)
    scaled = ext.few_level_fit_put(scaled, Z, G, ones(N, J), Th, tiny, ones(N), 2, [1, 2], 0, 0.0)
    scaled = ext.few_level_fit_put(scaled, Z, G, ones(N, J), Th, tiny, ones(N), 2, [3, 4, 5], 2, 0.0)
    @test iszero(scaled[6][1:2, :])
    @test 1e-13 .* scaled[6][3:5, 1] ≈ fit[6][3:5, 1] atol = 2e-6

    # The model graph's kernels: the same levels under any runtime layout, and the chart's methods on them give what
    # the target's functions give.
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells = three)
    @test model.centre_levels == 3
    @test Base.invokelatest(model.chart_levels.prepared, model.data) == Tuple(t3.centres.levels)
    @test PreWarmupHMC.default_family(model) == PreWarmupHMC.FewChartFamily(8, 1, 3)
    @test ext.model_chart_levels(model) == t3.centres.levels
    binding2 = LEVEL_CENTRE_MODEL(; k = 3, m = 1, n = 2) | (; u = [0.1, 0.2, 0.3], v = [0.4], y = [0.0, 0.1])
    plan2 = binding2 isa ReactiveKernelsPPL.StructuralPlan ? binding2 : bind_data(binding2)
    model2 = PreWarmupHMC.online_rkppl_model(build_kernel(plan2), plan2; cells = three)
    @test Base.invokelatest(model.chart_levels.prepared, model2.data) == ([1, 2, 3], [4], [5, 6])
    # Entries size the chart before preparing any transition. Its control must fit the levels on each dataset.
    settings = PreWarmupHMC.OnlineSettings(chains = 4)
    @test isequal(PreWarmupHMC.online_entry_inputs(model, settings),
                  PreWarmupHMC.online_entry_inputs(t3, settings; data = model.data))
    @test isequal(PreWarmupHMC.online_entry_inputs(model, settings; data = model2.data),
                  PreWarmupHMC.online_entry_inputs(ext.layout_only_target(model2), settings; data = model2.data))
    Base.invokelatest() do
        t, Kb, rows = t3, 2, 16
        J, p, d = length(t.effects), length(t.shared), length(t.names)
        rng = Xoshiro(170)
        chart = level_chart(t, Kb, rng)
        native = ext.few_methods(t; directions = Kb, rows)
        closed = ext.few_methods(t; directions = Kb, rows, data = model.data, bindings = model)
        fixed = (; effects = t.effects, shared = t.shared, form = t.form, data = model.data)
        numbers = (; dl = chart.dl, UF = chart.UF, e = chart.e, B = chart.B, DF = chart.DF, cm = chart.m, cL = chart.Lp)
        function evaluate(method, bindings, inputs)
            k = ReactiveKernels.prepare(ReactiveKernelMethods.resolved_kernel(method; bindings); want = :result)
            Base.invokelatest(k, (getproperty(inputs, n) for n in method.program.inputs)...)
        end
        r = 0.3randn(rng, d)
        got = evaluate(closed.frame, (; model.prior, model.density, model.pullback, model.features,
                                       model.feature_pullback), (; r, numbers..., fixed...))
        want = ext.few_frame(native, chart, r)
        @test got.f ≈ want.f && got.g ≈ want.g && got.x ≈ want.x && got.gx ≈ want.gx
        X = 0.5 .* randn(rng, rows, d)
        GX = similar(X)
        for b in 1:rows
            g = zeros(d)
            t.density(g, X[b, :])
            GX[b, :] .= g
        end
        got = evaluate(closed.refit, (; model.prior_rows, model.pullback_rows, model.feature_rows,
                                       model.feature_pullback_rows, model.chart_levels),
                       (; X, GX, w = ones(rows), oUF = zeros(J, 3Kb), fixed...))
        want, ec = ext.few_refit(native, X, GX, ones(rows), zeros(0, 0))
        precision(c) = Diagonal(c.dl) + c.UF * c.UF'
        @test precision(got) ≈ precision(want) rtol = 1e-8
        @test got.e ≈ want.e && got.B ≈ want.B && got.DF ≈ want.DF && got.m ≈ want.m && got.Lp ≈ want.Lp
        @test got.ec ≈ ec
    end
end
