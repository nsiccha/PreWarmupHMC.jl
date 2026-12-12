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
    coef = ext.few_basis_fit(T, F, Y, ones(100))
    @test all(isfinite, coef)
    @test maximum(abs, ext.few_basis_residual(T, F, Y, ones(100), ones(J))) < 1e-7

    # Exact conditional Gaussian with a quadratic centre. The gradients fix
    # its precision and natural term even when positions are off posterior.
    Z = randn(rng, 256, J)
    Th = randn(rng, 256, 1)
    FF = repeat(Th.^2, 1, J)
    lambda = 3.0
    natural = collect(range(-0.2, 0.4; length = J))
    gradient = -(1 + lambda) .* Z .+ permutedims(natural) .- lambda .* FF
    fit = ext.few_effects_fit_features(Z, gradient, ones(size(Z)), Th, FF, ones(256), ext.few_omega(J, J), K)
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
