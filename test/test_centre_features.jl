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
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true, centre_candidates = :none)
    cells = (; z = merge(cell, (; centre_features = (:bend,))))
    t = Target(built, plan; cells)
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    J, p, d, K = length(t.effects), length(t.shared), length(t.names), 2
    @test PreWarmupHMC.centre_width(t) == 1
    @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, (; centre_features = (:forbidden,)))))
    @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, (; centre_features = (:bend, :bend)))))
    # A cell that is not coupled may declare features too: its effects each have their own data, its centre moves with
    # the feature. The chart is then the per-effect Gaussian of the few chart (no directions), at the uncoupled target.
    tu = Target(built, plan; cells = (; z = merge(cell, (; coupled = false, centre_features = (:bend,)))))
    @test PreWarmupHMC.centre_width(tu) == 1 && !any(tu.coupled)
    @test PreWarmupHMC.default_family(tu) == PreWarmupHMC.FewChartFamily(0, 1, 1)
    @test PreWarmupHMC.default_settings(tu).target == PreWarmupHMC.ONLINE_TARGET
    @test_throws ArgumentError PreWarmupHMC.configured_family(tu, PreWarmupHMC.EffectChartFamily())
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
    @test support == 0.0 && ext.few_chart_feature_sizes(J, psmall, K, 1, 1)[2] == nsmall
    ridge = ext.online_ridge(support)
    small = ext.few_basis_fit(Ts, Fs, 3.0 .+ 2.0 .* Fs, ws, ridge)
    @test small[[1, end], 1] ≈ [3.0, 2.0] atol = 1e-7
    @test maximum(abs, small[2:end-1, 1]) < 1e-7
    # Without a feature the same ridge rows also regularize the padded QR solve.
    A = ext.few_ridge_rows(hcat(ws, Ts), Ts, ws, ridge)
    plain = ext.few_least_squares(A, ext.few_pad_rows(fill(3.0, nsmall, 1), size(A, 1)))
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
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true, centre_candidates = :none)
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
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true, centre_candidates = :none)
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
    coupled = merge(plain, (; coupled = true, centre_candidates = :none))
    reading(features) = merge(coupled, (; centre_features = features))
    two = (; a = plain, b = reading((:lift_b,)))
    three = (; a = plain, b = reading((:lift_b,)), z = reading((:lift_z,)))
    t2, t3 = Target(built, plan; cells = two), Target(built, plan; cells = three)
    # The same reads from cells that are not coupled (each effect with its own data, as for correlated effects whose
    # cross terms are the features): the same levels, charted by the per-effect Gaussian in levels.
    own_data = (; a = plain, b = merge(plain, (; centre_features = (:lift_b,))),
                z = merge(plain, (; centre_features = (:lift_z,))))
    t3u = Target(built, plan; cells = own_data)
    @test t3u.centres.levels == [[1, 2], [3, 4, 5], [6, 7, 8, 9]] && !any(t3u.coupled)
    @test PreWarmupHMC.default_family(t3u) == PreWarmupHMC.FewChartFamily(0, 1, 3)
    @test PreWarmupHMC.default_settings(t3u).target == PreWarmupHMC.ONLINE_TARGET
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
        bindings.refit(X, GX, ones(size(X, 1)), zeros(size(X, 1)), 4, fc)
    end
    for (t, Kb) in ((t2, 2), (t3, 2), (t3u, 0))
        L = PreWarmupHMC.centre_level_count(t)
        J, p, d = length(t.effects), length(t.shared), length(t.names)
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
        early, _ = bindings.refit(X, GX, Float64.(1:N .<= required), zeros(N), 4, fc)
        @test ext.few_control_valid_levels(early, J, p, 1, L)
        @test bindings.sits(X, ext.online_frame_control(early, t.effects, t.shared, t.form, (;)))
        refitted, numbers = bindings.refit(X, GX, ones(N), zeros(N), 4, fc)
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
        # the trace's smallest and largest direction: none without directions
        @test Kb == 0 ? all(isnan, numbers[6:7]) : all(isfinite, numbers[6:7])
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

    # Held-out rows cannot give a constant training column a slope. A tiny
    # varying column beside it must retain its slope in the very same fit.
    fixed = fill(0.1, N, J)
    fixed[1, :] .= 7.0
    fixed[end, :] .= -2.0
    w = ones(N)
    w[1] = w[end] = 0.0
    mixed = ext.few_basis_fit(Th, hcat(fixed, tiny), FF, w, 0.0)
    @test iszero(mixed[3, :])
    @test 1e-13 .* mixed[4, 3:5] ≈ ones(3) atol = 2e-6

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
    # The closed methods with no directions too (cells that are not coupled): the same numbers as the native ones.
    model_u = PreWarmupHMC.online_rkppl_model(built, plan; cells = own_data)
    @test PreWarmupHMC.default_family(model_u) == PreWarmupHMC.FewChartFamily(0, 1, 3)
    Base.invokelatest() do
        for (t, Kb, model) in ((t3, 2, model), (t3u, 0, model_u))
        rows = 16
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
end

@testset "a coupled cell picks its centre's quantities from candidates on held-out chains" begin
    noise = 0.4
    y = collect(range(-1.0, 1.0; length = 6))
    binding = CANDIDATE_MODEL(; noise) | (; y)
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true)
    offered = (:square, :bend, :swing, :cross)
    cells = (; z = merge(cell, (; centre_candidates = offered)))
    t = Target(built, plan; cells)
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    J, p, d, K = length(t.effects), length(t.shared), length(t.names), 2
    @test PreWarmupHMC.centre_width(t) == 4
    @test PreWarmupHMC.centre_declared(t) == 0
    @test PreWarmupHMC.centre_candidate_names(t) == offered
    @test PreWarmupHMC.centre_cells(t) == ones(J)
    # The rules of centre features (a candidate may not read the cell's effects; candidates need a coupled cell), and
    # a value is a declared feature or a candidate, not both.
    @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, (; centre_candidates = (:forbidden,)))))
    @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, (; coupled = false,
                                                                                 centre_candidates = (:bend,)))))
    @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, (; centre_features = (:bend,),
                                                                                 centre_candidates = (:bend,)))))
    @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, (; centre_candidates = :all))))
    x = zeros(d)
    x[t.shared] .= [0.3, -0.6]
    values = zeros(J, 4)
    t.centres.values!(values, x)
    @test values ≈ repeat([0.09 exp(0.3) * -0.6 exp(-0.6) 0.3 * -0.6], J)

    # Rows of the exact conditional posterior of the effects given (alpha, beta), whose natural term is
    # (y - bend) / noise^2: the pick takes `bend` alone, with coefficient -1 / noise^2 for every effect.
    rng = Xoshiro(11)
    C, n = 16, 16
    N = C * n
    precision = 1 + 1 / noise^2
    X, GX = zeros(N, d), zeros(N, d)
    for b in 1:N
        a, c = randn(rng), randn(rng)
        X[b, t.shared] .= (a, c)
        X[b, t.effects] .= (y .- exp(a) * c) ./ noise^2 ./ precision .+ randn(rng, J) ./ sqrt(precision)
        gb = zeros(d)
        t.density(gb, X[b, :])
        GX[b, :] .= gb
    end
    chains = repeat(1.0:C; inner = n)
    methods = ext.few_methods(t; directions = K, rows = N)
    omega = ext.few_omega(J, min(K + 8, J))
    chart, _ = ext.few_refit(methods, X, GX, ones(N), omega; chains)
    @test [k for k in 1:4 if any(!=(0.0), chart.DF[:, k])] == [2]
    @test chart.DF[:, 2] ≈ fill(-1 / noise^2, J) atol = 1e-5
    @test chart.e ≈ y ./ noise^2 atol = 1e-5
    # Without chains to hold out, or without slots, nothing is picked: the linear centre.
    unpicked, _ = ext.few_refit(methods, X, GX, ones(N), omega)
    @test iszero(unpicked.DF)
    capped, _ = ext.few_refit(ext.few_methods(t; directions = K, rows = N, slots = 0), X, GX, ones(N), omega; chains)
    @test iszero(capped.DF)
    plain = Target(built, plan; cells = (; z = merge(cell, (; centre_candidates = :none))))
    linear, _ = ext.few_refit(ext.few_methods(plain; directions = K, rows = N), X, GX, ones(N), omega)
    for name in (:dl, :UF, :e, :B, :m, :Lp)
        @test getproperty(unpicked, name) == getproperty(capped, name) == getproperty(linear, name)
    end
    # The chart's control names its picks, and maps a point to its frame and back.
    family = PreWarmupHMC.FewChartFamily(K)
    control = ext.few_control_pack_features(ext.online_default_control(t, family), chart.dl, chart.UF, chart.e,
                                            chart.B, chart.m, chart.Lp, chart.DF)
    @test PreWarmupHMC.centre_picks(t, control) == (; z = (:bend,))
    b = ext.online_chart_bindings(t, family; rows = N, settings = PreWarmupHMC.OnlineSettings(chains = C))
    fc = ext.online_frame_control(ext.online_default_control(t, family), t.effects, t.shared, t.form, (;))
    fitted, stats = b.refit(X, GX, ones(N), chains, 4, fc)
    @test length(stats) == ext.online_refit_numbers(t, family)
    row = fill(NaN, ext.online_trace_length(length(stats)))
    report = (; trace = ext.online_trace_refit(row, stats, true))
    @test PreWarmupHMC.centre_picks(t, report) == PreWarmupHMC.centre_picks(t, fitted) == (; z = (:bend,))
    @test ext.few_control_valid(control, J, p)
    # At the first fit the shared slopes are regularized, also when a candidate can be selected.
    required = ext.online_min_rows(t, family)
    @test required == 2 * (1 + length(offered) + K)
    early_w = Float64.(1:N .<= required)
    early_chains = repeat(1.0:C, n)
    early, _ = ext.few_refit(methods, X, GX, early_w, omega; chains = early_chains)
    @test maximum(abs, early.B) < 1e-7
    @test isdiag(early.Lp) && all(isfinite, early.Lp) && all(>(0), diag(early.Lp))
    early_control, _ = b.refit(X, GX, early_w, early_chains, 4, fc)
    @test b.sits(X, ext.online_frame_control(early_control, t.effects, t.shared, t.form, (;)))
    @test early_control == ext.few_control_pack_features(fc.control, early.dl, early.UF, early.e,
                                                          early.B, early.m, early.Lp, early.DF)
    # Both saved-draw routes split the available rows into folds. The metric is estimated after
    # selection and must leave the selected chart and its seven scalar diagnostics unchanged.
    entries = PreWarmupHMC.online_entries(t; chains = C, family, rows = N)
    saved = PreWarmupHMC.draws_chart(entries, X', GX'; metric = :diagonal)
    unit = PreWarmupHMC.draws_chart(entries, X', GX'; metric = :unit)
    @test saved.used == unit.used == N
    @test PreWarmupHMC.centre_picks(t, saved.control) == (; z = (:bend,))
    @test saved.control == unit.control
    @test length(saved.numbers) == 7 && isequal(saved.numbers, unit.numbers)
    @test all(saved.metric_valid) && saved.metric_usable == d
    carried = PreWarmupHMC.carried_start(entries, saved)
    @test carried.inverse_mass == saved.inverse_mass
    @test iszero(carried.WC) && carried.n_kept_divergent == 0
    @test PreWarmupHMC.centre_picks(t, carried.control) == (; z = (:bend,))
    # The picked chart's frame: its inverse, and its derivative and volume by perturbation (the unpicked slots read
    # nothing).
    r = 0.3randn(rng, d)
    mapped = ext.few_frame(methods, chart, r)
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
    # The rows a first refit waits for count the slots a cell may read, not the candidates.
    configured = PreWarmupHMC.configured_family(t, PreWarmupHMC.FewChartFamily(K; centre_slots = 2))
    @test configured.centre_width == 4
    @test configured.centre_read == 2
    @test last(ext.few_chart_feature_sizes(J, p, K, configured.centre_width, configured.centre_read)) ==
          2 * (1 + 2 + K)

    # The model graph's closed kernels give the same values and each effect's cell under its data.
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells)
    @test Base.invokelatest(model.features.prepared, x, model.data) ≈ values
    @test PreWarmupHMC.centre_candidate_names(model) == offered
    @test Base.invokelatest(model.candidate_cells.prepared, X, model.data) == (ones(J), [0.0])
    @test PreWarmupHMC.centre_picks(model, control) == (; z = (:bend,))
end


@testset "candidate shapes and first-refit cost are local to the cell" begin
    binding = MULTICELL_CENTRE_MODEL(; n = 3, m = 2, u = [2.0, -0.5]) | (; y = zeros(3), v = zeros(2))
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true)
    t = Target(built, plan; cells = (; z = cell, a = cell))
    names = PreWarmupHMC.centre_candidate_names(t)
    idx = only(findall(==(:local_bend), names))
    x = zeros(length(t.names))
    x[t.shared] .= 0.7
    values = zeros(length(t.effects), length(names))
    t.centres.values!(values, x)
    @test values[:, idx] ≈ [0.0, 0.0, 0.0, 1.4, -0.35]
    # Two distinct candidates in the control, only one eligible in each cell.
    cells = (; z = merge(cell, (; centre_candidates = (:bend,))),
               a = merge(cell, (; centre_candidates = (:local_bend,))))
    separate = Target(built, plan; cells)
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells)
    family = PreWarmupHMC.FewChartFamily(2)
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    @test PreWarmupHMC.centre_width(separate) == 2
    @test PreWarmupHMC.configured_family(model, family).centre_read == 1
    @test ext.online_min_rows(separate, family) == 2 * (1 + 1 + 2)
    # Accessing the lazy parts in different orders must always give the
    # same room for the selections, after the scalar fields of the trace.
    capped = PreWarmupHMC.FewChartFamily(2; centre_slots = 1)
    entries = PreWarmupHMC.online_entries(separate; chains = 4, family = capped, rows = 128, prepare = false)
    n = length(ext.ONLINE_TRACE_FIELDS) + 2
    @test length(entries.reports0.trace) == n
    @test entries.carried_inputs.trace_length == entries.start_inputs.trace_length == n
    @test length(entries.state0.WC) == 128
    @test isnothing(PreWarmupHMC.centre_picks(separate, entries.reports0))
end

@testset "the one-percent gain must hold on other chains" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    # Intercept, shared value, candidate and unexplained variation are
    # orthogonal within each chain. A slope a explains a² / (1 + a²).
    chains = repeat(1.0:4; inner = 8)
    n = length(chains)
    t = repeat([-1.0, 1.0], 16)
    f = repeat([-1.0, 1.0]; inner = 2, outer = 8)
    noise = repeat([-1.0, 1.0]; inner = 4, outer = 4)
    function picked(slope, ids = chains)
        y = noise .+ slope .* f
        _, picks = ext.few_centre_pick(reshape(t, n, 1), reshape(f, n, 1), reshape(y, n, 1), ones(n, 1),
                                        ones(1), zeros(1, 1), ones(n), ids, [1.0], [0.0], 0, 1)
        only(picks)
    end
    @test picked(0.10) == 0
    @test picked(0.11) == 1
    # Pooling the rows would give slope 1. Each fold instead predicts the
    # wrong sign for the other, even though its training fit is good.
    @test picked(ifelse.(isodd.(Int.(chains)), 3.0, -1.0)) == 0
    @test picked(3.0, 2 .* chains) == 0
    @test ext.online_draws_chains([1.0, 0.0, 0.5, 1.0, 0.0, 1.0]) == [1, 0, 1, 2, 0, 2]

    # A perfect fit up to rounding does not earn a second pick, even if a
    # distractor predicts that rounding on both folds. A small, resolvable
    # second signal still earns a slot, regardless of the scale of the target.
    function two_picks(features, target)
        _, picks = ext.few_centre_pick(reshape(t, n, 1), features, reshape(target, n, 1), ones(n, 1),
                                        ones(1), zeros(1, 1), ones(n), chains, [1.0], [0.0], 0, 2)
        picks
    end
    @test two_picks(hcat(f, noise), f .+ 1e-14 .* noise) == [1, 0]
    @test two_picks(hcat(f, noise), 1e-10 .* (f .+ 1e-6 .* noise)) == [1, 2]
    @test two_picks(hcat(t .+ 1e-14 .* f, noise), f) == [0, 0]

    # One cell finishes on the first pick. The other still gets a second
    # pass, and the unused slots in both traces remain empty.
    F = hcat(f, f, noise, noise, t, t)
    Y = hcat(f, f .+ 0.3 .* noise)
    active, per_cell = ext.few_centre_pick(reshape(t, n, 1), F, Y, ones(n, 2), ones(2), zeros(2, 1),
                                           ones(n), chains, [1.0, 2.0], [0.0, 0.0], 0, 3)
    @test per_cell == [1, 0, 0, 1, 2, 0]
    @test active == [1 0 0; 1 1 0]
end

@testset "each cell has its own slot budget and complete trace" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    N, P = 128, 57
    rng = Xoshiro(108)
    T = randn(rng, N, 1)
    F = randn(rng, N, 2 * (1 + P))
    F[:, 2] .= 0  # only the first cell declares a feature
    Y = F[:, [3, 2 * (P + 1)]]
    act, picks = ext.few_centre_pick(T, F, Y, ones(N, 2), ones(2), zeros(2, 1), ones(N),
                                     repeat(1.0:8; inner = 16), [1.0, 2.0], [1.0, 0.0], 1, 1)
    @test findall(!iszero, act[1, :]) == [1]
    @test findall(!iszero, act[2, :]) == [P + 1]
    @test picks == [0.0, P]
    model = (; centre_candidates = Tuple(Symbol(:v, i) for i in 1:P), centre_sites = (:a, :b),
               centre_cells = [1.0, 2.0], effects = [1, 2])
    row = fill(NaN, ext.online_trace_length(9))
    @test isnothing(PreWarmupHMC.centre_picks(model, (; trace = row)))
    trace = ext.online_trace_refit(row, ext.few_refit_trace_picks([1.0], picks), false)
    @test trace[24] == 0
    @test PreWarmupHMC.centre_picks(model, (; trace)) == (; a = (), b = (:v57,))
end

@testset "coupled cells discover model values and their logarithms" begin
    noise = 0.4
    y = [0.2, -0.5, 0.3]
    binding = CANDIDATE_MODEL(; noise) | (; y)
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true)
    cells = (; z = cell)
    t = Target(built, plan; cells)
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells)
    names = PreWarmupHMC.centre_candidate_names(t)
    @test names == PreWarmupHMC.centre_candidate_names(model)
    # The family choice is independent of the model's candidate count.
    # Building entries attaches the layout for both implicit and explicit defaults.
    family = PreWarmupHMC.FewChartFamily(8)
    @test PreWarmupHMC.default_family(t) == PreWarmupHMC.default_family(model) == family
    implicit = PreWarmupHMC.online_entries(t; chains = 4, rows = 128, prepare = false)
    explicit = PreWarmupHMC.online_entries(t; chains = 4, rows = 128, prepare = false, family)
    @test implicit.inputs.default_control == explicit.inputs.default_control
    @test implicit.inputs.min_rows == explicit.inputs.min_rows ==
          2 * (1 + min(8, length(names)) + length(t.effects))
    @test length(implicit.reports0.trace) == length(explicit.reports0.trace) ==
          length(Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt).ONLINE_TRACE_FIELDS) +
          min(8, length(names))
    per_effect = PreWarmupHMC.EffectChartFamily()
    @test PreWarmupHMC.configured_family(t, per_effect) == per_effect
    @test PreWarmupHMC.configured_family(model, per_effect) == per_effect
    @test all(in(names), (:alpha, :beta, :square, :bend, :swing, :cross, Symbol("log(swing)")))
    @test !any(in(names), (:forbidden, :prediction, :z, :y, Symbol("log(bend)")))
    J, d = length(t.effects), length(t.names)
    x = zeros(d)
    x[t.shared] .= [0.3, -0.6]
    values = zeros(J, length(names))
    t.centres.values!(values, x)
    at(k) = only(findall(==(k), names))
    @test values[:, at(Symbol("log(swing)"))] ≈ fill(-0.6, J)
    @test Base.invokelatest(model.features.prepared, x, model.data) ≈ values
    cot = zeros(size(values))
    cot[:, at(:swing)] .= 0.2
    cot[:, at(Symbol("log(swing)"))] .= 0.7
    g = zeros(d)
    t.centres.pullback!(g, x, cot)
    @test g[t.shared] ≈ [0.0, J * (0.2exp(-0.6) + 0.7)]
    @test iszero(g[t.effects])
    @test Base.invokelatest(model.feature_pullback.prepared, x, cot, model.data) ≈ g

    # The automatically assembled pool also finds the nonlinear dependence
    # among the linear and redundant columns.
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    N = 128
    X = randn(Xoshiro(28), N, d)
    GX = similar(X)
    for b in 1:N
        gb = zeros(d)
        t.density(gb, X[b, :])
        GX[b, :] .= gb
    end
    methods = ext.few_methods(t; directions = 2, rows = N)
    chart, _ = ext.few_refit(methods, X, GX, ones(N), ext.few_omega(J, J); chains = repeat(1.0:8; inner = 16))
    @test chart.DF[:, at(:bend)] ≈ fill(-1 / noise^2, J) atol = 1e-5
    @test iszero(chart.DF[:, setdiff(eachindex(names), [at(:bend)])])
    @test ext.few_inverse(methods, chart, ext.few_frame(methods, chart, x).x) ≈ x atol = 2e-12
    declared = merge(cell, (; centre_features = (:bend,), centre_candidates = :model))
    td = Target(built, plan; cells = (; z = declared))
    @test PreWarmupHMC.centre_declared(td) == 1
    @test_throws ArgumentError PreWarmupHMC.configured_family(td, per_effect)
    @test :bend ∉ PreWarmupHMC.centre_candidate_names(td)
    @test PreWarmupHMC.centre_candidate_names(td) == Tuple(filter(!=(:bend), names))
    # Moving a candidate into the declared terms preserves the native binding types.
    @test typeof(td) === typeof(t)
    binding_d = ext.online_bindings(td).candidate_cells
    @test typeof(binding_d) === typeof(ext.online_bindings(t).candidate_cells)
    cell_ids, declared_counts = binding_d(X, (;))
    @test (cell_ids, declared_counts) == (ones(J), [1.0])
    cell_ids[1] = declared_counts[1] = 0.0
    @test binding_d(X, (;)) == (ones(J), [1.0])
    @test PreWarmupHMC.centre_width(Target(built, plan; cells = (; z = merge(cell, (; coupled = false))))) == 0
end

# An unbounded limit and its logarithm are both available to the automatic
# pool. Only the quadratic term should enter the fitted centre.
const BOUNDED_CENTRE_MODEL = @rkppl begin
    alpha ~ Normal(0, 1)
    z[axes(y, 1)] .~ Normal.(0, 1)
    bound = upper + noise
    bend = alpha * alpha
    y .~ Normal.(exp(alpha) .* z .+ bend, noise)
end

@testset "unused nonfinite centre candidates" begin
    pw = PreWarmupHMC
    ext = Base.get_extension(pw, :PreWarmupHMCReactiveKernelMethodsExt)
    # Inactivity is per effect, even for a slot that another effect uses.
    F = [Inf 3.0; 4.0 NaN]
    weights = [0.0 2.0; 1.0 -0.0]
    @test ext.few_feature_location([1.0, 2.0], weights, F) == [7.0, 6.0]
    @test ext.online_feature_inner(F, weights) == 10.0
    weights[1, 1] = eps()
    @test isinf(ext.few_feature_location(zeros(2), weights, F)[1])
    @test isinf(ext.online_feature_inner(F, weights))

    binding = BOUNDED_CENTRE_MODEL(; upper = Inf, noise = 0.4) | (; y = [0.2, -0.5, 0.3])
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    cell = (; location = 0.0, log_scale = :alpha, target = 0.0, coupled = true)
    cells = (; z = cell)
    t = Target(built, plan; cells)
    names = pw.centre_candidate_names(t)
    @test all(in(names), (:bound, Symbol("log(bound)"), :bend))
    n = 128
    d = length(t.names)
    # The closed pullback differentiates the inner product with these seeds.
    # At alpha = 1/2 each copy of alpha^2 contributes one.
    model = pw.online_rkppl_model(built, plan; cells)
    @test pw.centre_candidate_names(model) == names
    seeds = zeros(length(t.effects), length(names))
    seeds[:, only(findall(==(:bend), names))] .= 1.0
    pb = Base.invokelatest(model.feature_pullback.prepared, fill(0.5, d), seeds, model.data)
    @test only(pb[t.shared]) == length(t.effects) && iszero(pb[t.effects])

    D = 0.5randn(Xoshiro(205), d, 2n)
    G = similar(D)
    for i in axes(D, 2)
        g = zeros(d)
        t.density(g, D[:, i])
        G[:, i] .= g
    end
    @test all(isfinite, G)
    function score(target)
        E = pw.online_entries(target; chains = 4, rows = n)
        fit = pw.draws_chart(E, D[:, 1:n], G[:, 1:n]; metric = :diagonal)
        @test pw.centre_picks(target, fit.control) == (; z = (:bend,))
        @test fit.used == n && fit.control[1] == 1 && all(isfinite, fit.control)
        @test fit.metric_usable == d
        held = pw.frame_draws(E, fit, D[:, n+1:end], G[:, n+1:end])
        @test held.holds && all(isfinite, held.loss)
        (; fit, held)
    end
    auto = score(t)
    named_cell = merge(cell, (; centre_candidates = (:bend,)))
    named = score(Target(built, plan; cells = (; z = named_cell)))
    @test auto.fit.inverse_mass ≈ named.fit.inverse_mass
    @test auto.held.R ≈ named.held.R
    @test auto.held.G ≈ named.held.G
    @test auto.held.loss ≈ named.held.loss
end

# A count and a per-effect index are integer model values that read only data.
# The automatic pool keeps them, and the chart's cotangent never enters them.
const COUNT_CENTRE_MODEL = @rkppl begin
    alpha ~ Normal(0, 1)
    z[axes(y, 1)] .~ Normal.(0, 1)
    count = length(y)
    rank = week .+ 1
    bend = alpha * alpha
    y .~ Normal.(exp(alpha) .* z .+ bend, noise)
end

@testset "integer centre candidates take no cotangent" begin
    pw = PreWarmupHMC
    binding = COUNT_CENTRE_MODEL(; noise = 0.4, week = [0, 1, 2]) | (; y = [0.2, -0.5, 0.3])
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    cell = (; location = 0.0, log_scale = :alpha, target = 0.0, coupled = true)
    cells = (; z = cell)
    t = Target(built, plan; cells)
    names = pw.centre_candidate_names(t)
    @test all(in(names), (:count, :rank, :bend))
    at(k) = only(findall(==(k), names))
    integer = [k for k in eachindex(names) if names[k] in (:count, :rank, Symbol("log(count)"), Symbol("log(rank)"))]
    J, d = length(t.effects), length(t.names)
    x = fill(0.5, d)
    values = zeros(J, length(names))
    t.centres.values!(values, x)
    @test values[:, at(:count)] == fill(3.0, J)
    @test values[:, at(:rank)] == [1.0, 2.0, 3.0]
    # At alpha = 1/2 each unit seed on alpha^2 contributes one.
    cot = zeros(J, length(names))
    cot[:, at(:bend)] .= 1.0
    g = zeros(d)
    t.centres.pullback!(g, x, cot)
    @test only(g[t.shared]) ≈ J && iszero(g[t.effects])
    # A selected integer slot carries a fractional weight, a row without a finite draw a NaN.
    for w in (0.5, NaN)
        seeded = copy(cot)
        seeded[:, integer] .= w
        gw = zeros(d)
        t.centres.pullback!(gw, x, seeded)
        @test gw == g
    end
    # A NaN on a real slot spoils only its own call.
    spoiled = copy(cot)
    spoiled[1, at(:bend)] = NaN
    gs = zeros(d)
    t.centres.pullback!(gs, x, spoiled)
    @test isnan(only(gs[t.shared]))
    gs .= 0.0
    t.centres.pullback!(gs, x, cot)
    @test gs == g
    model = pw.online_rkppl_model(built, plan; cells)
    @test pw.centre_candidate_names(model) == names
    seeded = copy(cot)
    seeded[:, integer] .= 0.5
    @test Base.invokelatest(model.feature_pullback.prepared, x, seeded, model.data) ≈ g

    # Learn a chart and map draws whose first gradient is not finite.
    n = 128
    D = 0.5randn(Xoshiro(311), d, 2n)
    G = similar(D)
    for i in axes(D, 2)
        gi = zeros(d)
        t.density(gi, D[:, i])
        G[:, i] .= gi
    end
    E = pw.online_entries(t; chains = 4, rows = n)
    fit = pw.draws_chart(E, D[:, 1:n], G[:, 1:n]; metric = :diagonal)
    @test pw.centre_picks(t, fit.control) == (; z = (:bend,))
    @test fit.used == n && fit.control[1] == 1 && all(isfinite, fit.control)
    held = pw.frame_draws(E, fit, D[:, n+1:end], G[:, n+1:end])
    @test held.holds && all(isfinite, held.G)
    GN = G[:, n+1:end]
    GN[:, 1] .= NaN
    rejected = pw.frame_draws(E, fit, D[:, n+1:end], GN)
    @test rejected.R == held.R
    @test !any(isfinite, rejected.G[:, 1])
    @test rejected.G[:, 2:end] == held.G[:, 2:end]
end

@testset "the automatic pool leaves out values that fit no centre column" begin
    noise = 0.4
    y = [0.2, -0.5, 0.3]
    x = [0.1, 0.2, 0.3]
    binding = PAIR_CENTRE_MODEL(; noise, x) | (; y)
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    # Before ReactiveKernelsPPL 0.2.74, `authored_values` lists the tuple `pair`
    # with a number's shape; since then it lists no tuple. Either way, the pool
    # must leave it out.
    cell = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true)
    t = Target(built, plan; cells = (; z = cell))
    names = PreWarmupHMC.centre_candidate_names(t)
    @test :pair ∉ names
    @test all(in(names), (:alpha, :bend, Symbol("log(bend)")))
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells = (; z = cell))
    @test PreWarmupHMC.centre_candidate_names(model) == names
    # A named feature or candidate that fits no column is still refused.
    for named in ((; centre_candidates = (:pair,)), (; centre_features = (:pair,), centre_candidates = :none))
        @test_throws ArgumentError Target(built, plan; cells = (; z = merge(cell, named)))
    end
end

@testset "a later cell picks an earlier cell's nonlinear value" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    data = (; u = [0.3, -0.2], v = [0.1, 0.5, -0.4], y = [0.2, -0.1, 0.4, 0.0])
    binding = LEVEL_CENTRE_MODEL(; k = 2, m = 3, n = 4) | data
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    plain = (; location = 0.0, log_scale = 0.0, target = 0.0)
    auto = merge(plain, (; coupled = true))
    offer(name) = merge(auto, (; centre_candidates = (name,)))
    @test_throws ArgumentError Target(built, plan; cells = (; a = offer(:lift_a), b = offer(:lift_b)))
    @test_throws ArgumentError Target(built, plan; cells = (; a = plain, b = offer(:own_b)))
    # With no explicit order the automatic pool can read uncoupled effects.
    two = Target(built, plan; cells = (; z = auto, b = plain, a = plain))
    @test two.centres.levels == [[5, 6, 7, 8, 9], [1, 2, 3, 4]]
    @test :lift_z in PreWarmupHMC.centre_candidate_names(two)
    # A tuple places b before z. The default pool for b then sees a but never b itself.
    cells = (; a = plain, b = auto, z = offer(:lift_z))
    t = Target(built, plan; cells)
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells)
    @test t.centres.levels == [[1, 2], [3, 4, 5], [6, 7, 8, 9]]
    @test Base.invokelatest(model.chart_levels.prepared, model.data) == Tuple(t.centres.levels)
    names = PreWarmupHMC.centre_candidate_names(t)
    @test names == PreWarmupHMC.centre_candidate_names(model)
    @test :lift_b in names && :own_b ∉ names && :lift_a ∉ names
    J, d, N, Kb = length(t.effects), length(t.names), 128, 2
    rng = Xoshiro(91)
    X = 0.5randn(rng, N, d)
    GX = similar(X)
    for i in 1:N
        g = zeros(d)
        t.density(g, X[i, :])
        GX[i, :] .= g
    end
    chains = repeat(1.0:8; inner = 16)
    w = ones(N)
    m = ext.few_methods(t; directions = Kb, rows = N)
    chart, _ = ext.few_refit(m, X, GX, w, zeros(0, 0); chains)
    k = only(findall(==(:lift_z), names))
    @test iszero(chart.DF[1:5, k])
    @test chart.DF[6:9, k] ≈ fill(-1 / 0.3^2, 4) atol = 1e-5
    family = PreWarmupHMC.configured_family(t, PreWarmupHMC.FewChartFamily(Kb))
    @test family.levels == 3
    required = ext.online_min_rows(t, family)
    @test required == 2 * (1 + family.centre_read + Kb)
    early, _ = ext.few_refit(m, X, GX, Float64.(1:N .<= required), zeros(0, 0); chains)
    @test maximum(abs, early.B) < 1e-7
    @test isdiag(early.Lp) && all(isfinite, early.Lp) && all(>(0), diag(early.Lp))
    fc = ext.online_frame_control(ext.online_default_control(t, family), t.effects, t.shared, t.form, (;))
    b = ext.online_chart_bindings(t, family; rows = N, settings = PreWarmupHMC.OnlineSettings(chains = 8))
    control, stats = b.refit(X, GX, w, chains, 4, fc)
    row = fill(NaN, ext.online_trace_length(length(stats)))
    report = (; trace = ext.online_trace_refit(row, stats, true))
    @test PreWarmupHMC.centre_picks(t, control).z == PreWarmupHMC.centre_picks(model, report).z == (:lift_z,)
    @test !hasproperty(PreWarmupHMC.centre_picks(t, report), :a)
    r = 0.2randn(rng, d)
    mapped = ext.few_frame(m, chart, r)
    @test ext.few_inverse(m, chart, mapped.x) ≈ r atol = 2e-12
    h = 1e-6
    function derivative(i)
        up, down = copy(r), copy(r)
        up[i] += h
        down[i] -= h
        (ext.few_frame(m, chart, up).f - ext.few_frame(m, chart, down).f) / (2h)
    end
    @test mapped.g ≈ derivative.(1:d) rtol = 2e-6 atol = 2e-7
end

@testset "a single effect has no residual diagonal after the level fit" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    N, J = 24, 4
    rng = Xoshiro(211)
    T, Z = randn(rng, N, 1), randn(rng, N, J)
    x = vec(T)
    y = x .* Z[:, 1]
    z = x .* Z[:, 2] .+ x.^2
    F = hcat(zeros(N), y, zeros(N, 2), zeros(N, 2), z, z)
    G = -5 .* Z .- 4 .* (F[:, 1:J] .+ F[:, J+1:end])
    cells, counts = [0.0, 2.0, 3.0, 3.0], zeros(3)
    acc = ext.few_level_start_candidates(Z, T, F, 3, counts, 0, 2)
    for (i, idx) in enumerate(([1], [2], [3, 4]))
        acc = ext.few_level_fit_candidates_put(acc, Z, G, ones(N, J), T, F, ones(N), 1, idx, i - 1,
                                                repeat(1.0:4; inner = 6), cells, counts, 0, 2, 0.0)
    end
    @test acc[7] == [0, 0, 1, 0, 2, 0]
    @test iszero(acc[1][1:2])
    @test acc[6] ≈ [0 0; -4 0; 0 -4; 0 -4] atol = 1e-5
end

@testset "compact refit across tasks" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    rng = Xoshiro(131)
    N, J, W = 128, 24, 19
    w = 0.1 .+ rand(rng, N)
    w[1:13:end] .= 0
    chains = repeat(1.0:8; inner = 16)
    chains[2] = 0.0
    T = randn(rng, N, 2)
    # A cell can be split in the model's order. Cell 2 has no effects in
    # this level, cell 4 needs no candidate and some effects have no cell.
    cells = repeat([1.0, 3, 5, 5, 0, 4], 4)
    UF = randn(rng, J, 2)
    F = randn(rng, N, J * W)
    F[:, 4:J:end] .= F[:, 3:J:end]
    F[:, 17J+1:18J] .= F[:, J+1:2J]  # tie in the last panel
    Y = F[:, J+1:2J] + 0.5F[:, 18J+1:end]
    Y[:, cells .== 4] .= 0
    # The native point callback owns mutable workspace. Only the caller
    # may use it, even when several tasks score its results.
    owner = current_task()
    function values!(dest, q)
        current_task() === owner || error("concurrent query")
        copyto!(dest, q)
    end
    data = (; values = ext.NativeFeatures(values!, J, W), pullback = nothing, data = (;), width = W)
    for declared in (0, 1)
        args = (T, F[:, 1:declared*J], Y, ones(N, J), ones(J), UF, w, chains, cells, fill(1.0 * declared, 5),
                declared, 3, W - declared, F, collect(1:J))
        picks = ext.few_pick_stored(args..., (;))
        @test picks[1:2] == [2, W] .- declared
        @test iszero(picks[[4:6; 10:12]])
        for tasks in (1, 2, 8)
            got = task_local_storage(:prewarmuphmc_refit_tasks, tasks) do
                ext.few_native_pick(args..., data)
            end
            @test got == picks
        end
    end

    # Change just the last value of the second slot after a run of equal
    # designs. Even one differing row must invalidate the previous QR.
    basis = repeat(randn(rng, N, 1), 1, 2J)
    basis[end, J+4] += 1
    ref = ext.few_basis_fit(T, basis, Y, w, 0.25)
    for tasks in (1, 3)
        fit = task_local_storage(:prewarmuphmc_refit_tasks, tasks) do
            ext.few_basis_fit(T, ext.FewBasis(basis), Y, w, 0.25)
        end
        @test isequal(fit, ref)
    end
end

# The last candidate explains both effects. Extra candidates in earlier
# blocks are distractors. The same model can be fitted with just the winner.
function pool_target(W, levels)
    function density(g, x)
        r = x[2:3] .- x[1]^2
        g .= .-x
        g[2:3] .-= 4 .* r
        g[1] += 8x[1] * sum(r)
        -0.5dot(x, x) - 2dot(r, r)
    end
    prior(mu, ls, x) = (fill!(mu, 0.0); fill!(ls, 0.0); 0.0)
    pullback(out, x, a, b, c) = (fill!(out, 0.0); nothing)
    function values!(out, x)
        for k in 1:W-1
            out[:, k] .= sin(k * x[1])
        end
        out[:, W] .= x[1]^2
    end
    function back!(g, x, C)
        fill!(g, 0.0)
        for k in 1:W-1
            g[1] += sum(C[:, k]) * k * cos(k * x[1])
        end
        g[1] += 2x[1] * sum(C[:, W])
    end
    centres = (; width = W, declared = 0, maximum = W, levels,
                cells = [1.0, 2.0], counts = zeros(2), sites = (:a, :b),
                candidates = [Symbol(:v, k) for k in 1:W], values!, pullback! = back!)
    Target(["x", "a", "b"], 2:3, ones(2), density, prior, pullback; centres, coupled = trues(2))
end

@testset "blocked centre search, compact maps and original slot IDs" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    N = 96
    X = randn(Xoshiro(42), N, 3)
    GX = similar(X)
    chains = repeat(1.0:8; inner = 12)
    for levels in ([[1, 2]], [[1], [2]])
        t = pool_target(29, levels)
        lp = [t.density(view(GX, i, :), X[i, :]) for i in 1:N]
        family = PreWarmupHMC.configured_family(t, PreWarmupHMC.FewChartFamily(1; centre_slots = 1))
        @test family.centre_width == 2
        m = ext.few_methods(t; directions = 1, rows = N, slots = 1)
        chart, _ = ext.few_refit(m, X, GX, ones(N), ext.few_omega(2, 2); chains)
        @test chart.DF[:, 2] == [29, 29]
        @test chart.DF[:, 1] ≈ fill(4.0, 2) atol = 1e-5
        control = ext.few_control_pack_features(ext.online_default_control(t, family), chart.dl, chart.UF,
                                               chart.e, chart.B, chart.m, chart.Lp, chart.DF)
        @test PreWarmupHMC.centre_picks(t, control) == (; a = (:v29,), b = (:v29,))
        r = [0.2, 0.6, -1.0]
        u = ext.few_frame(m, chart, r)
        @test ext.few_inverse(m, chart, u.x) ≈ r
        for i in 1:3
            h = zeros(3)
            h[i] = 1e-6
            @test u.g[i] ≈ (ext.few_frame(m, chart, r + h).f - ext.few_frame(m, chart, r - h).f) / 2e-6 atol = 2e-7
        end
        maps = ext.online_chart_maps(t, family; data = (;))
        fc = ext.online_frame_control(control, t.effects, t.shared, t.form, (;))
        entries = PreWarmupHMC.online_entries(t; chains = 8, family, rows = N, refit_tasks = 2, prepare = false)
        refit = ext.entry_part(entries, :refit, :binding).refit
        @test refit.state.default_tasks == 2
        parallel = refit(X, GX, ones(N), chains, 4, fc)
        serial = task_local_storage(:prewarmuphmc_refit_tasks, 1) do
            refit(X, GX, ones(N), chains, 4, fc)
        end
        @test isequal(parallel, serial)
        @test parallel[1] == control
        rr, f, gg = maps.frame_rows(X, GX, lp, fc)
        @test maps.model_points(rr, fc) ≈ X
        @test maps.sits(X, fc)
        bad = copy(chart.DF)
        bad[1, 2] = 29.5
        malformed = ext.few_control_pack_features(control, chart.dl, chart.UF, chart.e, chart.B, chart.m, chart.Lp, bad)
        @test !maps.sits(X, ext.online_frame_control(malformed, t.effects, t.shared, t.form, (;)))
        @test_throws ArgumentError PreWarmupHMC.centre_picks(t, malformed)
        x, g, l = maps.model_rows(rr, gg, f, fc)
        @test x ≈ X && l ≈ lp && g ≈ GX
    end
end

# Bytes of the numbers in every array of at least 128 entries that `x` holds. `Base.summarysize` would also follow the
# prepared code into this package's extension and count that module's globals.
function held_numbers(x, seen = IdDict{Any,Nothing}())
    (isbits(x) || x isa Union{Type,Module,Method,Core.MethodInstance,Symbol,String} || haskey(seen, x)) && return 0
    seen[x] = nothing
    x isa Array{<:Union{Float64,Int,Bool}} && return length(x) >= 128 ? sizeof(x) : 0
    x isa Array && return sum(i -> isassigned(x, i) ? held_numbers(x[i], seen) : 0, eachindex(x); init = 0)
    x isa AbstractDict && return sum(v -> held_numbers(v, seen), values(x); init = 0)
    sum(i -> isdefined(x, i) ? held_numbers(getfield(x, i), seen) : 0, 1:nfields(x); init = 0)
end

@testset "a refit's storage: one location an effect, one window size, and within the estimate" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    P = PreWarmupHMC
    rng = Xoshiro(97)
    X = randn(rng, 512, 3)
    GX = similar(X)
    chains = repeat(1.0:8; outer = 64)
    # Pools of at most 16 candidates keep every feature in the rows, wider ones read a point at a time.
    for W in (9, 29), levels in ([[1, 2]], [[1], [2]])
        t = pool_target(W, levels)
        lp = [t.density(view(GX, i, :), X[i, :]) for i in 1:512]
        held(slots) = map((128, 256)) do n
            family = P.configured_family(t, P.FewChartFamily(1; centre_slots = slots))
            b = ext.online_chart_bindings(t, family; rows = n, settings = P.default_settings(t; chains = 8), data = (;))
            fc(c) = ext.online_frame_control(c, t.effects, t.shared, t.form, (;))
            control, _ = b.refit(X[1:n, :], GX[1:n, :], ones(n), chains[1:n], 4, fc(ext.online_default_control(t, family)))
            b.frame_rows(X[1:n, :], GX[1:n, :], lp[1:n], fc(control))
            layout = ext.chart_layout(family, 2, 1, 1, W, 0, 2; compact = P.compact_centres(t))
            held_numbers((b.refit.state.prepared, b.frame_rows.maps.prepared)), 8 * layout.held
        end
        # What a row adds, from two window sizes: the other arrays do not grow with the window.
        a_row(h) = (h[2][1] - h[1][1]) / 128
        one = held(1)
        @test 0 < a_row(one) <= one[1][2]
        W == 29 && @test a_row(held(8)) == a_row(one)
    end
    # A growing window's outgrown sizes go. Coming back to one gives the same chart.
    t = pool_target(29, [[1, 2]])
    lp = [t.density(view(GX, i, :), X[i, :]) for i in 1:512]
    family = P.configured_family(t, P.FewChartFamily(1; centre_slots = 1))
    b = ext.online_chart_bindings(t, family; rows = 512, settings = P.default_settings(t; chains = 8), data = (;))
    fc = ext.online_frame_control(ext.online_default_control(t, family), t.effects, t.shared, t.form, (;))
    fit(n) = b.refit(X, GX, [i <= n ? 1.0 : 0.0 for i in 1:512], chains, 4, fc)
    sizes() = sort!(collect(keys(b.refit.state.prepared)))
    small = fit(60)
    first128 = fit(100)
    @test sizes() == [64, 128]
    fit(512)
    @test sizes() == [64, 512]
    # (a refit's report leaves the numbers it has none for NaN)
    @test isequal(fit(100), first128) && isequal(fit(60), small)
    @test sizes() == [64, 128]
    learned = ext.online_frame_control(small[1], t.effects, t.shared, t.form, (;))
    into(n) = b.frame_rows(X[1:n, :], GX[1:n, :], lp[1:n], learned)
    first80 = into(80)
    foreach(into, (8, 128, 80, 256, 80, 512))
    @test sort!(collect(keys(b.frame_rows.maps.prepared))) == [(:frame_rows, 8), (:frame_rows, 80), (:frame_rows, 512)]
    @test into(80) == first80
    # Every refit maps the newest segment, with more than 64 chains a row a chain, and the window. None of these sizes
    # is prepared again at the next refit of the same window.
    @test [ext.few_kept_maps(C, 5) for C in (4, 8, 64, 65)] == [1, 2, 2, 3]
    maps = ext.online_chart_maps(t, family; data = (;), kept = 3)
    refit_maps() = (foreach(n -> maps.frame_rows(X[1:n, :], GX[1:n, :], lp[1:n], learned), (300, 70, 300, 512));
                    copy(maps.frame_rows.maps.prepared))
    first_maps, second_maps = refit_maps(), refit_maps()
    @test length(first_maps) == 3 && all(second_maps[k] === v for (k, v) in first_maps)
end

@testset "automatic centre blocks on a deferred model target" begin
    binding = WIDE_POOL_MODEL() | (; y = [0.2, 0.6])
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    cells = (; z = (; location = 0.0, log_scale = 0.0, target = 0.0, coupled = true))
    t = Target(built, plan; cells)
    @test_throws ArgumentError PreWarmupHMC.online_entries(t; chains = 4, memory_limit_bytes = 1)
    entries = PreWarmupHMC.online_entries(t; chains = 4)
    W = length(PreWarmupHMC.centre_candidate_names(t))
    @test entries.memory.candidate_count == W > 16
    @test entries.memory.active_width == 8
    @test PreWarmupHMC.configured_family(t, PreWarmupHMC.default_family(t)).centre_width == 16
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    bindings = ext.online_bindings(t)
    data = (; values = bindings.features, pullback = bindings.feature_pullback, data = (;), width = W)
    X = randn(Xoshiro(487), 3, length(t.names)) ./ 10
    for offset in 0:8:W-1
        n = min(W - offset, 8)
        block = ext.few_native_panel(X, [1, 2], offset, n, data)
        @test size(block) == (3, 16)
        for row in 1:3
            expected = bindings.features(X[row, :], (;))
            @test block[row, 1:2n] == vec(expected[:, offset+1:offset+n])
            @test iszero(block[row, 2n+1:end])
        end
    end
    @test t.density.sampler === t.centres.pullback!.prepared === nothing
    # The closed kernels an emitted entry carries: the refit and the maps give the native ones' numbers, and each
    # row's features stay behind its location there too. (bench/centre_targets.jl emits them to JAX and C++.)
    model = PreWarmupHMC.online_rkppl_model(built, plan; cells)
    family = PreWarmupHMC.configured_family(t, PreWarmupHMC.FewChartFamily(1; centre_slots = 2))
    settings = PreWarmupHMC.default_settings(t; chains = 8)
    rng, n = Xoshiro(488), 64
    X = randn(rng, n, 3) ./ 4
    GX, lp = similar(X), zeros(n)
    for i in 1:n
        g = zeros(3)
        lp[i] = t.density(g, X[i, :])
        GX[i, :] = g
    end
    chains = Float64[1 + mod(i, 8) for i in 1:n]
    native = ext.online_chart_bindings(t, family; rows = n, settings, data = model.data)
    E = PreWarmupHMC.online_entries(model; chains = 8, rows = n, settings, family, prepare = false)
    closed = E.bindings
    # The closed kernels make their arrays in each call and keep none for a window size, so the estimate is the same.
    @test E.memory.bytes_per_row == PreWarmupHMC.chart_memory(t; chains = 8, rows = n, settings, family).bytes_per_row
    fc(control) = ext.online_frame_control(control, t.effects, t.shared, t.form, model.data)
    start = fc(ext.online_default_control(t, family))
    call(kernel, args...) = Base.invokelatest(kernel.prepared, args...)
    control, numbers = native.refit(X, GX, ones(n), chains, 4, start)
    got = call(closed.refit, X, GX, ones(n), chains, 4, start)
    @test any(>(0), control)
    @test got[1] ≈ control rtol = 1e-7
    @test PreWarmupHMC.centre_picks(t, got[1]) == PreWarmupHMC.centre_picks(t, control)
    learned = fc(control)
    R, F, G = native.frame_rows(X, GX, lp, learned)
    value, gradient = call(closed.vg_frame, R[1, :], learned)
    @test value ≈ F[1] && gradient ≈ G[1, :]
    @test all(map(≈, Tuple(call(closed.frame_rows, X, GX, lp, learned)), (R, F, G)))
    @test all(map(≈, Tuple(call(closed.model_rows, R, G, F, learned)), (X, GX, lp)))
    @test call(closed.sits, X, learned) && call(closed.model_points, R, learned) ≈ X
end

@testset "a replicate reuses the validated layout and prepares work space of its own" begin
    binding = CANDIDATE_MODEL(; noise = 0.4) | (; y = [0.2, -0.5, 0.3])
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    # Queried endpoints and the automatic candidate pool: both queries of a target.
    cells = (; z = (; location = :cross, log_scale = :square, target = 0.0, coupled = true))
    t = Target(built, plan; cells)
    r = PreWarmupHMC.replicates(t, 2)[2]
    @test r !== t && r.names == t.names && r.effects == t.effects && r.form == t.form && r.coupled == t.coupled
    # The candidates and their layout come from the target's analysis; the model's values are not listed again.
    @test r.centres.wanted === t.centres.wanted
    @test PreWarmupHMC.centre_identity(r) == PreWarmupHMC.centre_identity(t)
    # The buffered centre values and the sampler keep work space, so each target has its own.
    @test r.centres.values!.query !== t.centres.values!.query
    @test r.density.sampler !== nothing && r.density.sampler !== t.density.sampler
    J, d, W = length(t.effects), length(t.names), PreWarmupHMC.centre_width(t)
    @test W > 0
    x = randn(Xoshiro(3), d) ./ 3
    vt, vr = zeros(J, W), zeros(J, W)
    t.centres.values!(vt, x)
    r.centres.values!(vr, x)
    @test vt == vr
    cot = randn(Xoshiro(4), J, W)
    gt, gr = zeros(d), zeros(d)
    t.centres.pullback!(gt, x, cot)
    r.centres.pullback!(gr, x, cot)
    @test gt == gr
    mt, lt, mr, lr = zeros(J), zeros(J), zeros(J), zeros(J)
    @test t.prior(mt, lt, x) == r.prior(mr, lr, x)
    @test mt == mr && lt == lr
    cmu, cls = randn(Xoshiro(5), J), randn(Xoshiro(6), J)
    pt, pr = zeros(d), zeros(d)
    t.pullback(pt, x, cmu, cls, 0.0)
    r.pullback(pr, x, cmu, cls, 0.0)
    @test pt == pr
    dt, dr = zeros(d), zeros(d)
    @test t.density(dt, x) == r.density(dr, x)
    @test dt == dr
end
