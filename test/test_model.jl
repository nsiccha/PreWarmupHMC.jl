if Base.find_package("Treebars") !== nothing
    import Treebars
end

@testset "a ReactiveKernelsPPL model with its cells" begin
    plan, built = toy_model()
    cells = (x = (location = :m, log_scale = :x_ls, target = 1.0),)
    t = Target(built, plan; cells)
    d, J = length(t.names), length(TOY_Y)
    @test d == J + 2
    @test length(t.effects) == J
    @test t.names[t.shared] == ["m", "s"]
    @test t.names[t.effects] == ["x.$j" for j in 1:J]
    @test t.form == ones(J)

    u = collect(range(-0.4, 0.6; length = d))
    g = zeros(d)
    lp = t.density(g, u)
    @test isfinite(lp)
    @test g ≈ numerical_gradient(x -> t.density(zeros(d), x), u) rtol = 1e-6

    # the prior location is m; the prior log scale is log s, which is the model's own coordinate for s
    im, is = findfirst(==("m"), t.names), findfirst(==("s"), t.names)
    mu, ls = zeros(J), zeros(J)
    t.prior(mu, ls, u)
    @test mu == fill(u[im], J)
    @test ls ≈ fill(u[is], J)
    cmu, cls = collect(1.0:J), collect(0.5:0.5:J/2)
    out = fill(NaN, d)
    @test t.prior(mu, ls, u) == 0
    t.pullback(out, u, cmu, cls, 7.0)
    @test out[im] ≈ sum(cmu)
    @test out[is] ≈ sum(cls)
    @test all(iszero, out[t.effects])

    # a constant location, and what is refused
    constant = Target(built, plan; cells = (x = (location = 0.5, log_scale = :x_ls, target = 1.0),))
    constant.prior(mu, ls, u)
    @test mu == fill(0.5, J)
    @test_throws ArgumentError Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls),))
    @test_throws ArgumentError Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 0.5),))
    @test_throws ArgumentError Target(built, plan; cells, noise_log_scale = :x)

    # a coupled cell: the data hold its effects only in combination, and the entries' default chart is the
    # few-directions one; cells are not coupled unless they say so
    @test t.coupled == falses(J) && PreWarmupHMC.default_family(t) == PreWarmupHMC.EffectChartFamily()
    coupled = Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 1.0, coupled = true),))
    @test coupled.coupled == trues(J) && PreWarmupHMC.default_family(coupled) == PreWarmupHMC.FewChartFamily(8)
    @test coupled.effects == t.effects && coupled.form == t.form
    # `coupled` is true or false (Target's docstring)
    @test_throws ArgumentError Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 1.0, coupled = 1),))

    # a declared noise scale: its logarithm and how it moves with the coordinates
    plan, built = toy_noisy_model()
    noisy = Target(built, plan; cells, noise_log_scale = :sigma_ls)
    @test noisy.names[noisy.shared] == ["m", "s", "sigma"]
    v = collect(range(-0.4, 0.6; length = length(noisy.names)))
    @test noisy.prior(mu, ls, v) ≈ v[3]
    out = fill(NaN, length(noisy.names))
    noisy.pullback(out, v, zeros(J), zeros(J), 2.5)
    @test out ≈ [0.0, 0.0, 2.5, zeros(J)...]
end

# `progress`: a Treebars node shows the phases of what `Target` compiles, under that node, and changes no result.
if Base.find_package("Treebars") !== nothing
    @testset "a target shows the phases of its preparation" begin
        plan, built = toy_model()
        cells = (x = (location = :m, log_scale = :x_ls, target = 1.0),)
        plain = Target(built, plan; cells)
        root = Treebars.initialize_progress!(:state; description = "host")
        shown = Target(built, plan; cells, progress = root)
        rows = split(Treebars.render_text(root), '\n')
        row(label) = findfirst(contains(label), rows)
        depth(label) = first(findfirst(r"[·▶✓↺✗⊘]", rows[row(label)]))
        mine = ("prepare the density program", "prepare its gradient", "prepare the query program", "prepare its derivative")
        @test issorted(map(row, mine)) && allequal(map(depth, mine)) && depth(first(mine)) > depth("host")
        # ReactiveKernels' own phases, the native compile among them, under the gradient's
        compile = "prepare, compile and check the derivative"
        @test row("prepare its gradient") < row(compile) < row("prepare the query program")
        @test depth(compile) > depth("prepare its gradient")
        Treebars.finalize_progress!(root)

        d, J = length(plain.names), length(plain.effects)
        u = collect(range(-0.4, 0.6; length = d))
        g, h = zeros(d), zeros(d)
        @test shown.density(g, u) == plain.density(h, u) && g == h
        out, want = zeros(d), zeros(d)
        shown.pullback(out, u, ones(J), ones(J), 1.0)
        plain.pullback(want, u, ones(J), ones(J), 1.0)
        @test out == want && shown.names == plain.names
    end
end
