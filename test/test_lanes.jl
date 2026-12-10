@testset "lanes" begin
    plan, built = toy_model()
    t = Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 1.0),))
    d, J, n = length(t.names), length(TOY_Y), 24
    x0 = toy_starts(t, n)

    ends = lanes(t, x0)
    @test all(ended(ends))
    @test ends.rounds < 100
    @test all(>(1), ends.gradients)
    @test sum(ends.gradients) < 100n
    # the observations are Gaussian, so each stand-in is its observation: precision 1 / noise^2, location y
    @test ends.standins.kappa ≈ 1 ./ TOY_NOISE .^ 2 rtol = 1e-3
    @test ends.standins.D ≈ TOY_Y ./ TOY_NOISE .^ 2 rtol = 1e-3
    @test maximum(abs, ends.standins.B) < 1e-3
    # every lane ends at the same point, where the gradient in the lanes' coordinates vanishes
    @test maximum(abs, ends.x .- ends.x[:, 1]) < 1e-3
    g = zeros(d)
    lp = t.density(g, ends.x[:, 1])
    _, _, gq = PreWarmupHMC.rewrite(t, ends.standins, ends.x[:, 1], g, lp)
    @test maximum(abs, gq) < 1e-3
    @test ends.lp[1] ≈ lp

    # nothing is random: the same starting points give the same lanes
    again = lanes(t, x0; record = true)
    @test again.x == ends.x
    @test again.gradients == ends.gradients
    @test all(size(again.paths[i]) == (d, ends.steps[i] + 1) for i in 1:n)
    @test all(again.paths[i][:, 1] == x0[:, i] && again.paths[i][:, end] == ends.x[:, i] for i in 1:n)

    # the control without stand-ins ends too, somewhere else: at the largest of the noncentered density
    control = lanes(t, x0; coordinates = :prior)
    @test control.solves == 0
    @test all(iszero, control.standins.kappa)

    @test lanes(t, x0; max_rounds = 2).status == fill(:still_moving, n)
    @test_throws ArgumentError lanes(t, x0; coordinates = :own)
    @test_throws DimensionMismatch lanes(t, x0[1:3, :])

    # a starting point without a finite log density: that lane takes no step, the others are not disturbed
    broken = copy(x0)
    broken[1, 2] = NaN
    some = lanes(t, broken)
    @test some.status[2] === :nonfinite_start
    @test some.steps[2] == 0 && some.gradients[2] == 1
    @test all(ended(some)[[1; 3:n]])
    @test !any(ended(some)[2:2])

    # with the noise scale declared, a stand-in is its observation in units of the noise: precision 1, location y
    plan, built = toy_noisy_model()
    noisy = Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 1.0),), noise_log_scale = :sigma_ls)
    ends = lanes(noisy, toy_starts(noisy, n))
    @test all(ended(ends))
    @test ends.standins.kappa ≈ ones(J) rtol = 1e-3
    @test ends.standins.D ≈ TOY_Y rtol = 1e-3
    @test maximum(abs, ends.standins.B) < 1e-3
    @test maximum(abs, ends.x .- ends.x[:, 1]) < 1e-3
end
