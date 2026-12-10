@testset "lane coordinates" begin
    y, s, c = [1.0, -2.0, 0.5, 3.0], [1.0, 0.5, 2.0, 1.5], [0.3, -1.0, 0.0, 2.0]
    B = [0.1 0.0 -0.3 0.2; 0.0 0.2 0.1 -0.1; 0.0 0.0 0.0 0.0; -0.2 0.1 0.4 0.3]
    for noisy in (false, true), form in ([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0])
        p = noisy ? 4 : 3
        S = StandIns([0.4, -0.2, 0.0, 1.0], B[:, 1:p], [0.5, 2.0, 0.0, 0.1])
        q = vcat([0.3, -0.4, 0.7, 0.25][1:p], [0.2, -1.1, 0.6, 1.4])
        t = toy_target(y, s, c, form; noisy)
        # the model's own gradient is right
        g = zeros(p + 4)
        t.density(g, q)
        @test g ≈ numerical_gradient(x -> t.density(zeros(p + 4), x), q) rtol = 1e-6
        # there and back
        x, P = PreWarmupHMC.to_model(t, S, q)
        back, _ = PreWarmupHMC.from_model(t, S, x)
        @test back ≈ q rtol = 1e-12
        @test x[t.shared] == q[t.shared]
        @test P.lambda == (noisy ? q[4] : 0.0)
        # the gradient in lane coordinates is the gradient of the log density in lane coordinates
        f(z) = PreWarmupHMC.evaluate(t, S, z).f
        e = PreWarmupHMC.evaluate(t, S, q)
        @test e.finite
        @test e.gq ≈ numerical_gradient(f, q) rtol = 1e-6
        # a stored point written in the coordinates gives the same numbers without a gradient of the model
        q2, f2, g2 = PreWarmupHMC.rewrite(t, S, e.x, e.gx, e.lp)
        @test q2 ≈ q rtol = 1e-12
        @test f2 ≈ e.f rtol = 1e-12
        @test g2 ≈ e.gq rtol = 1e-10
    end
    # without stand-ins a centered effect's lane coordinate is the noncentered one
    q = [0.3, -0.4, 0.7, 0.2, -1.1, 0.6, 1.4]
    t = toy_target(y, s, c, ones(4))
    x, _ = PreWarmupHMC.to_model(t, StandIns(4, 3), q)
    @test x[4:7] ≈ (q[1] .+ c .* q[3]) .+ exp(q[2]) .* q[4:7]
    @test_throws ArgumentError toy_target(y, s, c, [1.0, 0.5, 1.0, 1.0])
end
