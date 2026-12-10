@testset "shared stand-ins" begin
    # points whose pulls are exactly those of Gaussian observations whose location moves with the shared parameters:
    # pull = D + B . theta - kappa * effect
    M, J, p = 60, 3, 2
    kappa = [0.25, 4.0, 1.0]
    D = [0.5, -1.0, 2.0]
    B = [0.3 0.0; -0.2 0.5; 0.0 0.0]
    theta = [sin(1.7b + k) for b in 1:M, k in 1:p]
    centered = [cos(0.9b * j) + 0.3j for b in 1:M, j in 1:J]
    pull = [D[j] + dot(B[j, :], theta[b, :]) - kappa[j] * centered[b, j] for b in 1:M, j in 1:J]
    ls = [0.4 + 0.1 * sin(b + j) for b in 1:M, j in 1:J]
    S, loss = PreWarmupHMC.solve_standins(centered, pull, ls, theta)
    @test S.kappa ≈ kappa rtol = 1e-5
    @test S.D ≈ D atol = 1e-4
    @test S.B ≈ B atol = 1e-4
    @test all(<(1e-8), loss)

    # with a noise scale that differs from point to point, the stand-ins are those of unit noise
    lambda = [0.3 * sin(2.3b) for b in 1:M]
    scaled = pull .* exp.(-2 .* lambda)
    S, loss = PreWarmupHMC.solve_standins(centered, scaled, ls, theta, lambda)
    @test S.kappa ≈ kappa rtol = 1e-5
    @test S.D ≈ D atol = 1e-4
    @test S.B ≈ B atol = 1e-4
    @test all(<(1e-8), loss)

    # an effect on which the data do not pull at all gets no stand-in
    pull[:, 3] .= 0.0
    S, _ = PreWarmupHMC.solve_standins(centered, pull, ls, theta)
    @test S.kappa[3] == 0
    @test abs(S.D[3]) < 1e-12

    # the profile's coefficients are the weighted least-squares solution: the loss is not lower at other candidates
    pull = [D[j] - kappa[j] * centered[b, j] + 0.3 * sin(3.1b + j) for b in 1:M, j in 1:J]
    S, loss = PreWarmupHMC.solve_standins(centered, pull, ls, theta)
    X = hcat(ones(M), (theta .- mean(theta; dims = 1)) ./ std(theta; dims = 1, corrected = false))
    precision = exp.(-2 .* ls)
    for factor in (0.8, 0.95, 1.05, 1.25)
        _, other = PreWarmupHMC.profile(S.kappa .* factor, centered, pull, precision, X)
        @test all(other .>= loss .- 1e-12)
    end
end
