@testset "direction" begin
    # log density -0.5 x' A x: gradient -A x
    A = [4.0 1.0 0.0; 1.0 3.0 0.5; 0.0 0.5 2.0]
    grad(x) = -A * x
    Q = [[1.0, -2.0, 0.5], [0.7, -1.2, 0.6], [0.2, -0.9, 0.1], [0.1, -0.2, 0.3]]
    G = grad.(Q)

    # no pair: along the gradient, of unit length at most
    p, pairs = PreWarmupHMC.direction(Q[end:end], G[end:end], nothing)
    @test pairs == 0
    @test p ≈ G[end] ./ max(norm(G[end]), 1.0)
    p, _ = PreWarmupHMC.direction([[10.0, 0.0, 0.0]], [grad([10.0, 0.0, 0.0])], nothing)
    @test norm(p) ≈ 1

    # with pairs: the BFGS inverse-Hessian recursion written out, applied to the newest gradient
    function written_out(first_metric)
        H = Matrix(Diagonal(first_metric))
        for i in 1:length(Q)-1
            s, y = Q[i+1] - Q[i], -(G[i+1] - G[i])
            rho = 1 / dot(s, y)
            H = (I - rho * s * y') * H * (I - rho * y * s') + rho * s * s'
        end
        H * G[end]
    end
    s, y = Q[end] - Q[end-1], -(G[end] - G[end-1])
    whole = dot(s, y) / dot(y, y)
    p, pairs = PreWarmupHMC.direction(Q, G, nothing)
    @test pairs == 3
    @test p ≈ written_out(fill(whole, 3))
    @test dot(p, G[end]) > 0
    blocks = [true, false, true]
    shared = dot(s[blocks], y[blocks]) / dot(y[blocks], y[blocks])
    p, pairs = PreWarmupHMC.direction(Q, G, blocks)
    @test pairs == 3
    @test p ≈ written_out([shared, 1.0, shared])

    # a pair without positive curvature is left out
    p, pairs = PreWarmupHMC.direction([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], nothing)
    @test pairs == 0
end
