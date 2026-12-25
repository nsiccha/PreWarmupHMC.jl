# The metric's few directions (ext/online_metric.jl): on a Gaussian target with a few tight and wide directions, the
# kernel takes the directions an exact eigendecomposition of the same estimator takes (to the range finder's accuracy,
# two power iterations), they are orthonormal, rows of zero weight do not count, and the metric they give conditions
# the target better than the diagonal alone. The stiffness `online_metric_stiffness` (the widest scale times the largest
# average curvature in the metric's coordinates) is the exact one of the rows' weighted covariances.
using ReactiveKernelMethods
using Random

@testset "metric directions" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    rng = Xoshiro(17)
    d, k, thr = 40, 4, log(1.5)
    sd = exp.(1.5 .* (2 .* rand(rng, d) .- 1))
    Q = Matrix(qr(randn(rng, d, 4)).Q)[:, 1:4]
    C = Matrix(1.0I, d, d) + (1 / 64 - 1) * Q[:, 1:2] * Q[:, 1:2]' + (64 - 1) * Q[:, 3:4] * Q[:, 3:4]'
    Sig = Diagonal(sd) * C * Diagonal(sd)
    P = inv(Sig)
    L = cholesky(Symmetric(Sig)).L
    n = 48
    X = Matrix((L * randn(rng, d, n))')
    G = -(X * P)
    D = sqrt.(vec(var(X; dims = 1)) ./ vec(var(G; dims = 1)))
    omega = randn(Xoshiro(5), d, ext.online_metric_width(d, k))
    U, S, count = ext.online_metric_directions(X, G, ones(n), D, omega, k, thr)
    @test 1 <= count <= k
    @test U[:, 1:count]' * U[:, 1:count] ≈ I atol = 1e-10
    @test all(U[:, count+1:end] .== 0) && all(S[count+1:end] .== 1)
    # the same estimator with exact eigenvectors: the leading 2k of each scaled covariance as candidates
    s = sqrt.(D)
    Y = (X .- mean(X; dims = 1)) ./ s'
    H = (G .- mean(G; dims = 1)) .* s'
    cands = Vector{Float64}[]
    for M in (Y, H)
        e = eigen(Symmetric(M' * M))
        for j in sortperm(e.values; rev = true)[1:2k]
            push!(cands, e.vectors[:, j])
        end
    end
    Ur, Sr = Vector{Float64}[], Float64[]
    for _ in 1:k
        best = (0.0, Float64[], 1.0)
        for c in cands
            v = copy(c)
            foreach(u -> (v .-= dot(u, v) .* u), Ur)
            norm(v) < 1e-8 && continue
            v ./= norm(v)
            r = std(Y * v) / std(H * v)
            abs(log(r)) > best[1] && (best = (abs(log(r)), v, r))
        end
        best[1] > thr || break
        push!(Ur, best[2])
        push!(Sr, best[3])
    end
    @test count == length(Ur)
    @test S[1:count] ≈ Sr rtol = 1e-3
    @test abs.(U[:, 1:count]' * reduce(hcat, Ur)) ≈ I atol = 1e-4
    # the metric conditions the target better than the diagonal
    condition(A) = (e = eigvals(Symmetric(A \ Sig / A')); sqrt(e[end] / e[1]))
    A0 = Diagonal(sqrt.(D))
    A1 = A0 * (I + U * Diagonal(sqrt.(S) .- 1) * U')
    @test condition(A1) < condition(A0) / 3
    # rows of zero weight do not count, whatever they hold; no weight at all takes no direction
    Xw = vcat(X, fill(1e6, 8, d))
    Gw = vcat(G, fill(-1e6, 8, d))
    w = vcat(ones(n), zeros(8))
    Uw, Sw, cw = ext.online_metric_directions(Xw, Gw, w, D, omega, k, thr)
    @test cw == count && Sw ≈ S && Uw ≈ U
    @test ext.online_metric_directions(Xw, Gw, zeros(n + 8), D, omega, k, thr)[3] == 0
    # the stiffness: exact from the rows' weighted covariances, for no metric, the diagonal and the directions
    Sx = cov(X; corrected = false)
    Sg = cov(G; corrected = false)
    exact(A) = sqrt(eigmax(Symmetric(A \ Sx / A')) * eigmax(Symmetric(A' * Sg * A)))
    Uz, Sone = zeros(d, k), ones(k)
    b_none = ext.online_metric_stiffness(X, G, ones(n), ones(d), Uz, Sone, omega)
    b_diag = ext.online_metric_stiffness(X, G, ones(n), D, Uz, Sone, omega)
    b_dirs = ext.online_metric_stiffness(X, G, ones(n), D, U, S, omega)
    @test b_none ≈ exact(Matrix(1.0I, d, d)) rtol = 1e-6
    @test b_diag ≈ exact(Matrix(A0)) rtol = 1e-6
    # a metric that fits leaves the leading eigenvalues close together, where two power iterations converge slower
    @test b_dirs ≈ exact(A1) rtol = 1e-3
    @test b_dirs < b_diag
    # zero-weight rows do not count; no weight at all gives NaN
    @test ext.online_metric_stiffness(Xw, Gw, w, D, U, S, omega) ≈ b_dirs rtol = 1e-10
    @test isnan(ext.online_metric_stiffness(Xw, Gw, zeros(n + 8), D, U, S, omega))
end

# Few rows, as the starting points are, leave directions in which the rows or their gradients do not vary. What is
# computed there is rounding error, and the ratio of two of them says nothing: such a direction gave the metric a
# variance of 1e8 or 1e-8, for about one start in ten of four chains in 8 coordinates.
@testset "metric directions of fewer rows than coordinates" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    d = 8
    omega = ext.few_omega(d, ext.online_metric_width(d, d))
    for n in 2:7
        taken, spread, ratio = 0, Inf, 0.0
        for seed in 1:300
            rng = Xoshiro(seed)
            X, G = randn(rng, n, d), randn(rng, n, d)
            D = sqrt.(vec(var(X; dims = 1)) ./ vec(var(G; dims = 1)))
            U, S, count = ext.online_metric_directions(X, G, ones(n), D, omega, d, log(1.5))
            Y = (X .- mean(X; dims = 1)) ./ sqrt.(D)'
            H = (G .- mean(G; dims = 1)) .* sqrt.(D)'
            for l in 1:count
                y, h = norm(Y * U[:, l]), norm(H * U[:, l])
                spread = min(spread, y / opnorm(Y), h / opnorm(H))
                ratio = max(ratio, abs(log(S[l] * h / y)))
            end
            taken += count
        end
        @test taken > 200 && spread > 1e-5 && ratio < 1e-6
    end
end

@testset "held-out metric comparison" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    # Symmetric pairs give exact covariance, with no Monte Carlo decisions.
    Z = [1.0 0.0; -1.0 0.0; 0.0 1.0; 0.0 -1.0]
    unit, empty_U, empty_S = ones(2), zeros(2, 1), ones(1)
    omega = [0.63 -1.1; -0.75 0.11]
    function select_rows(X, G, diagonal, V, T, D, U, S)
        ext.online_metric_select(X, G, fill(true, 4), D, U, S, diagonal, V, T, omega)
    end
    axis = [16., 1.]
    u = reshape([sqrt(0.5), sqrt(0.5)], 2, 1)
    # A formerly useful correction can become harmful in the new chart.
    reset = select_rows(Z, -Z, axis, u, [16.], axis, u, [3.])
    @test reset[4] == 1
    @test reset[1:3] == (unit, empty_U, empty_S)
    # A well-fitted diagonal beats both the unit metric and unnecessary directions.
    XD, GD = Z * Diagonal(sqrt.(axis)), -Z * Diagonal(1 ./ sqrt.(axis))
    diag = select_rows(XD, GD, axis, u, [16.], unit, empty_U, empty_S)
    @test diag[4] == 2 && diag[1:3] == (axis, empty_U, empty_S)
    @test diag[5][3] ≈ 0.5
    # Fresh rows prefer the actual coupled correction. The next comparison ties.
    A = Diagonal(sqrt.(axis)) * (I + 3.0 * u * u')
    X, G = Z * A', -Z / A
    low = select_rows(X, G, axis, u, [16.], unit, empty_U, empty_S)
    @test low[4] == 3 && low[1:3] == (axis, u, [16.])
    @test low[5][4] < minimum(low[5][1:3])
    @test select_rows(X, G, axis, u, [16.], axis, u, [16.])[4] == 0
    @test select_rows(Z, zero(Z), axis, u, [16.], axis, u, [3.])[4] == 0

    # Train only on old bulk rows. The window includes the newest segment, but
    # corrupting those copies, or a zero-weight row, must leave the fit unchanged.
    function refit(old, oldg, fresh, freshg, watch, k, excluded)
        WX = vcat(old, fill(excluded, 6, 2))
        WG = vcat(oldg, fill(excluded, 6, 2))
        w = vcat(ones(4), 0.0, ones(5))
        stamps = vcat(ones(5), fill(2.0, 5))
        ext.online_metric_refit(WX, WG, w, stamps, 2.0, vcat(fresh, [NaN Inf]),
            vcat(freshg, [-Inf NaN]), vcat(watch, false), unit, zeros(2, k), ones(k), omega, log(1.5))
    end
    watched = fill(true, 4)
    for k in (0, 1)
        fitted = refit(XD, GD, XD, GD, watched, k, 1e6)
        @test fitted[4] == 2 && fitted[1] ≈ axis
        @test isequal(fitted, refit(XD, GD, XD, GD, watched, k, NaN))
        @test refit(XD, GD, Z, -Z, watched, k, 1e6)[4] == 0
        @test refit(XD, GD, XD, GD, [true, false, false, false], k, 1e6)[4] == 0
    end
end

@testset "metric from completed draws lanes" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    # First four lanes are finite stopped draws. Next come a lane still running,
    # an optimizer stop, a lane left behind and three invalid endpoints.
    X = [2.0 0.0; -2.0 0.0; 0.0 3.0; 0.0 -3.0]
    G = -X ./ [4.0 9.0]
    W = fill(1e8, 8, 10)
    W[1:2, 1:4] .= X'
    W[3, 1:4] .= [-1., -3., -2., -4.]
    W[4:5, 1:4] .= G'
    W[1, 8] = Inf
    W[3, 9] = -Inf
    W[5, 10] = NaN
    stop = fill(3., 10)
    stop[5] = -1.
    lo, hi, left = fill(-5., 10), zeros(10), zeros(10)
    lo[6], hi[6] = Inf, -Inf
    left[7] = 1.
    omega = [1.0 0.0; 0.0 1.0]
    fit(k) = ext.first_endpoint_metric(W, stop, lo, hi, left, omega, k, log(1.5))
    for k in (0, 2)
        m = fit(k)
        @test m[5] == 4 && m[1] ≈ zeros(2) && m[2] ≈ [4., 9.]
        @test m == ext.online_metric_fit(X, G, ones(4), omega, k, log(1.5))
        @test m[3] == zeros(2, k) && m[4] == ones(k)
    end
    # The metric estimator can still detect the rotated scales in the same lanes.
    R = [1.0 1.0; -1.0 1.0] ./ sqrt(2)
    W[1:2, 1:4] .= R * Diagonal([0.1, 10.]) * X'
    W[4:5, 1:4] .= R * Diagonal([10., 0.1]) * G'
    m = fit(2)
    @test m[5] == 4 && any(m[4] .!= 1.0)
    @test m[3]' * m[3] ≈ I atol = 1e-10
    stop[2:4] .= -1.
    @test fit(2)[2:5] == (ones(2), zeros(2, 2), ones(2), 1)
    stop[1] = -1.
    @test fit(2) == (zeros(2), ones(2), zeros(2, 2), ones(2), 0)
end

@testset "metric in the accepted frame" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    weights, watched = ext.online_metric_bulk([0., 0.4, 0.8, 1.], [1., -50., -4., NaN],
        [false, true, true, true], [2., -4., -5., NaN], -4.)
    @test weights == [0., 0., 0.8, 0.]
    @test watched == [false, true, false, false]
    @test !ext.online_frame_changed([1., 3.], [1., 3.])
    @test ext.online_frame_changed([1., 3.], [1., 4.])
    # The window contains the fresh segment with corrupted coordinates.
    # No held-out value may leak into training. Only the earlier rows and the supplied fresh arrays count.
    Z = [1.0 0.; -1.0 0.; 0. 1.; 0. -1.]
    D = [16., 1.]
    X, G = Z * Diagonal(sqrt.(D)), -Z * Diagonal(1 ./ sqrt.(D))
    rotated = [1. 1.; 1. -1.] ./ sqrt(2)
    function update(A, B, k, changed; watch = fill(true, 4), lp = zeros(4), old = [1., 16.])
        WX, WG = vcat(A, fill(NaN, 4, 2)), vcat(B, fill(Inf, 4, 2))
        ext.online_metric_update(WX, WG, zeros(8), ones(8), [ones(4); fill(2., 4)], 2.,
                                A, B, lp, watch, old, zeros(2, k), ones(k), changed)
    end
    for k in (0, 1, 8)
        m = ext.online_start_metric(permutedims(X), zeros(4), permutedims(G), k, true)
        blank = ext.online_start_metric(permutedims(X), zeros(4), permutedims(G), k, false)
        @test blank == (zeros(2), ones(2), zeros(2, min(k, 2)), ones(min(k, 2)), 0)
        @test m[2] ≈ D && m[5] == 4 && size(m[3]) == (2, min(k, 2))
        k_fit = min(k, 2)
        @test update(X, G, k_fit, false)[1] ≈ D
        @test update(X, G, k_fit, false; old = D)[4] == false
        @test update(Z, -Z, k_fit, true) == (ones(2), zeros(2, k_fit), ones(k_fit), true)
        # One usable watched row is insufficient. Reuse an old metric only
        # when it belongs to this same coordinate system.
        invalid = [0., Inf, -Inf, NaN]
        @test update(X, G, k_fit, true; lp = invalid) == (ones(2), zeros(2, k_fit), ones(k_fit), true)
        @test update(X, G, k_fit, false; lp = invalid) == ([1., 16.], zeros(2, k_fit), ones(k_fit), false)
    end
    coupled = update(X * rotated, G * rotated, 2, true)
    @test coupled[4] && any(!=(1.), coupled[3])
    A = Diagonal(sqrt.(coupled[1]))
    @test A * (I + coupled[2] * Diagonal(coupled[3] .- 1) * coupled[2]') * A ≈ rotated' * Diagonal(D) * rotated
end

@testset "metric handoff" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    metric = (; centre = [3., 1.], inverse_mass = [2., 4.], directions = [0. 0.; 1. 0.],
              variances = [2., 1.], rows = 4)
    seed = ext.online_metric_seed(metric, 2, 8)
    @test seed.uncharted_rows == 4 && seed.uncharted_centre == metric.centre
    @test seed.metric_directions == metric.directions && seed.metric_variances == metric.variances
    seed.inverse_mass[2] = 77
    seed.metric_directions[2, 1] = -1
    @test seed.uncharted_var == metric.inverse_mass == [2., 4.] && metric.directions[2, 1] == 1
    @test_throws DimensionMismatch ext.online_metric_seed(metric, 3, 8)
    @test_throws DimensionMismatch ext.online_metric_seed(metric, 2, 1)
    for bad in ((; inverse_mass = [0., 1.]), (; centre = [Inf, 1.]), (; variances = [NaN, 2.]),
                (; rows = -1), (; directions = [1. 1.; 0. 0.]), (; directions = zeros(2, 2)))
        @test_throws ArgumentError ext.online_metric_seed(merge(metric, bad), 2, 8)
    end
end
