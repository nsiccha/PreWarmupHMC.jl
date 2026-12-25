@testset "the same lanes on any number of tasks" begin
    plan, built = toy_model()
    t = Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 1.0),))
    x0 = toy_starts(t, 40)
    one = lanes(t, x0; tasks = 1, record = true)
    for tasks in (3, 8, 64)
        many = lanes(t, x0; tasks, record = true)
        @test many.x == one.x
        @test many.lp == one.lp
        @test many.status == one.status
        @test many.gradients == one.gradients
        @test many.paths == one.paths
        @test many.standins.kappa == one.standins.kappa
    end
    @test length(PreWarmupHMC.replicates(t, 8)) == 8
    @test allunique(objectid.(PreWarmupHMC.replicates(t, 8)))
    @test_throws ArgumentError lanes(t, x0; tasks = 0)
    # The comparison above runs on every number of threads Julia was started with. It exercises 8 threads at once
    # only when Julia has them (`julia -t 8`); say so in the test summary when it has not.
    Threads.nthreads() >= 8 || @test_skip Threads.nthreads() >= 8
end

@testset "a target with another density around its own" begin
    plan, built = toy_model()
    t = Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 1.0, coupled = true),))
    calls = Threads.Atomic{Int}(0)
    w = Target(t; density = f -> (g, x) -> (Threads.atomic_add!(calls, 1); x[1] > 1e3 ? (fill!(g, 0.0); -Inf) : f(g, x)))
    # every other field is the target's, one added later too
    for field in fieldnames(Target)
        field in (:density, :replicate, :replicas) || @test getfield(w, field) == getfield(t, field)
    end
    # preparing it prepares the model, before a first call
    @test t.density.state.build !== nothing
    @test PreWarmupHMC.prepare_target!(w) === w
    @test t.density.state.build === nothing && calls[] == 0
    x = toy_starts(t, 1)[:, 1]
    g, gw = zeros(length(x)), zeros(length(x))
    @test w.density(gw, x) == t.density(g, x) && gw == g && calls[] == 1
    # its replicates have the density around their own, prepared functions
    several = PreWarmupHMC.replicates(w, 3)
    @test several[1] === w && allunique(objectid(r.density.inner) for r in several)
    @test all(r -> r.density.inner.state.build === nothing, several)
    @test all(r -> r.density(gw, x) == t.density(g, x), several) && calls[] == 4
    far = setindex!(copy(x), 1e4, 1)
    @test all(r -> r.density(gw, far) == -Inf && iszero(gw), several)
    # around each other, and around functions given by hand, which several tasks may call
    @test Target(w; density = f -> (g, x) -> 2 * f(g, x)).density(gw, x) == 2 * t.density(g, x)
    hand = Target(["a", "b"], Int[], Float64[], (g, x) -> (g .= -x; -sum(abs2, x) / 2), (mu, ls, x) -> 0.0,
                  (out, x, cmu, cls, clambda) -> fill!(out, 0.0))
    @test Target(hand; density = f -> (g, x) -> f(g, x) + 1).density(zeros(2), [1.0, 1.0]) == 0.0
    @test Target(hand; density = identity).replicate === nothing
end
