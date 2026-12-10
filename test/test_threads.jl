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
