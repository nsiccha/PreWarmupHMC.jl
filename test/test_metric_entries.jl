# The handoff and every copy of the active metric, through search, group,
# coordinator, standalone step and the frozen stream.
using ReactiveKernelMethods
using Random

@testset "metric in the resumable entries" begin
    P = PreWarmupHMC
    ext = Base.get_extension(P, :PreWarmupHMCReactiveKernelMethodsExt)
    t = toy_target([1., -2., 0.5], [1., 2., 0.5], [0.2, -1., 0.], ones(3))
    C, d = 4, length(t.names)
    X = 0.2 .* randn(Xoshiro(59), d, C)
    seeds = Int64[111, 121, 131, 141]
    options = (; chains = C, window = 96, segment = 5, max_depth = 4, cap = 20,
               capacity = 64, ess = 20., rounds_per_batch = 8)
    @test_throws ArgumentError P.online_entries(t; chains = C, settings = P.OnlineSettings(; options..., metric_rank = -1))
    for k in (2, 0)
        settings = P.OnlineSettings(; options..., metric_rank = k)
        E = P.online_entries(t; chains = C, settings, groups = k > 0)
        metric(state) = (state.inverse_mass, state.metric_directions, state.metric_variances)
        cold = P.online_start(E, X)
        @test size(cold.metric_directions) == (d, k)
        @test cold.uncharted_rows == C && cold.n_model_evaluations == C
        fallback = P.carried_start(E, X, nothing)
        @test fallback.phase == 0 && metric(fallback) == metric(cold)
        carried = P.carried_start(E, X, P.Chart(t), -2.0)
        @test carried.phase == 2 && metric(carried) == (ones(d), zeros(d, k), ones(k))

        # Seed an unmistakeable metric, unrelated to the covariance of the starts.
        U = zeros(d, k)
        S = ones(k)
        if k > 0
            U[1:2, 1] .= sqrt(0.5)
            S[1] = 4.0
        end
        seed = (; centre = zeros(d), inverse_mass = collect(1.:d), directions = U, variances = S, rows = 3)
        s = P.online_start(E, X; metric = seed)
        @test metric(s) == (seed.inverse_mass, U, S)
        @test s.uncharted_rows == 3 && s.n_model_evaluations == C && s.G == cold.G
        @test_throws ArgumentError P.online_start(E, X; metric = merge(seed, (; inverse_mass = zeros(d))))
        if k > 0
            record, _ = P.online_coordinate(E, seeds, s)
            @test record.phase == 1 && metric(record) == metric(s)
            groups = ([true, false, true, false], [false, true, false, true])
            record = P.online_join(E, record, [P.online_group(E, seeds, record, g) for g in groups], groups)
            full, _ = P.online_step(E, seeds, s)
            grouped, _ = P.online_coordinate(E, seeds, record)
            @test all(key -> isequal(full[key], grouped[key]), ext.ONLINE_STATE)
        end
        # The cap here only bounds this fixture. Stream calls must preserve all
        # metric arrays, even while the next day's chart is being prepared.
        # Learning runs in rounds (`rounds_per_batch` a call), so it takes as many calls as its transitions need.
        calls = 0
        while s.phase < 2 && calls < 200
            s, _ = P.online_step(E, seeds, s)
            calls += 1
            @test all(v -> isfinite(v) && v > 0, s.inverse_mass)
            @test all(v -> isfinite(v) && v > 0, s.metric_variances)
            @test all(isfinite, s.metric_directions)
        end
        # the call in which learning ends also starts the stream, as the coordinator's does
        @test s.phase == 3
        frozen = deepcopy(metric(s))
        s, _ = P.online_step(E, seeds, s)
        @test s.phase == 3 && metric(s) == frozen
        s, report = P.online_step(E, seeds, s; stop = true)
        @test report.finished && metric(s) == frozen
    end
end
