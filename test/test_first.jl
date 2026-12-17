# The first stage (ext/first_stage.jl): the stop at the level on stored lanes, one L-BFGS lane on a quadratic, and the
# whole stage through its resumable entries on a Gaussian.
using Random

@testset "first stage" begin
    if Base.find_package("ReactiveKernelMethods") === nothing
        @test_skip "ReactiveKernelMethods is not in this environment"
    else
        @eval using ReactiveKernelMethods
        EXT = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
        rng = Xoshiro(3)

        @testset "the stop at a given level, and too few proposals for a pooled one" begin
            n, T = 6, 20
            lp = cumsum(rand(rng, n, T); dims = 2) .- 8.0
            shift = randn(rng, n, T)
            m = EXT.first_level(n, n * T)
            stop, trace = EXT.first_level_over(m, lp, shift, trues(n, T); rule = :fixed, level = 0.0)
            @test stop == [something(findfirst(>=(0.0), lp[i, :]), 0) - 1 for i in 1:n]
            @test all(==(0.0), trace)
            stop, trace = EXT.first_level_over(m, lp, shift, hcat(trues(n, 5), falses(n, T - 5)))
            @test all(==(-1), stop) && all(isnan, trace)           # 30 proposals: fewer than the 64 a level needs
        end

        @testset "an L-BFGS lane on a quadratic ends at its maximum" begin
            d = 5
            A = let B = randn(rng, d, d); B * B' + I end
            b = randn(rng, d)
            density(x) = (-0.5 * x' * A * x + b' * x, -(A * x) .+ b)
            x0 = randn(rng, d)
            lp0, g0 = density(x0)
            st = EXT.first_lbfgs_start(x0, lp0, g0, 200.0)
            while st[1][1] != 3.0
                lp, g = st[1][1] == 1.0 ? density(st[2]) : (NaN, fill(NaN, d))
                st = EXT.first_lbfgs_advance(st..., lp, g)
            end
            @test st[1][2] == 0.0                                  # converged
            @test st[2] ≈ A \ b rtol = 1e-4 atol = 1e-4
        end

        @testset "the stage's entries on a Gaussian" begin
            d, n = 4, 12
            scale = [1.0, 3.0, 0.3, 10.0]
            density(x, data) = (-0.5 * sum(abs2, x ./ scale), -x ./ scale .^ 2)
            E = EXT.first_stage_entries(d, n, [1, 2], density; max_steps = 50, states = 512, pool = 8)
            X0 = 20.0 .* randn(rng, d, n)
            pool = 20.0 .* randn(rng, d, 8)
            seeds = 100 .+ (1:n)
            run = EXT.first_stage_run(E, X0; seeds, pool)
            s = run.state
            @test s.finished && s.status == 0
            @test all(>=(0.0), s.opt_stop)                         # every optimizer lane reached the pooled level
            @test all(i -> s.stop[i] >= 0 || s.left[i] > 0.5, 1:n) # every draws lane stopped at the level or was left
            @test isfinite(s.opt_level)
            lps = EXT.first_walker_lps(s.W, d)
            @test all(lp -> lp > -3 * d, lps)                      # the end points lie in the Gaussian's bulk
            @test all(>(0.0), s.computed)
            @test all(>(0), s.next_t)                              # every lane drew its own numbers
            # the same seeds give the same run, however it is cut into calls; other seeds another
            again = EXT.first_stage_run(E, X0; seeds, pool, rounds = 4)
            @test again.x == run.x && again.state.computed == s.computed && again.calls < run.calls
            other = EXT.first_stage_run(E, X0; seeds = seeds .+ 50, pool)
            @test other.x != run.x
        end

        @testset "the entries take the model's data as an input: one compiled stage, two datasets" begin
            d, n = 4, 12
            scale = [1.0, 3.0, 0.3, 10.0]
            density(x, data) = (z = (x .- data.mu) ./ scale; (-0.5 * sum(abs2, z), -z ./ scale))
            E = EXT.first_stage_entries(d, n, [1, 2], density; max_steps = 50, states = 512, pool = 8,
                                        data = (; mu = zeros(d)))
            X0 = 20.0 .* randn(rng, d, n)
            pool = 20.0 .* randn(rng, d, 8)
            seeds = 100 .+ (1:n)
            at(mu) = EXT.first_stage_run(E, X0; seeds, pool, data = (; mu))
            mu = [50.0, -30.0, 5.0, 100.0]
            near, far = at(zeros(d)), at(mu)
            @test near.state.finished && far.state.finished
            @test all(j -> sum(abs2, near.x[:, j] ./ scale) < 6 * d, 1:n)          # each lane in its dataset's bulk
            @test all(j -> sum(abs2, (far.x[:, j] .- mu) ./ scale) < 6 * d, 1:n)
            @test at(zeros(d)).x == EXT.first_stage_run(E, X0; seeds, pool).x      # E.data, the one it was made with
        end

        @testset "prewarmup: the package's entry" begin
            d = 4
            scale = [1.0, 3.0, 0.3, 10.0]
            density!(g, x) = (g .= -x ./ scale .^ 2; -0.5 * sum(abs2, x ./ scale))
            t = PreWarmupHMC.Target(["a", "b", "c", "d"], Int[], Float64[], density!, (mu, ls, x) -> 0.0,
                                    (out, x, cmu, cls, clambda) -> fill!(out, 0.0))
            pool = 20.0 .* randn(rng, d, 16)
            r = PreWarmupHMC.prewarmup(t, pool; chains = 8, seeds = 11:18, max_steps = 50, states = 512)
            @test size(r.x) == (d, 8) && !r.timed && r.status == 0
            @test all(lp -> lp > -3 * d, r.lp)                     # the end points lie in the Gaussian's bulk
            @test r.gradients == sum(r.gradients_by_lane) > 0
            @test r.metric.rows == 8
            @test r.metric.inverse_mass ≈ scale .^ 2
            @test size(r.metric.directions) == (d, d)
            diag = PreWarmupHMC.prewarmup(t, pool; chains = 8, seeds = 11:18, entries = r.entries, metric_rank = 0)
            @test diag.x == r.x && diag.gradients == r.gradients
            @test diag.metric.inverse_mass == r.metric.inverse_mass && isempty(diag.metric.variances)
            @test_throws ArgumentError PreWarmupHMC.prewarmup(t, pool; chains = 8, metric_rank = -1)
            # the time bound: with none left, the draws part ends after its first call, lanes where they are
            cut = PreWarmupHMC.prewarmup(t, pool; chains = 8, seeds = 11:18, max_steps = 50, states = 512, rounds = 1,
                                         seconds = 0, entries = r.entries)
            @test cut.timed && cut.gradients < r.gradients
            @test cut.metric.rows == count(>=(0), cut.state.stop)
            @test_throws ArgumentError PreWarmupHMC.prewarmup(t, pool[:, 1:4]; chains = 8)
            # a Target's density is bound as the online entries bind it, with the entries' data input beside it
            @test PreWarmupHMC.prewarmup(t, pool; chains = 8, seeds = 11:18, max_steps = 50, states = 512,
                                         data = NamedTuple(), entries = r.entries).x == r.x
            @test isempty(r.below) && issubset(r.left_below, r.below)
            isempty(r.below) || @info "gaussian below" r.below r.lp r.level r.state.stop r.state.hi
            # A lane whose log density is not finite starts again from the pool:
            # one start lies deep in a region where the model cannot be evaluated (-Inf), the others in the bulk's
            # reach. Before, such a lane was never judged to have stopped (-Inf minus -Inf is NaN) and was handed on.
            walled!(g, x) = x[1] > 50 ? (fill!(g, 0.0); -Inf) : density!(g, x)
            tw = PreWarmupHMC.Target(["a", "b", "c", "d"], Int[], Float64[], walled!, (mu, ls, x) -> 0.0,
                                     (out, x, cmu, cls, clambda) -> fill!(out, 0.0))
            wpool = copy(pool)
            wpool[:, 1] = [200.0, 0.0, 0.0, 0.0]
            wpool[1, 2:end] .= min.(wpool[1, 2:end], 40.0)          # every other point where the model is finite
            rw = PreWarmupHMC.prewarmup(tw, wpool; chains = 8, seeds = 11:18, max_steps = 50, states = 512)
            @test rw.new_starts >= 1
            @test all(isfinite, rw.lp)
            @test isempty(rw.below)
            (rw.new_starts >= 1 && all(isfinite, rw.lp) && isempty(rw.below)) ||
                @info "walled" rw.new_starts rw.lp rw.below rw.left_below rw.level rw.status rw.timed rw.state.stop rw.state.hi
            # `below` names a lane handed on at -Inf when no new start is left (a pool of exactly `chains` points)
            rn = PreWarmupHMC.prewarmup(tw, wpool[:, 1:8]; chains = 8, seeds = 11:18, max_steps = 50, states = 512)
            @test 1 in rn.below && !isfinite(rn.lp[1])
        end
    end
end
