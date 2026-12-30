# The warm-up that learns its chart: the frame density of the per-effect chart (src/online/chart.jl) and its gradient,
# the refit, the end of learning and the step size as methods (ext/online_methods.jl), and whole runs of the resumable
# entries on a toy.
if Base.find_package("ReactiveKernelMethods") !== nothing
    using ReactiveKernelsCpp
    import ReactiveKernelsJAX
end
using Random
using Statistics: cov, quantile

const P_ONLINE = PreWarmupHMC
include("psis_reference.jl")
include("online_reference.jl")

# Include signed zeros, NaN payloads, and unwritten tails of sampler buffers.
online_same_bits(x::AbstractArray{Float64}, y::AbstractArray{Float64}) =
    size(x) == size(y) && reinterpret(UInt64, vec(x)) == reinterpret(UInt64, vec(y))
online_same_bits(x::Float64, y::Float64) = x === y
online_same_bits(x, y) = isequal(x, y)

function compare_owned_barrier(ext, E, seeds, before, state, report; stop = false)
    # Keep a snapshot only here. The chart driver gives up the old state.
    owned = merge(before, NamedTuple{ext.HISTORY_FIELDS}(map(k -> copy(before[k]), ext.HISTORY_FIELDS)))
    actual, result = Base.invokelatest(P_ONLINE.online_coordinate!, E, seeds, owned; stop)
    @test all(k -> actual[k] === owned[k] && state[k] !== before[k], ext.HISTORY_FIELDS)
    @test isempty([k for k in keys(state) if !online_same_bits(actual[k], state[k])])
    @test isempty([k for k in keys(report) if !online_same_bits(result[k], report[k])])
end

# A chart with every part away from its trivial value, for a target with J effects and p shared parameters.
function some_chart(rng, J, p)
    A = randn(rng, p, p)
    L = Matrix(cholesky(Symmetric(A * A' + I)).L)
    P_ONLINE.Chart(randn(rng, J), 0.3 .* randn(rng, J, p), 0.5 .* randn(rng, J), randn(rng, p), L)
end

# What the frame positions `R` and the model gradients `GD` (columns) are in the per-effect chart `ch`, by the frame
# density: the model points of `R`, and the frame gradients of a density that is linear with each gradient of `GD`.
function through_frame(t, ch, R, GD)
    slope, X, G = zeros(size(R, 1)), zeros(size(R)), zeros(size(R))
    linear = Target(t.names, t.effects, t.form, (g, x) -> (g .= slope; dot(slope, x)), t.prior, t.pullback)
    for i in axes(R, 2)
        slope .= GD[:, i]
        X[:, i] = P_ONLINE.frame_density!(view(G, :, i), linear, ch, R[:, i])[2]
    end
    X, G
end

# The per-effect refit's rule computed the long way: for every effect and candidate `rho`, the weighted least squares of
# the pseudo-observations on [1, theta] by QR, over the same four zooms of 33 points.
function refit_by_least_squares(t, X, GX, w)
    N, J = size(X, 1), length(t.effects)
    MU, LS, lambda = zeros(N, J), zeros(N, J), zeros(N)
    for b in 1:N
        mu, ls = zeros(J), zeros(J)
        lambda[b] = t.prior(mu, ls, X[b, :])
        MU[b, :], LS[b, :] = mu, ls
    end
    map(1:J) do j
        x, gx, mu, ls = X[:, t.effects[j]], GX[:, t.effects[j]], MU[:, j], LS[:, j]
        centered = mu .+ (x .- t.form[j] .* mu) .* exp.((1 - t.form[j]) .* ls)
        glik = gx .* exp.((t.form[j] - 1) .* ls) .+ (centered .- mu) .* exp.(-2 .* ls)
        function profile(rho)
            r = exp.(-2 .* (rho .+ lambda))
            sw = sqrt.(w ./ (exp.(-2 .* ls) .+ r)) .* r
            A, target = sw .* [ones(N) X[:, t.shared]], sw .* (glik ./ r .+ centered)
            coef = A \ target
            coef, sum(abs2, target .- A * coef) / sum(w)
        end
        lo, hi = extrema((ls .- lambda)[w .> 0]) .+ (-6, 6)
        rho = 0.0
        for _ in 1:4
            points = lo .+ (hi - lo) .* P_ONLINE.ONLINE_GRID
            at = argmin([last(profile(q)) for q in points])
            rho, lo, hi = points[at], points[max(at - 1, 1)], points[min(at + 1, end)]
        end
        coef, loss = profile(rho)
        (; d = coef[1], beta = coef[2:end], rho, loss)
    end
end

# The evidence `E` carried over one segment `s` as the entries carry it: a move of the chains first forgets what was
# watched, then `online_ending` gives the rest.
function end_segment!(steps, E, s)
    if s.moved
        scored = s.loss !== nothing && isfinite(s.loss)
        E.recent, E.last_move = Float64[], s.transitions
        E.mark, E.since = scored ? s.loss : nothing, scored ? s.transitions : nothing
    end
    out = P_ONLINE.online_ending(steps, E, s.transitions, s.most, s.n_in, s.loss)
    n = min(out.losses, length(out.ring))
    E.recent = [fill(NaN, out.losses - n); out.ring[end-n+1:end]]
    E.in_since, E.mark, E.since, E.learned, E.held_since = out.in_since, out.mark, out.since, out.learned, out.held_since
    E.most, E.held = s.most, s.n_in
    E
end

# The step size's warm-up of stand-in chains, round by round (one leapfrog step per chain a round): chain `c`'s `n`-th
# trajectory at step size `step` is `nuts(c, n, step) -> (acceptance, leapfrog steps)`. A chain runs at its own step size
# until its warm-up ends. Returns the shared step size, the last state, and the state after every round with a report.
function settle_steps(steps, start, nuts; target = P_ONLINE.ONLINE_TARGET)
    C = length(start)
    P = P_ONLINE.PooledStep(log.(start); target)
    at, number = collect(Float64, start), ones(Int, C)
    running = [nuts(c, 1, at[c]) for c in 1:C]
    ends, trace = last.(running), []
    for round in 1:100_000
        ended = P.warming .& (ends .== round)
        any(ended) || continue
        settled, P = P_ONLINE.online_pooled(steps, P, ended, first.(running), at)
        push!(trace, (; round, P))
        settled && return exp(P.log_step), P, trace
        for c in findall(ended .& P.warming)
            at[c], number[c] = 1 / sqrt(P.own_step[c]), number[c] + 1
            number[c] < 800 || error("step adaptation did not settle")
            running[c] = nuts(c, number[c], at[c])
            ends[c] = round + last(running[c])
        end
    end
    error("step adaptation did not settle")
end

# The refit, the end of learning and the step size as methods. A function, so that it runs in the world in which
# ReactiveKernelMethods is loaded.
function online_method_tests(rng)
    ext = Base.get_extension(P_ONLINE, :PreWarmupHMCReactiveKernelMethodsExt)
    rel(a, b) = maximum(abs.(a .- b) ./ max.(abs.(b), 1.0))
    @testset "pool clocks and strict log-step limits" begin
        limit = log(1.1)
        checks = ext.online_pool_checks
        @test checks(0, 0, 0, 0, NaN, 1, NaN, limit) == (false, false, false, false, false)
        @test checks(6, 3, 5, 3, limit, 2, limit / 2, limit) == (true, false, false, true, false)
        @test all(checks(6, 3, 6, 3, prevfloat(limit), 2, prevfloat(limit / 2), limit))
        # Restarting the step estimate leaves the metric clock alone.
        @test ext.online_chain_lag(9, 4, 8, 6) == (false, true)
        @test ext.online_chain_lag(10, 4, 8, 6) == (false, false)
        @test ext.online_chain_lag(10, 6, 8, 6) == (true, false)
    end
    @testset "kept divergence reports" begin
        # Two chains contribute three divergences. The last slot is padding left by a previous batch.
        counts = [2, 0, 1]
        updated, added = ext.online_add_kept_div(counts, [2, 1, 2, 3, 0], [true, false, true, true, true], 4)
        @test counts == [2, 0, 1] && updated == [2, 2, 2] && added == 3
    end
    # Eigenvalues are accurate to rounding of the largest one, so both fits divide by the shared values' standard
    # deviations first. Without that they are off by about 1e-10 at a ratio of scales of 1e4, and by 10 % at 1e8.
    @testset "the shared values' Gaussian follows their units" begin
        N, p, own = 200, 6, Xoshiro(80)      # not `rng`: that would replace the generator of the tests below
        theta = randn(own, N, p) * (randn(own, p, p) ./ 4 + I)
        gradient = -(theta / cov(theta)) .* (1 .+ 0.1 .* randn(own, N, p))
        few(T, G) = ext.few_gaussian(T, G, ones(N), 1.0)
        bam(T, G) = ext.online_gaussian(T, G, zeros(N, p), zeros(N, p), zeros(N, 1), zeros(N, 1), ones(N), zeros(p),
                                        Matrix(1.0I, p, p), collect(1:p), P_ONLINE.FULL_STEP, 1.0)
        for fit in (few, bam), widest in (1e4, 1e8)
            units = exp10.(range(0, log10(widest); length = p))[randperm(own, p)]
            m, L = fit(theta, gradient)
            mu, Lu = fit(theta .* units', gradient ./ units')
            @test all(isfinite, Lu) && maximum(abs, mu ./ units .- m) < 1e-11 && maximum(abs, Lu ./ units .- L) < 1e-11
        end
        # a gradient that is not finite: `few_gaussian` gives NaN, `online_gaussian` keeps the old Gaussian and says so
        broken = copy(gradient)
        broken[3, 2] = NaN
        @test any(isnan, few(theta, broken)[2])
        kept = bam(theta, broken)
        @test kept[1] == zeros(p) && kept[2] == I && kept[5]
    end
    for reference in REFERENCE_REFITS
        t = reference_toy(reference.noisy)
        J, p, d = length(t.effects), length(t.shared), length(t.names)
        m = P_ONLINE.online_methods(t; rows = 50)
        maps = ext.online_chart_maps(t, P_ONLINE.EffectChartFamily(); data = (;))
        record(ch) = ext.online_frame_control([1.0; P_ONLINE.chart_vector(ch)], t.effects, t.shared, t.form, (;))
        @testset "the frame and the chart's maps (noisy = $(reference.noisy))" begin
            for _ in 1:5
                ch = some_chart(rng, J, p)
                r = randn(rng, d)
                got = P_ONLINE.online_frame(m, ch, r)
                g = zeros(d)
                f, x, lp, gx = P_ONLINE.frame_density!(g, t, ch, r)
                @test rel(got.f, f) < 1e-12 && rel(got.g, g) < 1e-10 && rel(got.x, x) < 1e-12 && rel(got.gx, gx) < 1e-10
                # from the frame to the model and back, without an evaluation of the model
                rows(v) = reshape(v, 1, :)
                X, GX, LP = maps.model_rows(rows(r), rows(g), [f], record(ch))
                @test vec(X) ≈ x rtol = 1e-12
                @test vec(GX) ≈ gx rtol = 1e-9 atol = 1e-9
                @test LP[1] ≈ lp rtol = 1e-12
                @test vec(maps.model_points(rows(r), record(ch))) ≈ x rtol = 1e-12
                R, F, G = maps.frame_rows(rows(x), rows(gx), [lp], record(ch))
                @test vec(R) ≈ r rtol = 1e-10
                @test vec(G) ≈ g rtol = 1e-9 atol = 1e-9
                @test F[1] ≈ f rtol = 1e-12
                @test maps.sits(rows(x), record(ch)) && !maps.sits(fill(1e200, 1, d), record(ch))
            end
        end
        @testset "the refit (noisy = $(reference.noisy))" begin
            i = reference_refit_inputs(t, reference.seed)
            new, info = P_ONLINE.online_refit(m, i.X, i.GX, i.w, P_ONLINE.Chart(i.old...))
            @test info.effects_kept == 0 && !info.gaussian_kept
            # the recorded values of the plain version
            @test rel(P_ONLINE.chart_vector(new), reference.chart) < 1e-10
            @test rel(info.effect_loss, reference.effect_loss) < 1e-10 && rel(info.pop_loss, reference.pop_loss) < 1e-10
            # the effects' rule computed the long way
            for (j, e) in enumerate(refit_by_least_squares(t, i.X, i.GX, i.w))
                @test new.rho[j] ≈ e.rho rtol = 1e-10 atol = 1e-10
                @test new.d[j] ≈ e.d rtol = 1e-7 atol = 1e-7
                @test new.beta[j, :] ≈ e.beta rtol = 1e-7 atol = 1e-7
                @test info.effect_loss[j] ≈ e.loss rtol = 1e-7 atol = 1e-12
            end
            # Batch-and-Match's full step from N(zbar, C) solves S U S + S = V with U = lambda Gam + lambda /
            # (1 + lambda) gbar gbar' and V = (1 + lambda) C, lambda = 1e9: so S Gam S = C, Gam the gradients' covariance
            # about their mean, up to a relative 1e-9 times the size of S gbar
            bare = P_ONLINE.Chart(new.d, new.beta, new.rho, zeros(p), Matrix(1.0I, p, p))
            z, gz = i.X[:, t.shared], maps.frame_rows(i.X, i.GX, zeros(50), record(bare))[3][:, t.shared]
            wn = i.w ./ sum(i.w)
            zbar, gbar = vec(wn' * z), vec(wn' * gz)
            C = (z .- zbar')' * ((z .- zbar') .* wn)
            Gam = (gz .- gbar')' * ((gz .- gbar') .* wn)
            Sg = new.L * new.L'
            @test Sg * Gam * Sg ≈ C rtol = 1e-6
            @test new.m ≈ Sg * gbar .+ zbar rtol = 1e-6
        end
    end
    @testset "the diagonal metric before the first chart" begin
        # Before the first chart the chains run with a diagonal metric: per coordinate
        # Batch-and-Match's variance v = sqrt(var(x) / var(g)) and centre mean(x) + v mean(g). On a diagonal Gaussian's
        # exact gradients these are its own variances and mean, from any rows; a row without weight is not read.
        mu_d, v_d = [1.0, -2.0, 0.5], [0.25, 4.0, 1.0]
        Xd = mu_d' .+ sqrt.(v_d)' .* randn(rng, 9, 3)
        Gd = -(Xd .- mu_d') ./ v_d'
        wd = [0.0; 0.5 .+ rand(rng, 8)]
        Xd[1, :] .= NaN
        fit_d = ext.online_diagonal_fit(Xd, Gd, wd)
        @test fit_d[1] ≈ mu_d && fit_d[2] ≈ v_d
        # a coordinate that does not move keeps the unit metric and its mean; rows without weight give the unit
        # metric at 0
        Xc = copy(Xd)
        Xc[2:end, 2] .= 3.0
        fit_c = ext.online_diagonal_fit(Xc, Gd, wd)
        @test fit_c[2][2] == 1.0 && fit_c[1][2] ≈ 3.0 && fit_c[2][[1, 3]] ≈ v_d[[1, 3]]
        @test ext.online_diagonal_fit(Xd, Gd, zeros(9)) == (zeros(3), ones(3))
        # the start's rows: the chains whose log density, position and gradient are finite
        initial = ext.online_start_metric([1.0 2.0 3.0 4.0; 1.0 NaN 3.0 4.0], [0.0, 0.0, -Inf, 0.0],
                                          [1.0 2.0 3.0 Inf; 1.0 2.0 3.0 4.0], 1, true)
        @test initial == (ones(2), ones(2), zeros(2, 1), ones(1), 1)
        # Unequal weights can round a constant's weighted mean away from its value.
        flat_x = [3.0 1.0; 3.0 2.0]
        flat_fit = ext.online_diagonal_fit(flat_x, reverse(flat_x; dims = 2), [0.1, 0.2])
        @test flat_fit[1] ≈ [3.0, 5/3] && flat_fit[2] == ones(2)
        @test maximum(ext.online_diagonal_loss(Xd, Gd, wd .> 0, mu_d, v_d, [1, 2], [3])) < 1e-25
        # The trace names the coordinate of the largest loss: over effects and shared values together, the first of
        # equal ones, a loss that is not a number before any that is, and none without rows.
        Rw, Gw = zeros(2, 4), [1.0 2.0 3.0 0.0; 1.0 -2.0 3.0 9.0]
        on = [true, true]
        worst_of(R, G, mask = on) = ext.online_worst_draw_loss(R, G, mask, [2, 4], [1, 3])
        @test worst_of(Rw, Gw) == (40.5, 4.0) && worst_of(Rw, Gw, [true, false]) == (9.0, 3.0)
        @test worst_of(Rw, Gw)[1] == maximum(ext.online_new_draw_loss(Rw, Gw, on, [2, 4], [1, 3]))
        @test worst_of(Rw, ones(2, 4)) == (1.0, 2.0)
        @test isequal(worst_of(Rw, [1.0 NaN NaN 1.0; 1.0 1.0 1.0 Inf]), (NaN, 2.0))
        @test isequal(worst_of(Rw, [NaN 1.0 1.0 1.0; 1.0 1.0 1.0 Inf]), (NaN, 1.0))
        @test isequal(worst_of(Rw, Gw, [false, false]), (NaN, NaN))
        Xw, Gd_w = randn(rng, 9, 3), randn(rng, 9, 3)
        @test ext.online_worst_diagonal_loss(Xw, Gd_w, trues(9), mu_d, v_d, [1, 2], [3])[1] ==
              maximum(ext.online_diagonal_loss(Xw, Gd_w, trues(9), mu_d, v_d, [1, 2], [3]))
        # a refit's report: the bulk's chains outside the candidate, then both worst losses with their coordinates
        row_w = fill(NaN, length(ext.ONLINE_TRACE_FIELDS))
        at_w(row, name) = row[findfirst(==(name), ext.ONLINE_TRACE_FIELDS)]
        out_w = ext.online_trace_outside(row_w, [true, false, false], [true, true, false])
        @test at_w(out_w, "candidate_outside") == 1.0 && count(!isnan, out_w) == 1
        both_w = ext.online_trace_losses(out_w, (5.0, 2.0), (3.0, 1.0))
        @test [at_w(both_w, n) for n in ("candidate_loss", "candidate_loss_at", "incumbent_loss",
                                         "incumbent_loss_at")] == [5.0, 2.0, 3.0, 1.0]
        # how much of the shared values' slopes the rows support: 1 from twice every regressor (the fewest rows
        # under the old rule), 0 at twice the others (the fewest now), linear between; the ridge on the slopes 1/support - 1
        sup(n, p, fixed) = ext.online_support(ones(n), p, fixed)
        @test sup(16, 4, 4.0) == 1.0 && sup(40, 4, 4.0) == 1.0 && sup(8, 4, 4.0) == 0.0 && sup(12, 4, 4.0) == 0.5 &&
              sup(5, 0, 4.0) == 1.0
        @test ext.online_support([1.0, 1.0, 0.0, 0.0], 1, 0.0) == 1.0     # rows of weight 0 are not counted
        # the window's recency weights do not lower it: at the former fewest rows nothing is shrunk, as in 0.1.18
        @test ext.online_support(collect(range(0.1, 1.0; length = 16)), 4, 4.0) == 1.0
        @test ext.online_ridge(1.0) == 0.0 && ext.online_ridge(0.5) == 1.0 && ext.online_ridge(0.0) == 1e12
    end
    @testset "the step-size search" begin
        # On a standard normal Stan's heuristic doubles from a small step until one leapfrog step is rejected. The
        # one-step acceptance it asks for is the target: from 1.0 the first chain accepts step 2.0 with probability 0.835
        # (enough for 0.8, not for 0.95) and step 4.0 not at all; the second rejects 2.0 for both.
        normal = Target(["a", "b"], Int[], Float64[], (g, x) -> (g .= .-x; -0.5 * sum(abs2, x)),
                        (mu, ls, x) -> 0.0, (out, x, cmu, cls, clambda) -> (fill!(out, 0.0); nothing))
        L = P_ONLINE.online_control_length(normal)
        frame = ext.online_frame_function(normal, P_ONLINE.EffectChartFamily())
        search = ext.NativeSearchCall(ext.online_native_search(normal, frame, L, 0), L, false)
        found(position, normals, step, target) = first(search(normals, position, ones(2), zeros(2, 0), zeros(0), (;),
            ext.online_search_settings(target), step, target, 220, 1e6, 1e-250, 1e-290))
        first_chain, second_chain = ([1.0, 0.3], [0.1, -0.3]), ([-0.5, 0.2], [0.2, 0.4])
        @test all(0.1 < found(chain..., 1e-3, 0.8) < 10 for chain in (first_chain, second_chain))
        @test found(first_chain..., 1.0, 0.8) == 2.0 && found(second_chain..., 1.0, 0.8) == 1.0
        @test found(first_chain..., 1.0, 0.95) == found(second_chain..., 1.0, 0.95) == 1.0
    end
    d, C, N = 7, 6, 30
    settings = P_ONLINE.OnlineSettings()
    steps = P_ONLINE.online_step_methods(d, C, N)
    @testset "a segment's bookkeeping" begin
        # numpy 2.5's _lerp: NaN between -Inf and -Inf and from -Inf below weight 1/2
        @test ext.online_upper_quartile([4.0, 1.0, 3.0, 2.0]) == 3.25
        @test ext.online_upper_quartile([0.1, 0.2, 0.7]) === 0.44999999999999996
        @test isnan(ext.online_upper_quartile(fill(-Inf, 16)))
        @test isnan(ext.online_upper_quartile([fill(-Inf, 12); 1.0:4.0]))
        aimed = P_ONLINE.online_step_methods(d, C, N; settings = P_ONLINE.OnlineSettings(target = 0.95, learn = :band))
        S_, LP_ = collect(1.0:N), -150 .* rand(rng, N)
        acceptance, log_step = rand(rng, C), randn(rng, C)
        log_step[1] = log(1e-290)                                          # at the floor
        lp_now = [-10.0, -3.0, -200.0, -1.0, -5.0, -2.0]
        weighed = Set{Vector{Float64}}()
        for lp in (lp_now, fill(-3.0, C), [-1.0, -2.0, -100.0, -200.0, -300.0, -400.0]), since in (nothing, 15, 35),
            evidence in (false, true), (method, target, band) in ((steps, 0.8, false), (aimed, 0.95, true))
            got = P_ONLINE.online_segment(method, lp, acceptance, log_step, S_, LP_, 40; in_since = since, evidence)
            top = quantile(lp, 0.75)
            edge, bulk = top - (50 + 10d), top - settings.bulk * sqrt(d / 2)
            inside = lp .>= bulk
            most = 2 * count(inside) > C
            from = evidence && most ? something(since, 40) : 0
            @test got.edge ≈ edge && got.arrived == (lp .>= edge) && got.inside == inside && got.most == most
            @test got.learn_from == from
            @test got.w == [S_[i] > 20 && LP_[i] >= (band ? edge : bulk) && S_[i] >= from ? S_[i] / 40 : 0.0 for i in 1:N]
            @test got.log_step ≈ max.(log_step .+ 1.5 .* (acceptance .- target), log(1e-290)) rtol = 1e-14
            push!(weighed, got.w)
        end
        @test length(weighed) >= 5                                         # the cases do weigh the rows differently
        # five of six chains in the bulk, two of six, none (every log density -Inf)
        bulk_of(lp) = (o = P_ONLINE.online_segment(steps, lp, acceptance, log_step, S_, LP_, 40); (o.inside, o.most))
        @test bulk_of(lp_now) == (lp_now .!= -200.0, true)
        @test bulk_of([-1.0, -2.0, -100.0, -200.0, -300.0, -400.0]) == ([true, true, false, false, false, false], false)
        @test bulk_of(fill(-Inf, C)) == (falses(C), false)
        @test_throws ArgumentError P_ONLINE.online_step_methods(d, C, N; settings = P_ONLINE.OnlineSettings(target = 1.0),
                                                                prepare = false)
    end
    @testset "the evidence that ends learning" begin
        few = 0                                                            # segments a minority's evidence counted
        for (trial, reference) in enumerate(REFERENCE_EVIDENCE)
            E, majority = P_ONLINE.OnlineEnd(), P_ONLINE.OnlineEnd()       # the second without evidence from a minority
            digest, learned = 0, 0
            for s in reference_segments(trial)
                end_segment!(steps, E, s)
                end_segment!(steps, majority, merge(s, (; n_in = s.most ? s.n_in : 0)))
                now = Int[something(E.in_since, -1), length(E.recent), something(E.since, -1), E.held_since, E.learned]
                digest, learned = reference_digest(digest, now), learned + E.learned
                # with a majority in the bulk, what a minority gathered before leaves no trace
                @test !s.most || isequal((E.in_since, E.recent, E.mark, E.since, E.learned),
                                         (majority.in_since, majority.recent, majority.mark, majority.since, majority.learned))
                @test majority.in_since === nothing || s.most
                few += !s.most && E.in_since !== nothing
            end
            @test (something(E.in_since, -1), length(E.recent), something(E.since, -1), E.held_since, learned) == reference[1:5]
            @test isequal(something(E.mark, NaN), reference[6]) && digest == reference[7]
        end
        @test few > 0
        # two of four chains in the bulk from transition 100 on, the others never: after as long again the evidence
        # counts, a flat loss ends it 16 losses later, and the wait for the other two 4 times the time to its mark. One
        # chain alone never starts it, and a third chain's arrival starts it afresh.
        segment(k, n_in, loss; most = false, moved = false) = (; transitions = 5k, n_in, most, loss, moved)
        waited(E, k) = E.since !== nothing && ext.online_outwaited(5.0k, Float64(E.in_since),
                                                                   Float64(something(E.last_move, -1)), Float64(E.since))
        E, one = P_ONLINE.OnlineEnd(), P_ONLINE.OnlineEnd()
        ended, over = Int[], Int[]
        for k in 1:100
            end_segment!(steps, E, segment(k, k < 20 ? 1 : 2, 1.0))
            end_segment!(steps, one, segment(k, 1, 1.0))
            @test E.in_since == (k < 40 ? nothing : 200) && one.in_since === nothing && !one.learned
            E.learned && push!(ended, k)
            E.learned && waited(E, k) && push!(over, k)
        end
        @test first(ended) == 55 && first(over) == 68
        end_segment!(steps, E, segment(101, 3, 1.0; most = true))
        @test E.in_since == 505 && E.recent == [1.0] && E.since === nothing && !E.learned
        # a late move of the chains: learning ends 16 losses later, not only once the whole run's length has doubled
        E, ended = P_ONLINE.OnlineEnd(), Int[]
        for k in 1:140
            end_segment!(steps, E, segment(k, C, k < 100 ? 0.8^k : 1.0; most = true, moved = k == 100))
            E.learned && push!(ended, k)
        end
        @test first(ended) == 115
    end
    @testset "the pooled step size, beside recorded rounds" begin
        for (trial, reference) in enumerate(REFERENCE_POOLS)
            r = reference_rounds(trial)
            P, digest = P_ONLINE.PooledStep(log.(r.steps); r.member), 0
            for o in r.rounds
                settled, P = P_ONLINE.online_pooled(steps, P, o.ended, o.acceptance, o.step; o.arrived, r.member)
                digest = reference_digest(digest, reference_pool_counts(P, settled))
            end
            got, want = reference_pool_numbers(P), reference[2]
            @test digest == reference[1]
            @test isnan.(got) == isnan.(want) && isinf.(got) == isinf.(want)
            finite = isfinite.(want)
            @test rel(got[finite], want[finite]) < 1e-12
            # the two stuck chains warm on beside the four that settle; the chain outside the chart gives nothing and
            # does not end, though its own step size would let a member end
            trial == 11 && @test P.pool_settled && P.warming == [true; true; falses(4)] && exp(P.log_step) ≈ 0.3
            trial == 12 && @test P.pool_settled && P.warming == [falses(5); true] && exp(P.log_step) ≈ 0.3
        end
    end
    Base.invokelatest(pooled_step_tests, ext)
end

# Whole streams from a carried chart. Cases 1 to 3 beside the recorded ones, call by call: every count and flag, and the
# numbers after the last call. Case 4, in which rounding decides the path, by what every such stream must do. `E` are the
# entries for `reference_stream`'s target and settings.
function recorded_stream_tests(E)
    apart(a, b) = maximum(ifelse.(isequal.(a, b), 0.0, abs.(a .- b) ./ max.(abs.(b), 1.0)))
    @testset "a carried stream beside the recorded one (case $case)" for (case, want) in enumerate(REFERENCE_STREAMS)
        r = reference_stream(case)
        u = P_ONLINE.carried_start(E, r.x0, r.control, r.log_step)
        @test u.phase == 2 && u.in_chart == [true, true, true, case != 3]
        calls, digest = 0, 0
        while u.phase != 4 && calls < 2 * want.calls
            u, _ = P_ONLINE.online_step(E, r.seeds, u)
            calls, digest = calls + 1, reference_digest(digest, reference_stream_counts(u))
        end
        @test calls == want.calls && digest == want.digest
        @test findall(u.counted) == want.counted && u.cut == want.cut && u.pool_round == want.pool_round
        @test u.n_nuts == want.gradients && u.n_kept_nuts == want.kept_gradients
        @test apart(reference_stream_numbers(u), want.numbers) < 1e-8
        @test apart(u.next_control, want.next_control) < 1e-8 && apart(vec(u.X), want.X) < 1e-8
        @test u.status == 0 && u.control == r.control
    end
    @testset "a carried stream whose last chain starts outside the chart and joins it (case 4)" begin
        r = reference_stream(4)
        u = P_ONLINE.carried_start(E, r.x0, r.control, r.log_step)
        @test u.phase == 2 && u.in_chart == [true, true, true, false]
        joined = 0
        for call in 1:400
            u.phase == 4 && break
            u, _ = P_ONLINE.online_step(E, r.seeds, u)
            joined == 0 && u.in_chart[4] && (joined = call)
            @test all(u.in_chart[1:3]) && u.in_chart[4] == (joined > 0)      # it joins once and stays
        end
        @test u.phase == 4 && u.status == 0 && joined > 0 && u.control == r.control
        @test all(u.counted[1:3]) && all(>=(u.cut), u.kept[1:3])
        @test all(isfinite, u.X) && all(isfinite, u.next_control) && u.next_control[1] == 1
    end
end

# The rule of the pooled step size: batched-nuts' tests of it, and the entries' two additions.
function pooled_step_tests(ext)
    two, four, eight = (P_ONLINE.online_step_methods(2, C, 4) for C in (2, 4, 8))
    @testset "the pooled step size" begin
        # every chain reports the target acceptance at step size 0.3: the estimate is 0.3 at once, and it settles in the
        # second round, when the clock has doubled and every chain has completed two transitions
        P, settled = P_ONLINE.PooledStep(log.([0.1, 0.2, 0.3, 0.5])), Bool[]
        for _ in 1:3
            done, P = P_ONLINE.online_pooled(four, P, trues(4), fill(0.8, 4), fill(0.3, 4))
            push!(settled, done)
        end
        @test exp(P.log_step) ≈ 0.3 && abs(P.error) < 1e-12 && settled == [false, true, true]
        # a chain that has not reported holds the stop back
        P = P_ONLINE.PooledStep(zeros(4))
        for _ in 1:5
            done, P = P_ONLINE.online_pooled(four, P, [true, true, true, false], fill(0.8, 4), fill(0.3, 4))
            @test !done
        end
        @test P.completed == [5, 5, 5, 0]
        @test !P_ONLINE.online_pooled(four, P, [false, false, false, true], fill(0.8, 4), fill(0.3, 4)).settled
        # An estimate that moved restarts its lagged value, and is compared with itself from that round on (batched-nuts
        # 0.1.22, kept by 0.1.23). Two chains report each round at acceptance 0.2, at the step sizes at which that implies
        # `a` and `b`. Their spread keeps twice the standard error above the tolerance, so the pool never settles and
        # `held` is `_pool_stream`'s test alone; their own step sizes stay within the factor four of the anchor, so no
        # evidence is dropped until the last report.
        held(P) = P.metric_since > 0 && P.step_since > 0 && P.count >= 2 * P.metric_since &&
                  P.step_count >= 2 * P.step_since && P.change < log(P.tolerance)
        report(P, a, b) = P_ONLINE.online_pooled(two, P, [true, true], [0.2, 0.2], [sqrt(4 / a), sqrt(4 / b)]).P
        P = P_ONLINE.PooledStep(fill(-0.5 * log(16.0), 2))
        anchor = P.anchor
        for _ in 1:6
            P = report(P, 4.0, 6.0)
        end
        @test held(P) && !P.pool_settled
        P = report(P, 200.0, 220.0)
        @test !held(P) && P.change > log(1.1) && P.step_since == P.step_count == 14 && P.step_lag == P.log_step
        for clock in 8:14
            P = report(P, 0.7 * P.inverse_step, 1.3 * P.inverse_step)
            @test P.change < 1e-12 && held(P) == (clock >= 14)
        end
        @test P.anchor == anchor && !P.pool_settled
        # A median that moves from the anchor by more than the factor four in step size drops all step-size evidence:
        # only this round's two reports remain, and the anchor moves to the median.
        P = report(P, 1e5, 1.1e5)
        @test P.step_count == P.step_since == 2 && P.own_reports == [1.0, 1.0]
        @test P.inverse_step ≈ 1.05e5 && abs(P.anchor - log(P.own_step[1])) < 1e-6
        # 0.1.23's lane median, mirrored from batched-nuts' tests: the lower middle of an even number
        middle(values, take) = ext.online_lane_median(values, Float64.(take))
        values = [3.0, -1.0, 10.0, 0.5, 7.0, 100.0]
        @test middle(values, [1, 1, 1, 1, 1, 0]) ≈ 3.0 atol = 1e-6
        @test middle(values, [1, 1, 1, 1, 0, 0]) ≈ 0.5 atol = 1e-6
        @test middle(values, [0, 0, 0, 0, 0, 1]) == 100.0
        # Only finite values take part: one infinite own 1 / step^2 made the median
        # infinite, so that no chain agreed with it and none ever ended its warm-up.
        @test middle([1.0, 2.0, 3.0, Inf], ones(4)) ≈ 2.0 atol = 1e-6
        @test middle([fill(2.6, 8); fill(Inf, 8)], ones(16)) == 2.6
        @test middle([1.0, NaN, 3.0, -Inf, 5.0], ones(5)) ≈ 3.0 atol = 1e-6
        # 0.1.26: a chain whose trajectory was rejected outright, so that its own step size leaves the factor-four range,
        # leaves the step-size evidence as a chain that did not report would: it adds nothing and keeps what it gave.
        # Four chains whose spread keeps the pool from settling, aimed at 0.95.
        P, acc = P_ONLINE.PooledStep(fill(log(0.3), 4); target = 0.95), [0.97, 0.985, 0.96, 0.97]
        for _ in 1:3
            P = P_ONLINE.online_pooled(four, P, trues(4), acc, fill(0.3, 4)).P
        end
        @test !P.pool_settled && P.own_reports ≈ fill(2.0, 4)
        left = P_ONLINE.online_pooled(four, P, trues(4), [acc[1:3]; 0.0], fill(0.3, 4)).P
        quiet = P_ONLINE.online_pooled(four, P, [true, true, true, false], acc, fill(0.3, 4)).P
        centre = sum(sort(log.(left.own_step))[2:3]) / 2
        @test abs(log(left.own_step[4]) - centre) > 2 * log(P_ONLINE.POOLED_STEP_GROWTH)
        @test left.own_reports ≈ quiet.own_reports ≈ [2.6, 2.6, 2.6, 1.6] && left.own_steps ≈ quiet.own_steps
        @test left.step_weight ≈ quiet.step_weight ≈ 9.4 && left.inverse_step ≈ quiet.inverse_step &&
              left.step_count == quiet.step_count
        # a charted segment's update of a chain's own step size is the first report's
        for target in (0.8, 0.95)
            a, old = [1.0, 0.998, target, 0.0], log.([0.03, 0.03, 0.3, 0.1])
            got = P_ONLINE.online_chart_steps(old, old, falses(4), a, target, P_ONLINE.POOLED_STEP_GROWTH,
                                              P_ONLINE.POOLED_OWN_GAIN, log(1e-290))
            @test got ≈ -0.5 .* log.(P_ONLINE.online_pooled(four, P_ONLINE.PooledStep(old; target), trues(4), a, exp.(old)).P.own_step)
        end
    end
    @testset "a warm-up of the step size" begin
        # First steps 1,000 times too small or 100 times too large must be followed promptly. Acceptance falls with the
        # step size and is the target at 0.3, or at `careful` for a target of 0.95.
        accept(step, best) = 0.8^((step / best)^2)
        plain(c, n, step) = (accept(step, 0.3), 3)
        careful = 0.3 * sqrt(log(0.95) / log(0.8))
        for (target, best) in ((0.8, 0.3), (0.95, careful)), factor in (1.0, 1e-3, 1e2)
            tuned, P, _ = settle_steps(eight, fill(factor * 0.3, 8), plain; target)
            @test maximum(P.completed) < 60 && abs(log(tuned / best)) < 0.15
        end
        # One chain needs small steps for 32 transitions. The other seven finish together first, and their shared
        # estimate stays fixed.
        narrow(c, n, step) = (accept(step, c == 1 && n <= 32 ? 0.003 : 0.3), c == 1 ? 1 : 7)
        tuned, P, trace = settle_steps(eight, [0.003; fill(0.3, 7)], narrow)
        first_done = first(o for o in trace if !any(o.P.warming[2:end]))
        @test first_done.P.warming[1] && first_done.round == 14
        @test P.completed[2:end] == fill(2, 7) && P.completed[1] > 32
        @test all(o.P.log_step == first_done.P.log_step for o in trace if o.round >= first_done.round)
        # Chains that start far out settle on the step size of chains that start in place. A chain's trajectories are
        # accepted in full while it is far out, each one brings it four times closer, and a trajectory has about
        # 3 / step leapfrog steps.
        from(out) = settle_steps(eight, fill(50^-0.25, 8), (c, n, step) ->
            (out && c / 4^(n - 1) > 1 ? 1.0 : accept(step, 0.3), clamp(round(Int, 3 / step), 1, 63)))
        (far, P_far, _), (near, _, _) = from(true), from(false)
        @test maximum(P_far.completed) < 200 && abs(log(far / near)) < 0.15
        # A chain not yet in the bulk warms on when the others end, and ends once it has arrived.
        P = P_ONLINE.PooledStep(fill(log(0.3), 8))
        for k in 1:6
            done, P = P_ONLINE.online_pooled(eight, P, P.warming, fill(0.8, 8), fill(0.3, 8); arrived = [k > 5; trues(7)])
            @test P.warming == [k < 6; fill(k < 2, 7)] && done == (k == 6)
        end
    end
    @testset "the stream's barrier and the chains that count" begin
        # at a barrier a chain ends its warm-up in the bulk only, if it was pooled when the pool settled or its own step
        # size is at least a quarter of the shared one
        growth, shared = P_ONLINE.POOLED_STEP_GROWTH, log(0.3)
        own(step) = 1 / step^2
        ends(pooled, step, arrived, settled) = ext.online_barrier_end([1.0], [pooled], [own(step)], shared, [arrived],
                                                                      settled, growth) == [0.0]
        @test ends(1.0, 0.003, 1.0, true) && ends(0.0, 0.08, 1.0, true) && !ends(0.0, 0.07, 1.0, true)
        @test !ends(1.0, 0.3, 0.0, true) && !ends(1.0, 0.3, 1.0, false)
        # at least half the median number of kept draws, and no fewer than eight, cut to the shortest
        counts(kept) = ext.online_counted(kept)[1:2]
        @test counts([10, 10, 10, 10]) == (trues(4), 10)
        @test counts([0, 3, 20, 20, 25]) == (Bool[0, 0, 1, 1, 1], 20)
        @test counts([9, 30, 40, 50]) == (Bool[0, 1, 1, 1], 30)
        @test !any(counts([5, 5, 5])[1])
    end
end

@testset "online warm-up" begin
    rng = Xoshiro(7)
    y, s, c = [1.0, -2.0, 0.5, 3.0, 0.0], [1.0, 2.0, 0.5, 1.5, 3.0], [0.2, -1.0, 0.0, 0.7, 1.3]
    for (noisy, form) in ((false, [1.0, 1.0, 0.0, 1.0, 0.0]), (true, [0.0, 1.0, 1.0, 0.0, 1.0]))
        t = toy_target(y, s, c, form; noisy)
        J, p, d = length(t.effects), length(t.shared), length(t.names)
        @testset "the frame density and its gradient (noisy = $noisy)" begin
            for _ in 1:5
                ch = some_chart(rng, J, p)
                r = randn(rng, d)
                frame(r_) = first(P_ONLINE.frame_density!(zeros(d), t, ch, r_))
                g, gm = zeros(d), zeros(d)
                f, x, lp, gx = P_ONLINE.frame_density!(g, t, ch, r)
                @test g ≈ numerical_gradient(frame, r) rtol = 1e-6 atol = 1e-6
                @test lp == t.density(gm, x) && gx == gm
                # the volume factor is the map's Jacobian determinant, but for the whitening's constant log det L
                point(r_) = P_ONLINE.frame_density!(zeros(d), t, ch, r_)[2]
                jacobian = reduce(hcat, [(point(r .+ e) .- point(r .- e)) ./ 2e-6 for e in eachcol(1e-6 .* Matrix(I, d, d))])
                @test f - lp ≈ logabsdet(jacobian)[1] - logdet(LowerTriangular(ch.L)) rtol = 1e-6 atol = 1e-6
                # the control vector holds the chart, or the model's own coordinates
                control = [1.0; P_ONLINE.chart_vector(ch)]
                @test length(control) == P_ONLINE.online_control_length(t)
                @test isequal(P_ONLINE.frame_value_and_gradient(t, control, r), (f, g, x, lp, gx))
                own = P_ONLINE.frame_value_and_gradient(t, zeros(length(control)), x)
                @test own[1] == own[4] == lp && own[2] == own[5] == gx && own[3] == x
            end
        end
    end

    @testset "step size pieces" begin
        # A charted segment counts as one report to each chain's own step. A chain about to search keeps its seed.
        for target in (0.8, 0.95)
            a = [1.0, 0.998, target, 0.0, 0.875, 1.0, 0.0, 1.0]
            old = log.([0.03, 0.03, 0.3, 0.1, 0.1, 0.03, 1e-290, 1e-290])
            seed = max.(old .+ P_ONLINE.ONLINE_GAIN .* (a .- target), log(1e-290))
            got = P_ONLINE.online_chart_steps(old, seed, (1:8) .== 6, a, target, P_ONLINE.POOLED_STEP_GROWTH,
                                              P_ONLINE.POOLED_OWN_GAIN, log(1e-290))
            @test got[1] == got[2] && 1.83 < exp(got[1] - old[1]) < 1.84
            @test got[3] == old[3] && got[4] < old[4] && got[6] == seed[6]
            @test got[7] == old[7] && got[8] - old[8] ≈ got[1] - old[1]
        end
        @test P_ONLINE.online_target(0.95) === 0.95 && P_ONLINE.OnlineSettings().target == P_ONLINE.ONLINE_TARGET == 0.8
        for bad in (0.0, 1.0, -0.1, 1.5, NaN)
            @test_throws ArgumentError P_ONLINE.online_target(bad)
            @test_throws ArgumentError P_ONLINE.PooledStep(zeros(2); target = bad)
        end
        @test P_ONLINE.PooledStep(zeros(2); target = 0.95).target == 0.95
        @test P_ONLINE.PooledStep(log.([0.1, 0.2, 0.5])).log_step ≈ sum(log.([0.1, 0.2, 0.5])) / 3
        @test_throws ArgumentError P_ONLINE.PooledStep([0.0])
        # A trajectory implies a step size at most four times its own (batched-nuts 0.1.22): full acceptance would
        # imply an infinite one.
        implied(a) = P_ONLINE.online_implied(a, 0.5, 0.8, P_ONLINE.POOLED_STEP_GROWTH)
        @test implied(0.5) ≈ 0.5 / (0.2 * 0.25)
        @test all(implied(a) ≈ 1 / (4 * 0.5)^2 for a in (1.0, 1 - 1e-12, 0.99)) && implied(0.98) > 1 / (4 * 0.5)^2
        # A saved run holds its settings as Julia writes a struct, field by field without their names: another list of
        # fields could not read a save of this checkpoint schema.
        @test fieldnames(P_ONLINE.OnlineSettings) == (:chains, :segment, :ending, :flat_segments, :flat_tol, :cap, :bulk,
            :learn, :tolerance, :warm, :final, :draws, :keep, :forget, :levels, :metric_rank, :window, :max_depth,
            :rounds_per_batch, :ess, :rhat, :look, :capacity, :target, :refit_growth)
        @test P_ONLINE.window_size(P_ONLINE.OnlineSettings()) == 16_000
        @test P_ONLINE.window_size(P_ONLINE.OnlineSettings(window = 200)) == 200
    end

    @testset "the pieces as ReactiveKernelMethods methods" begin
        if Base.find_package("ReactiveKernelMethods") === nothing
            @test_skip "ReactiveKernelMethods is not in this environment"
        else
            @eval using ReactiveKernelMethods
            Base.invokelatest(online_method_tests, rng)
        end
    end

    # A new operation in a method must also reach portable C++.
    # bench/online_cpp_check.jl emits the methods, compiles them and calls them
    # beside the same closed method run natively (the frame beside the plain Julia too), on a small model written as graphs.
    @testset "the pieces emitted as portable C++" begin
        compiler = something(Sys.which("clang++-21"), Sys.which("c++"), Some(nothing))
        if Base.find_package("ReactiveKernelMethods") === nothing || compiler === nothing
            @test_skip "needs ReactiveKernelMethods and a C++17 compiler"
        else
            include(joinpath(@__DIR__, "..", "bench", "online_cpp_check.jl"))
            checked = Base.invokelatest(online_cpp_check)
            @test sort(collect(keys(checked))) == ["chart_steps", "ending", "frame", "frame_typed", "pooled", "refit", "segment"]
            for (name, r) in checked
                @test all(<(1e-13), values(r.worst))
                @test all(<(1e-13), values(r.beside_plain))
            end
        end
    end

    @testset "a closed start with a HalfCauchy scale emits to C++" begin
        if Base.find_package("ReactiveKernelMethods") === nothing
            @test_skip "ReactiveKernelMethods is not in this environment"
        else
            @eval using ReactiveKernelMethods
            Base.invokelatest() do
                plan, built = toy_model()
                cells = (; x = (; location = :m, log_scale = :x_ls, target = 1.0))
                model = P_ONLINE.online_rkppl_model(built, plan; cells)
                E = P_ONLINE.online_entries(model; chains = 4, prepare = false)
                @test !isempty(string(ReactiveKernelMethods.cpp_source(E.start; bindings = (; E.bindings.vg_model))))
            end
        end
    end

    @testset "a short run with ReactiveKernelMethods' NUTS" begin
        if Base.find_package("ReactiveKernelMethods") === nothing
            @test_skip "ReactiveKernelMethods is not in this environment"
        else
            @eval using ReactiveKernelMethods
            t = toy_target(y, s, c, [1.0, 1.0, 1.0, 1.0, 1.0])
            t_stuck = toy_target(y, s, c, [1.0, 1.0, 1.0, 1.0, 1.0]; stuck_above = 20.0)    # see "One chain starts" below

            # A coupled target: its NUTS segment and entries default to the
            # few-directions chart, 8 directions at most the 5 effects. A transition of one family refuses another's
            # control, and the entries refuse a transition of another family than theirs.
            tc = Target(t.names, t.effects, t.form, t.density, t.prior, t.pullback; coupled = trues(length(t.effects)))
            @test_throws ArgumentError Target(t.names, t.effects, t.form, t.density, t.prior, t.pullback; coupled = [true])
            EXT_N = Base.get_extension(P_ONLINE, :PreWarmupHMCReactiveKernelMethodsExt)
            nuts_c = Base.invokelatest(P_ONLINE.segment_online_nuts, tc)
            Jc, pc = length(tc.effects), length(tc.shared)
            @test nuts_c.control_length == EXT_N.few_control_length(Jc, Jc, pc)
            @test Base.invokelatest(P_ONLINE.segment_online_nuts, t).control_length == P_ONLINE.online_control_length(t)
            rc = randn(Xoshiro(3), length(tc.names))
            gc = zeros(length(rc))
            fc = tc.density(gc, rc)
            @test_throws DimensionMismatch Base.invokelatest(EXT_N.segment_run, nuts_c, rc, fc, gc, 0.1,
                                                             zeros(P_ONLINE.online_control_length(tc)), 1, 1, 1)
            nuts_e = Base.invokelatest(P_ONLINE.segment_online_nuts, tc; family = P_ONLINE.EffectChartFamily())
            @test_throws ArgumentError Base.invokelatest(P_ONLINE.online_entries, tc; chains = 4, nuts = nuts_e,
                                                         settings = P_ONLINE.OnlineSettings(chains = 4), prepare = false)

            x0 = randn(Xoshiro(1), length(t.names), 4)
            # resumable entries: cold day 1 -> carried day 2 (finite and NaN log_step) + fallback. The stream ends on
            # the evidence: no draw count
            settings = P_ONLINE.OnlineSettings(; chains = 4, segment = 5, cap = 2000, ess = 100.0, look = 25)
            E = Base.invokelatest(P_ONLINE.online_entries, t; chains = 4, settings, groups = true)
            seeds = Int64[1001, 1002, 1003, 1004]
            s = Base.invokelatest(P_ONLINE.online_start, E, x0)
            @test s.n_kept_divergent == 0 && s.kept_divergent == zeros(Int, 4)
            looks, progress, draws = Vector{Float64}[], Float64[], [Vector{Float64}[] for _ in 1:4]
            kept_div_count, kept_div_per_chain = 0, zeros(Int, 4)
            pushes = Any[]
            while s.phase != 4
                s, rep = Base.invokelatest(P_ONLINE.online_step, E, seeds, s)
                isnan(rep.look_row[1]) || push!(looks, copy(rep.look_row))
                push!(progress, rep.progress)
                for j in 1:rep.kept_count
                    push!(draws[rep.kept_chain[j]], rep.kept_X[:, j])
                    if rep.kept_div[j]
                        kept_div_count += 1
                        kept_div_per_chain[rep.kept_chain[j]] += 1
                    end
                end
                rep.kept_count > 0 && push!(pushes, (copy(s.kept), rep.kept_X[:, 1:rep.kept_count], rep.kept_chain[1:rep.kept_count]))
            end
            @test s.n_kept_divergent == kept_div_count && s.kept_divergent == kept_div_per_chain
            @test s.control[1] == 1.0 && s.next_control[1] == 1.0 && all(isfinite, s.next_control) && all(isfinite, s.X)
            @test !s.stopped && s.status == 0 && s.ess_bulk >= 100 && s.ess_tail >= 100 && s.rhat < 1.01
            Base.invokelatest(recorded_stream_tests, E)
            @test !isempty(looks) && looks[end][4:6] == [s.ess_bulk, s.ess_tail, s.rhat] && looks[end][1] == s.cut
            @test all(r -> r[1] >= 8 && r[2] >= 1 && r[3] > 0 && r[6] >= 1 - 1e-12, looks) && issorted(r[3] for r in looks)
            @test progress[end] == 1.0 && all(p -> 0 <= p <= 1, progress)
            # the end also needs every chain with kept draws to agree: the last look
            # read that R-hat, and a look that did not need it reports NaN
            @test looks[end][7] < 1.01 && all(r -> isnan(r[7]) || r[7] >= 1 - 1e-12, looks)
            # the store holds each chain's kept draws 1, 1 + kstride, ... (all of them before it is full)
            K = settings.capacity
            @test all(c -> s.kstored[c] == length(draws[c][1:s.kstride:end]) &&
                           all(s.KS[:, (c-1)*K+j] == draws[c][1+(j-1)*s.kstride] for j in 1:s.kstored[c]), 1:4)
            EXT_ONLINE = Base.get_extension(P_ONLINE, :PreWarmupHMCReactiveKernelMethodsExt)
            # the same calls with a store of 8 draws a chain: thinned evenly, every chain's store at most full
            KS8, stored8, stride8 = zeros(length(t.names), 8 * 4), zeros(Int, 4), 1
            owned8, KF8 = copy(KS8), zeros(8 * 4)
            ownedF8 = copy(KF8)
            for (kept, X, chains) in pushes
                n = length(chains)
                dest, compact, ns, stride = EXT_ONLINE.online_store_writes(stored8, stride8, kept, chains, n, size(KS8, 2))
                F = [sum(x) for x in eachcol(X)]     # stands in for each draw's log density
                EXT_ONLINE.online_store_apply!(owned8, ownedF8, stored8, dest, compact, X, F, 1:n, chains, n)
                source = EXT_ONLINE.online_store_places(stored8, stride8, kept, chains, n, size(KS8, 2))[1]
                KF8 = EXT_ONLINE.online_store_fill_entries(KF8, source, F)
                KS8, stored8, stride8 = EXT_ONLINE.online_store_push(KS8, stored8, stride8, kept, X, chains, length(chains))
                @test online_same_bits(owned8, KS8) && ns == stored8 && stride == stride8
                @test online_same_bits(ownedF8, KF8) &&
                      all(KF8[(c-1)*8+j] == sum(KS8[:, (c-1)*8+j]) for c in 1:4 for j in 1:stored8[c])
            end
            @test stride8 > 1 && all(<=(8), stored8)
            # The agreement check's chains: every chain with at least 8 kept draws, cut to the fewest;
            # one with fewer, such as a chain still warming up, is not read. A lagging chain far from the counted ones
            # (as on dyes, where the left-out chains held theta near -2e5 and the counted ones near 1,500) stops the
            # end although the counted chains agree among themselves.
            kept_l = [40, 40, 40, 12, 0]
            with_l = EXT_ONLINE.online_with_draws(kept_l)
            @test with_l[1] == [true, true, true, true, false] && with_l[2] == 12
            counted_l = EXT_ONLINE.online_counted(kept_l)
            @test counted_l[1] == [true, true, true, false, false] && counted_l[2] == 40
            rng_l, Kl = Xoshiro(11), 64
            KSl = zeros(2, Kl * 5)
            for c in 1:5, j in 1:kept_l[c]
                KSl[:, (c - 1) * Kl + j] = randn(rng_l, 2) .+ (c == 4 ? 50.0 : 0.0)
            end
            among = ReactiveKernelMethods.worst_ess_rhat(KSl, counted_l[1], 40)
            @test among[4] && among[3] < 1.1
            every_l = ReactiveKernelMethods.worst_ess_rhat(KSl, with_l[1], with_l[2])
            @test every_l[4] && every_l[3] > 1.5 && !EXT_ONLINE.online_all_agree(every_l[3], every_l[4], 1.01)
            @test EXT_ONLINE.online_all_agree(1.005, true, 1.01) && !EXT_ONLINE.online_all_agree(NaN, true, 1.01) &&
                  !EXT_ONLINE.online_all_agree(1.005, false, 1.01)
            @test all(c -> stored8[c] == length(draws[c][1:stride8:end]) &&
                           all(KS8[:, (c-1)*8+j] == draws[c][1+(j-1)*stride8] for j in 1:stored8[c]), 1:4)
            # a finished state stays finished
            again, _ = Base.invokelatest(P_ONLINE.online_step, E, seeds, s)
            @test isequal(again, s)
            # a group is distinct chains of the run, or a mask over all of them, and a joined part must fit its group
            let record = first(Base.invokelatest(P_ONLINE.online_coordinate, E, seeds, Base.invokelatest(P_ONLINE.online_start, E, x0)))
                step_group(g) = Base.invokelatest(P_ONLINE.online_group, E, seeds, record, g)
                join(parts, groups) = Base.invokelatest(P_ONLINE.online_join, E, record, parts, groups)
                for g in ([0, 1], [4, 5], [2, 2], Int[], falses(4))
                    @test_throws ArgumentError step_group(g)
                end
                @test_throws DimensionMismatch step_group([true, false, true])
                part = step_group([1, 2])
                @test_throws ArgumentError join([part, part], [[1, 2], [2, 3]])
                @test_throws DimensionMismatch join([part], [[1, 2], [3, 4]])
                @test_throws DimensionMismatch join([part], [[1, 2, 3]])
            end
            # The consuming call borrows alternating outputs. Feed them back
            # directly, then continue from a private checkpoint instead.
            let owned = Base.invokelatest(P_ONLINE.online_start, E, x0), ref = deepcopy(owned)
                for k in (:KS, :KF, :WX, :WGX, :WS, :WLP, :WC)
                    bad = merge(owned, NamedTuple{(k,)}((selectdim(owned[k], 1, 1:1),)))
                    @test_throws DimensionMismatch Base.invokelatest(P_ONLINE.online_coordinate!, E, seeds, bad)
                end
                for call in 1:5
                    call == 4 && (owned = deepcopy(owned))
                    histories = NamedTuple{EXT_ONLINE.HISTORY_FIELDS}(owned)
                    owned, report = Base.invokelatest(P_ONLINE.online_step!, E, seeds, owned)
                    ref, reference = Base.invokelatest(P_ONLINE.online_step, E, seeds, ref)
                    @test all(k -> owned[k] === histories[k], keys(histories))
                    @test all(k -> online_same_bits(owned[k], ref[k]), keys(ref))
                    @test all(k -> online_same_bits(report[k], reference[k]), keys(reference))
                end
            end
            # Chains in groups: the same run with the chains in groups between barriers, the grouping
            # changing at every barrier, gives the step's kept draws, its looks and its final state, bit for bit
            groupings = ([1:4], [1:2, 3:4], [[1], [2], [3], [4]], [[1, 3], [2, 4]])
            record, rep = Base.invokelatest(P_ONLINE.online_coordinate, E, seeds, Base.invokelatest(P_ONLINE.online_start, E, x0))
            gdraws, glooks, barriers = [Vector{Float64}[] for _ in 1:4], Vector{Float64}[], 0
            chart_updates = unrefitted = 0
            # `online_step` run beside it from the same start, one call a barrier
            lockstep = Base.invokelatest(P_ONLINE.online_start, E, x0)
            differing_calls, learning_ends = Any[], 0
            while !rep.finished && barriers < 5000
                barriers += 1
                groups = groupings[mod1(barriers, length(groupings))]
                parts = [Base.invokelatest(P_ONLINE.online_group, E, seeds, record, g) for g in groups]
                if barriers <= 2 * length(groupings)
                    # a part holds its own chains only, one block a chain in every array; joining leaves the rest as it was
                    per_chain, untouched = E.groups.per_chain, deepcopy(record)
                    @test all(zip(groups, parts)) do (g, p)
                        keys(p) == per_chain.outputs && all(keys(p)) do k
                            whole = haskey(record, k) ? record[k] : E.groups.out0[k]
                            4 * size(p[k], ndims(p[k])) == length(g) * size(whole, ndims(whole))
                        end
                    end
                    for (g, p) in zip(groups, parts)
                        one = Base.invokelatest(P_ONLINE.online_join, E, record, [p], [g])
                        others = setdiff(1:4, g)
                        @test all(per_chain.outputs) do k
                            before_k = haskey(record, k) ? record[k] : E.groups.out0[k]
                            isequal(EXT_ONLINE.chain_blocks(one[k], 4, g), p[k]) &&
                                isequal(EXT_ONLINE.chain_blocks(one[k], 4, others), EXT_ONLINE.chain_blocks(before_k, 4, others))
                        end
                    end
                    mask = Bool[c in groups[end] for c in 1:4]
                    issorted(groups[end]) &&
                        @test isequal(Base.invokelatest(P_ONLINE.online_group, E, seeds, record, mask), parts[end])
                    @test isequal(record, untouched)
                end
                record = Base.invokelatest(P_ONLINE.online_join, E, record, parts, groups)
                before = record
                record, rep = Base.invokelatest(P_ONLINE.online_coordinate, E, seeds, record)
                compare_owned_barrier(EXT_ONLINE, E, seeds, before, record, rep)
                # After every call the coordinator's state is the step's, the call in which learning ends included: both
                # start the stream there (phase 3). So are the reports that are not draw buffers.
                lockstep, lrep = Base.invokelatest(P_ONLINE.online_step, E, seeds, lockstep)
                differ = [k for k in EXT_ONLINE.ONLINE_STATE if !isequal(record[k], lockstep[k])]
                differ_r = [k for k in (:finished, :progress, :learning, :trace, :kept_count, :look_row)
                            if !isequal(rep[k], lrep[k])]
                isempty(differ) && isempty(differ_r) ||
                    push!(differing_calls, (; barrier = barriers, phase = (record.phase, lockstep.phase), differ, differ_r))
                # A host's stop in the call after learning ends, before any group has run, ends both alike: no kept draws
                if before.phase == 1 && record.phase != 1
                    learning_ends += 1
                    @test record.phase == 3 && lockstep.phase == 3 && rep.kept_count == 0
                    stopped_g, srep_g = Base.invokelatest(P_ONLINE.online_coordinate, E, seeds, record; stop = true)
                    compare_owned_barrier(EXT_ONLINE, E, seeds, record, stopped_g, srep_g; stop = true)
                    stopped_s, srep_s = Base.invokelatest(P_ONLINE.online_step, E, seeds, lockstep; stop = true)
                    @test stopped_g.phase == 4 && stopped_g.stopped && stopped_g.status == 1 && srep_g.finished &&
                          srep_g.kept_count == 0 && sum(stopped_g.kept) == 0
                    @test all(k -> isequal(stopped_g[k], stopped_s[k]), EXT_ONLINE.ONLINE_STATE)
                    @test all(k -> isequal(srep_g[k], srep_s[k]), (:finished, :progress, :learning, :kept_count, :look_row))
                end
                # learning in rounds: a batch that ended too few transitions ends no segment and has a NaN trace row
                if before.phase == 1 && !isnan(rep.trace[1])
                    trace = NamedTuple{Tuple(Symbol.(EXT_ONLINE.ONLINE_TRACE_FIELDS))}(Tuple(rep.trace))
                    # each chain's mean acceptance over the segment; the target for a chain that ended none
                    # (the groups' transitions of this batch are joined into `record` before its end)
                    before_acc = [n > 0 ? a / n : settings.target for (a, n) in zip(before.Lacc, before.Lcount)]
                    @test trace.step_size_median ≈ exp(median(before.log_step))
                    # The chart and the metric are fitted on one schedule, once the transitions have grown by
                    # `refit_growth` since the last refit, and stay between refits: both fits read the window, so fits
                    # at every segment's end would cost quadratic in learning's length.
                    fitted(r) = (r.control, r.inverse_mass, r.metric_directions, r.metric_variances)
                    if record.transitions < (1 + settings.refit_growth) * before.refit_at
                        @test fitted(record) == fitted(before) && record.refit_at == before.refit_at
                        unrefitted += 1
                    else
                        @test record.refit_at in (before.refit_at, record.transitions)
                        @test record.control == before.control || record.refit_at == record.transitions
                    end
                    if before.control[1] == 0 && record.control[1] != 0
                        @test trace.step_sizes_searched == length(seeds)
                    elseif trace.step_sizes_searched == 0
                        if before.control[1] == 0
                            @test record.log_step ≈ max.(before.log_step .+ 1.5 .* (before_acc .- settings.target), log(1e-290))
                        else
                            # one report to each chain's running average of 1 / step^2, which it enters with gain 0.75
                            rejected = max.(1 .- before_acc, (1 - settings.target) / 16) ./ (1 - settings.target)
                            @test record.log_step ≈ before.log_step .- 0.5 .* log.(0.25 .+ 0.75 .* rejected)
                            chart_updates += 1
                        end
                    end
                end
                isnan(rep.look_row[1]) || push!(glooks, copy(rep.look_row))
                for j in 1:rep.kept_count
                    push!(gdraws[rep.kept_chain[j]], rep.kept_X[:, j])
                end
            end
            @test rep.finished && barriers > length(groupings) && gdraws == draws && isequal(glooks, looks)
            @test chart_updates > 0 && unrefitted > 0
            isempty(differing_calls) || @info "online_step and online_coordinate differ" first(differing_calls, 5)
            @test isempty(differing_calls) && learning_ends == 1 && lockstep.phase == 4
            @test all(k -> isequal(record[k], s[k]), EXT_ONLINE.ONLINE_STATE)
            # An ended transition is mapped alone, in learning and in the stream, never with the rest of the batch's
            # buffer: the entries have used the map on single rows only, whatever `rounds_per_batch` is
            mapped_rows = [n for (kind, n) in keys(E.bindings.model_rows.maps.prepared) if kind === :model_rows]
            @test mapped_rows == [1]
            # and it reaches the window in model coordinates: the newest row is the last kept draw, and every row's
            # log density and gradient are the model's there
            newest = s.wnext == 0 ? size(s.WX, 1) : s.wnext
            @test s.WX[newest, :] == pushes[end][2][:, end]
            @test s.WC[newest] == Float64(pushes[end][3][end])
            @test all(b -> 1.0 <= s.WC[b] <= 4.0 && s.WC[b] == floor(s.WC[b]), 1:s.wfilled)
            @test all(1:s.wfilled) do b
                g_b = zeros(length(t.names))
                lp_b = t.density(g_b, s.WX[b, :])
                isapprox(s.WLP[b], lp_b; rtol = 1e-8, atol = 1e-8) && isapprox(s.WGX[b, :], g_b; rtol = 1e-8, atol = 1e-8)
            end
            # The coordinator's replay uses each chain's records once, in order: the same as reading all of them for
            # every round
            let rng_r = Xoshiro(21), width = 16, C_r = 5, first_r = 33, last_r = 48
                rounds_of = [sort(shuffle(rng_r, first_r:last_r)[1:k]) for k in (0, 1, 5, 16, 9)]
                n_of, flat = length.(rounds_of), zeros(Int, width * C_r)
                for c in 1:C_r
                    flat[(c - 1) * width .+ (1:n_of[c])] = rounds_of[c]
                end
                place(c, r) = (k = findfirst(==(r), rounds_of[c]); k === nothing ? 0 : (c - 1) * width + k)
                order_r, count_r = EXT_ONLINE.online_kept_order(flat, n_of, width, first_r, last_r, width * C_r)
                @test count_r == sum(n_of)
                @test order_r[1:count_r] == [place(c, r) for r in first_r:last_r for c in 1:C_r if place(c, r) > 0]
                acc_r, step_r, now_r = rand(rng_r, width * C_r), rand(rng_r, width * C_r), fill(0.5, C_r)
                used = zeros(Int, C_r)
                for r in first_r:last_r
                    mask, acc, at, any_r, used = EXT_ONLINE.online_reports_at(flat, acc_r, step_r, n_of, used, width, r, now_r)
                    places = place.(1:C_r, r)
                    @test mask == (places .> 0) && any_r == any(>(0), places)
                    @test acc == [k > 0 ? acc_r[k] : 0.0 for k in places] && at == [k > 0 ? step_r[k] : 0.5 for k in places]
                end
                @test used == n_of
            end
            # Learning in rounds: a round is one leapfrog step of every chain, so no chain waits for
            # another. At a batch end every chain has taken a step in each round since its trajectory started, and one whose
            # trajectory ended started its next in the round after (`start + Pn - 1 == rounds`). A segment ends at a
            # batch end once the chains have ended `n_seg` transitions a chain together. Every chain starts its next
            # trajectory with the metric the last refit chose.
            u = Base.invokelatest(P_ONLINE.online_start, E, x0)
            refits_u = Any[]
            while u.phase <= 1 && length(refits_u) < 2
                u, report_u = Base.invokelatest(P_ONLINE.online_step, E, seeds, u)
                if u.phase == 1
                    @test all(u.start .+ u.Pn .- 1 .== u.rounds) && u.rounds % settings.rounds_per_batch == 0
                    @test all(isfinite, u.X) && sum(u.Lcount) < E.inputs.n_seg * 4 + 4 * settings.rounds_per_batch
                end
                isnan(report_u.trace[1]) || push!(refits_u, (deepcopy(u), copy(report_u.trace)))
            end
            (u1, trace_u1), (u2, trace_u2) = refits_u
            d_u = length(t.names)
            @test u1.control[1] == 0.0 && u1.uncharted_var != ones(d_u) && sum(u1.Lcount) == 0
            @test u1.wfilled > 0 && all(b -> 1.0 <= u1.WC[b] <= 4.0 && u1.WC[b] == floor(u1.WC[b]), 1:u1.wfilled)
            @test u2.wfilled > 0 && all(b -> 1.0 <= u2.WC[b] <= 4.0 && u2.WC[b] == floor(u2.WC[b]), 1:u2.wfilled)
            # The second window replaces rows of the first. Refresh even when the row count has not doubled.
            field_u(name) = trace_u2[findfirst(==(name), EXT_ONLINE.ONLINE_TRACE_FIELDS)]
            @test u2.control[1] == 0.0 && 2 <= u2.uncharted_rows == field_u("window_used")
            @test u2.uncharted_var != u1.uncharted_var
            if (u1.inverse_mass, u1.metric_directions, u1.metric_variances) !=
                    (u2.inverse_mass, u2.metric_directions, u2.metric_variances)
                @test field_u("step_sizes_searched") == 4
            end
            # the host's stop: in the stream, a last look and the evidence's end; before it, no kept draws
            h = Base.invokelatest(P_ONLINE.online_start, E, x0)
            while h.phase != 3
                h, _ = Base.invokelatest(P_ONLINE.online_step, E, seeds, h)
            end
            h, _ = Base.invokelatest(P_ONLINE.online_step, E, seeds, h)
            h, rep = Base.invokelatest(P_ONLINE.online_step, E, seeds, h; stop = true)
            @test h.phase == 4 && rep.finished && rep.kept_count == 0 && all(isfinite, h.X) && h.control[1] == 1.0
            @test h.stopped == !(h.ess_bulk >= 100 && h.ess_tail >= 100 && h.rhat < 1.01)
            @test h.status == (any(h.counted) && h.cut >= 8 ? 0 : 1)
            l = Base.invokelatest(P_ONLINE.online_start, E, x0)
            l, _ = Base.invokelatest(P_ONLINE.online_step, E, seeds, l)
            l, rep = Base.invokelatest(P_ONLINE.online_step, E, seeds, l; stop = true)
            @test l.phase == 4 && rep.finished && l.stopped && l.status == 1 && !any(l.counted) && sum(l.kept) == 0
            @test isnan(l.ess_bulk) && rep.progress == 0.0 && l.next_control == l.control
            # One chain starts where the model cannot be evaluated: at a finite point,
            # m = 40, where the log density is -Inf and the gradient is not finite (`stuck_above`). It never moves: its
            # step size falls to learning's floor and its own 1 / step^2 is infinite. The other three learn the chart,
            # end their warm-up and end the stream on their evidence; the stuck chain is reported as one that never ended
            # its warm-up and is not counted. The bounds (calls, max_rounds) are the check's: with the infinite median
            # no chain ended its warm-up (189,120 rounds in 3000 calls, nothing kept).
            E_stuck = Base.invokelatest(P_ONLINE.online_entries, t_stuck; chains = 4, settings)
            x0_stuck = copy(x0)
            x0_stuck[1, 2] = 40.0
            u = Base.invokelatest(P_ONLINE.online_start, E_stuck, x0_stuck)
            @test u.F[2] == -Inf && !all(isfinite, u.G[:, 2]) && isfinite(u.F[1]) && isfinite(u.F[3]) && isfinite(u.F[4])
            calls = 0
            while u.phase != 4 && calls < 2000
                u, _ = Base.invokelatest(P_ONLINE.online_step, E_stuck, seeds, u)
                calls += 1
            end
            @test u.phase == 4 && !u.stopped && u.status == 0 && u.rhat < 1.01 && u.ess_bulk >= 100 && u.learned
            @test u.counted == Bool[1, 0, 1, 1] && u.kept[2] == 0 && u.warming[2] > 0.5 && u.F[2] == -Inf
            # One chain starts at a point no chart can hold (a location of 1e200 overflows). The other three take the
            # chart without it and end on their evidence, near the step size of the healthy run `s`. The chain outside
            # goes on in the model's own coordinates: no kept draw, not counted, nothing for the pooled step size.
            # Before, the chart stayed away from every chain and the run had not ended after 3000 calls.
            x0_far = copy(x0)
            x0_far[1, 4] = 1e200
            on_entries(one) = (seeds, u) -> Base.invokelatest(P_ONLINE.online_group, E, seeds, u, one)
            function far_run(groupings; group = on_entries)
                u, rep = Base.invokelatest(P_ONLINE.online_start, E, x0_far), (; finished = false)
                groupings === nothing || ((u, rep) = Base.invokelatest(P_ONLINE.online_coordinate, E, seeds, u))
                calls, kept_X = 0, Vector{Float64}[]
                while !rep.finished && calls < 2000
                    calls += 1
                    if groupings !== nothing
                        g = groupings[mod1(calls, length(groupings))]
                        parts = [group(one)(seeds, u) for one in g]
                        u = Base.invokelatest(P_ONLINE.online_join, E, u, parts, g)
                        u, rep = Base.invokelatest(P_ONLINE.online_coordinate, E, seeds, u)
                    else
                        u, rep = Base.invokelatest(P_ONLINE.online_step, E, seeds, u)
                    end
                    append!(kept_X, [rep.kept_X[:, j] for j in 1:rep.kept_count])
                end
                u, rep, kept_X
            end
            far, far_rep, far_X = far_run(nothing)
            @test far_rep.finished && far.status == 0 && far.learned && far.learned_at < settings.cap && far.control[1] == 1.0
            @test far.in_chart == Bool[1, 1, 1, 0] && far.counted == Bool[1, 1, 1, 0] && far.kept[4] == 0 && far.warming[4] > 0.5
            @test far.rhat < 1.01 && far.ess_bulk >= 100 && all(x -> all(isfinite, x), far_X)
            @test 0.5 < exp(far.pool_log_step - s.pool_log_step) < 2.0
            @test all(s.in_chart)
            # the same run with the chains in groups, bit for bit
            far_g, _, far_gX = far_run(([[4], [1, 2, 3]], [[3, 4], [1, 2]]))
            @test isequal(far_gX, far_X) && all(k -> isequal(far_g[k], far[k]), EXT_ONLINE.ONLINE_STATE)
            # and with the groups on a worker of their own (`group_worker`, as WarmupHMC's chart route runs all but
            # the first on Julia's threads), which slices the chain outside the chart and its diagonal as
            # `online_group` does
            w = Base.invokelatest(EXT_ONLINE.group_worker, E, t)
            on_worker(one) = (seeds, u) -> Base.invokelatest(EXT_ONLINE.worker_group, w, E, seeds, u, one)
            far_w, _, far_wX = far_run(([[4], [1, 2, 3]], [[3, 4], [1, 2]]); group = on_worker)
            @test isequal(far_wX, far_X) && all(k -> isequal(far_w[k], far[k]), EXT_ONLINE.ONLINE_STATE)
            # A carried chain at a location of 1e15, where the day's chart cannot hold it but the log density is finite:
            # it starts outside. The chart the first call refits from the bulk holds its point, so it joins there, at the
            # same point. Its density is still far below the bulk's, so it keeps no draw and does not count, and the
            # other three end without it. (No start of this toy was seen to come back far enough to count.)
            x_join = copy(s.X)
            x_join[1, 4] = 1e15
            u = Base.invokelatest(P_ONLINE.carried_start, E, x_join, s.next_control, log.(s.step))
            @test u.phase == 2 && u.in_chart == Bool[1, 1, 1, 0] && isfinite(u.LP[4])
            joined_at, calls, rep = 0, 0, (; finished = false)
            while !rep.finished && calls < 2000
                calls += 1
                u, rep = Base.invokelatest(P_ONLINE.online_step, E, seeds .+ 100, u)
                joined_at == 0 && u.in_chart[4] && (joined_at = calls)
            end
            @test joined_at == 1
            @test rep.finished && u.status == 0 && all(u.in_chart)
            @test u.counted == Bool[1, 1, 1, 0] && u.kept[4] == 0 && u.rhat < 1.01
            s2 = Base.invokelatest(P_ONLINE.carried_start, E, s.X, s.next_control, log.(s.step))
            @test s2.phase == 2 && s2.learned && s2.learning == 1.0 && s2.n_model_evaluations == 4
            saw_learn = false
            while s2.phase != 4
                s2, _ = Base.invokelatest(P_ONLINE.online_step, E, seeds .+ 100, s2)
                saw_learn |= (s2.phase == 1)
            end
            @test !saw_learn && s2.n_first_step == 0 && s2.learned && s2.learned_at == 0 && s2.control == s.next_control
            @test s2.next_control[1] == 1.0 && all(isfinite, s2.next_control) && all(isfinite, s2.X)
            s2_nan = Base.invokelatest(P_ONLINE.carried_start, E, s.X, s.next_control)
            @test s2_nan.phase == 2 && all(isnan, s2_nan.log_step)
            s2_nan_next, _ = Base.invokelatest(P_ONLINE.online_step, E, seeds .+ 200, s2_nan)
            @test s2_nan_next.phase in (3, 4) && s2_nan_next.n_first_step > 0
            cold_at_sX = Base.invokelatest(P_ONLINE.online_start, E, s.X)
            @test isequal(Base.invokelatest(P_ONLINE.carried_start, E, s.X, nothing), cold_at_sX)
            # a carried chart that holds no point falls back to the cold start
            bad_chart = P_ONLINE.chart_from_vector(s.next_control[2:end], length(t.effects), length(t.shared))
            bad_chart.L[1, 1] = 0.0
            @test isequal(Base.invokelatest(P_ONLINE.carried_start, E, s.X, bad_chart, log.(s.step)), cold_at_sX)
            # Two of the four chains start where the model cannot be evaluated (`x0_stuck` above), so more than half
            # are never in the bulk. The two that sample start the evidence once their number has held for as long again
            # as it took to form (before, `in_since` stayed -1 and learning could only reach the cap), and they end
            # the run. The entries watch one loss a call, from two chains' draws: here the watched loss keeps setting lows more
            # than `flat_tol` below the last, and with chains outside the bulk the end waits 4 times as long as the mark took
            # (`online_outwaited`), so learning still reaches the cap (measured: it had not ended at a cap of 8000 either).
            x0_two = copy(x0_stuck)
            x0_two[1, 4] = 40.0
            v = Base.invokelatest(P_ONLINE.online_start, E_stuck, x0_two)
            calls = 0
            while v.phase != 4 && calls < 2000
                v, _ = Base.invokelatest(P_ONLINE.online_step, E_stuck, seeds, v)
                calls += 1
            end
            @test v.phase == 4 && !v.stopped && v.status == 0 && v.rhat < 1.01 && v.ess_bulk >= 100
            @test v.held == 2 && v.in_since >= 2 * v.held_since > 0 && v.losses >= 2 * settings.flat_segments
            @test v.learned || v.learned_at >= settings.cap
            @test v.counted == Bool[1, 0, 1, 0] && v.kept[2] == v.kept[4] == 0
            # the chart family's `sits` says whether a control holds a chart that sits, and fails on none
            ext = Base.get_extension(P_ONLINE, :PreWarmupHMCReactiveKernelMethodsExt)
            record(control) = Base.invokelatest(ext.online_frame_control, control, E.inputs.effects, E.inputs.shared,
                                                E.inputs.form, E.inputs.data)
            sits(control) = Base.invokelatest(E.bindings.sits, permutedims(s.X), record(control))
            bad_control = copy(s.next_control)
            bad_control[end] = 0.0
            nan_control = copy(s.next_control)
            nan_control[2] = NaN
            @test sits(s.next_control) && !sits(zeros(length(s.next_control))) && !sits(bad_control) &&
                  !sits(nan_control)
            # A chart fitted from carried draws (`draws`): the run's stored kept draws as yesterday's,
            # with the model's gradients at them. The entry takes the learning window's shape (`E.rows` rows), the
            # draws first and padding that weighs 0 after them, as the window's unfilled rows; its chart is the
            # learning's own refit on those same rows and weights.
            K = size(s.KS, 2) ÷ 4
            Dk = reduce(hcat, [s.KS[:, (c - 1) * K + j] for c in 1:4 for j in 1:s.kstored[c]])
            N, d, rows = size(Dk, 2), size(Dk, 1), E.rows
            @test N < rows    # so the padding is exercised
            GDk = zeros(d, N)
            foreach(i -> t.density(view(GDk, :, i), Dk[:, i]), 1:N)
            prev = record(E.inputs.default_control)
            # the draws' rows as two chains, halves of the weighted draws (online_draws_chains), as the entry passes
            refit(X, G, w) = Base.invokelatest(E.bindings.refit, X, G, w, ext.online_draws_chains(w), E.inputs.levels,
                                               prev)
            padded_rows(A) = vcat(A, zeros(rows - size(A, 1), size(A, 2)))
            padded(v) = vcat(v, zeros(rows - length(v)))
            fitk = Base.invokelatest(P_ONLINE.draws_chart, E, Dk, GDk)
            want = refit(padded_rows(permutedims(Dk)), padded_rows(permutedims(GDk)), padded(ones(N)))
            @test N >= E.inputs.min_rows && fitk.used == N && fitk.control[1] == 1.0
            @test isequal(fitk.control, want[1]) && isequal(fitk.numbers, want[2])
            # equal weights: the starts evenly spaced over the draws' order
            @test fitk.X0 == Dk[:, [ceil(Int, (k - 0.5) / 4 * N) for k in 1:4]]
            s3 = Base.invokelatest(P_ONLINE.draws_start, E, Dk, GDk; log_step = log.(s.step))
            scaled = Base.invokelatest(P_ONLINE.draws_chart, E, Dk, GDk; metric = :diagonal)
            @test isequal(s3, Base.invokelatest(P_ONLINE.carried_start, E, scaled, log.(s.step)))
            unit = Base.invokelatest(P_ONLINE.draws_start, E, Dk, GDk; log_step = log.(s.step), metric = :unit)
            @test isequal(unit, Base.invokelatest(P_ONLINE.carried_start, E, fitk.X0, fitk.control, log.(s.step)))
            @test unit.metric_applied == 0 && unit.inverse_mass == ones(d)
            @test s3.metric_applied == scaled.metric_usable == d
            @test s3.phase == 2 && s3.learned && s3.control == fitk.control && s3.n_model_evaluations == 4
            # A saved frame ignores the model-coordinate scale even if a cold start would fit a different one.
            other_scale = merge(s3, (; uncharted_var = fill(100.0, d)))
            saved_step, saved_report = Base.invokelatest(P_ONLINE.online_step, E, seeds .+ 300, s3)
            other_step, other_report = Base.invokelatest(P_ONLINE.online_step, E, seeds .+ 300, other_scale)
            @test isequal(saved_report, other_report)
            @test isequal(saved_step, merge(other_step, (; uncharted_var = saved_step.uncharted_var)))
            # An invalid saved chart must use exactly the cold metric and its first step-size search.
            bad_saved = merge(scaled, (; control = zeros(length(scaled.control))))
            fallback = Base.invokelatest(P_ONLINE.carried_start, E, bad_saved)
            cold = Base.invokelatest(P_ONLINE.online_start, E, scaled.X0)
            @test fallback.metric_applied == 0 && fallback.uncharted_var != ones(d)
            @test isequal(Base.invokelatest(P_ONLINE.online_step, E, seeds, fallback),
                          Base.invokelatest(P_ONLINE.online_step, E, seeds, cold))
            saw_learn3 = false
            while s3.phase != 4
                s3, _ = Base.invokelatest(P_ONLINE.online_step, E, seeds .+ 300, s3)
                saw_learn3 |= (s3.phase == 1)
            end
            @test s3.inverse_mass == scaled.inverse_mass && s3.metric_applied == d
            @test !saw_learn3 && s3.status == 0 && s3.control == fitk.control && all(isfinite, s3.X)
            # weights, and draws with a non-finite number: weight 0, a row of zeros, never in the fit
            lw = randn(Xoshiro(3), N)
            lw[3] = -Inf
            Dbad, GDbad = copy(Dk), copy(GDk)
            Dbad[1, 1] = NaN
            GDbad[2, 2] = Inf
            wv = [i <= 3 ? 0.0 : exp(lw[i] - maximum(lw[4:end])) for i in 1:N]
            rows_of(A) = [wv[i] > 0.0 ? A[k, i] : 0.0 for i in 1:N, k in 1:d]
            fitw = Base.invokelatest(P_ONLINE.draws_chart, E, Dbad, GDbad, lw)
            wantw = refit(padded_rows(rows_of(Dbad)), padded_rows(rows_of(GDbad)), padded(wv))
            @test fitw.used == N - 3 && isequal(fitw.control, wantw[1]) && all(isfinite, fitw.control)
            # The diagonal sees the same rows and weights as the chart, in its frame.
            fitmw = Base.invokelatest(P_ONLINE.draws_chart, E, Dbad, GDbad, lw; metric = :diagonal)
            @test isequal(fitmw.control, fitw.control) && fitmw.X0 == fitw.X0 && fitmw.used == fitw.used
            live = wv .> 0
            p_live = wv[live] ./ sum(wv)
            mapped = Base.invokelatest(P_ONLINE.frame_draws, E, fitw.control, Dk[:, live])
            R_live, _, G_live = Base.invokelatest(E.bindings.frame_rows, permutedims(Dk[:, live]),
                                                  permutedims(GDk[:, live]), zeros(count(live)), record(fitw.control))
            v = ((mapped.R .- mapped.R * p_live) .^ 2) * p_live
            G_live_t = permutedims(G_live)
            vg = ((G_live_t .- G_live_t * p_live) .^ 2) * p_live
            @test mapped.holds && R_live ≈ permutedims(mapped.R)
            @test fitmw.frame_sd ≈ sqrt.(v ./ (1 - sum(abs2, p_live)))
            @test fitmw.inverse_mass ≈ sqrt.(v ./ vg)
            # systematic resampling: chain k's start is the first draw whose running weight reaches (k - 1/2) / 4
            run_w = cumsum(wv)
            @test fitw.X0 == Dbad[:, [findfirst(>=((k - 0.5) / 4 * run_w[end]), run_w) for k in 1:4]]
            # fewer usable draws than the family's min_rows: no chart, and the start is the cold one, bit for bit
            few = fill(-Inf, N)
            few[1:E.inputs.min_rows-1] .= 0.0
            fitf = Base.invokelatest(P_ONLINE.draws_chart, E, Dk, GDk, few)
            @test fitf.used == E.inputs.min_rows - 1 && all(iszero, fitf.control) && all(isnan, fitf.numbers)
            @test isequal(Base.invokelatest(P_ONLINE.draws_start, E, Dk, GDk, few),
                          Base.invokelatest(P_ONLINE.online_start, E, fitf.X0))
            # more draws than the window's rows, or draws of another model's dimension, are refused before the entry
            @test_throws ArgumentError Base.invokelatest(P_ONLINE.draws_chart, E, zeros(d, rows + 1), zeros(d, rows + 1))
            @test_throws DimensionMismatch Base.invokelatest(P_ONLINE.draws_chart, E, zeros(d + 1, 8), zeros(d + 1, 8))
            # Opt-in native multi-threading for the effects refit (`tasks` on `draws_chart`, `refit_tasks` on `online_entries`)
            @test_throws ArgumentError Base.invokelatest(P_ONLINE.draws_chart, E, Dk, GDk; tasks = 0)
            @test_throws ArgumentError Base.invokelatest(P_ONLINE.online_entries, t; chains = 4, settings, refit_tasks = 0)
            fit_t3 = Base.invokelatest(P_ONLINE.draws_chart, E, Dk, GDk; tasks = 3)
            @test fit_t3.used == fitk.used && fit_t3.X0 == fitk.X0
            @test fit_t3.control ≈ fitk.control rtol = 1e-11 atol = 1e-12
            @test fit_t3.numbers ≈ fitk.numbers rtol = 1e-11 atol = 1e-12
            E_rt3 = Base.invokelatest(P_ONLINE.online_entries, t; chains = 4, settings, refit_tasks = 3)
            fit_rt3 = Base.invokelatest(P_ONLINE.draws_chart, E_rt3, Dk, GDk)
            @test fit_rt3.control ≈ fitk.control rtol = 1e-11 atol = 1e-12
            @test fit_rt3.numbers ≈ fitk.numbers rtol = 1e-11 atol = 1e-12
            # Direct parity check of `online_refit_effects` and `online_refit_effects_threaded` with ridge > 0 and
            # zero-`Pt` fallback (`use_pt = false`)
            let rng3 = Xoshiro(93), N3 = 48, p3 = 4, J3 = 12
                th3 = randn(rng3, N3, p3); xc3 = randn(rng3, N3, J3); gl3 = randn(rng3, N3, J3)
                w3 = [i <= 4 ? 0.0 : 1.0 for i in 1:N3]
                g3 = 0.25 .* randn(rng3, N3, 2) .- 0.3
                ls3 = hcat(zeros(N3, 4), reduce(hcat, [g3[:, mod1(j, 2)] for j in 1:6]), 0.3 .* randn(rng3, N3, 2))
                lam3 = zeros(N3)
                grid3 = collect(P_ONLINE.ONLINE_GRID)
                for ridge3 in (0.0, 2.5)
                    r_seq = Base.invokelatest(EXT_N.online_refit_effects, xc3, gl3, ls3, lam3, th3, w3, grid3, 4, ridge3)
                    r_thr = Base.invokelatest(EXT_N.online_refit_effects_threaded, xc3, gl3, ls3, lam3, th3, w3, grid3, 4, ridge3, 4)
                    @test r_thr[3] == r_seq[3]
                    @test r_thr[1] ≈ r_seq[1] rtol = 1e-12 atol = 1e-12
                    @test r_thr[2] ≈ r_seq[2] rtol = 1e-12 atol = 1e-12
                    @test r_thr[4] ≈ r_seq[4] rtol = 1e-12 atol = 1e-12
                end
                # Verify zero-Pt fallback (`use_pt = false`) agrees with prebuilt `Pt` (`use_pt = true`)
                reg3 = Base.invokelatest(EXT_N.online_regressors, th3, w3)
                Xv3 = reg3[1]; live3 = w3 .> 0; wl3 = ifelse.(live3, w3, 0.0); elv3 = ifelse.(live3, exp.(-2.0 .* lam3), 0.0)
                sc3 = Base.invokelatest(EXT_N.online_scan_effect_scales, ls3, lam3, live3)
                Pt3 = Base.invokelatest(EXT_N.online_build_pt, Xv3, wl3)
                v_pt = Base.invokelatest(EXT_N.online_refit_varying, xc3, gl3, ls3, sc3[1], sc3[2], sc3[3], Xv3,
                                         reg3[2], reg3[3], reg3[4], w3, live3, wl3, elv3, Pt3, true, 36, grid3, 4, 0.0,
                                         zeros(J3), zeros(J3, p3), zeros(J3), zeros(J3))
                v_direct = Base.invokelatest(EXT_N.online_refit_varying, xc3, gl3, ls3, sc3[1], sc3[2], sc3[3], Xv3,
                                             reg3[2], reg3[3], reg3[4], w3, live3, wl3, elv3, zeros(1, 1), false, 36,
                                             grid3, 4, 0.0, zeros(J3), zeros(J3, p3), zeros(J3), zeros(J3))
                @test v_direct[3] == v_pt[3]
                @test v_direct[1] ≈ v_pt[1] rtol = 1e-11 atol = 1e-12
                @test v_direct[2] ≈ v_pt[2] rtol = 1e-11 atol = 1e-12
            end
            # Scoring from draws prepares only the refit and maps. A later start adds the density and a step
            # completes the bindings, reusing those same functions. Compare with the entries already run above.
            El = Base.invokelatest(P_ONLINE.online_entries, t; chains = 4, settings)
            built(k, part = :compiled) = Base.invokelatest(EXT_N.entry_built, El, k, part)
            binding_kinds(e) = filter(k -> Base.invokelatest(EXT_N.entry_built, e, k, :binding),
                                      (:refit, :maps, :density, :bindings))
            @test_throws ArgumentError Base.invokelatest(P_ONLINE.online_entries, t; chains = 4, settings, rows = -1)
            @test hasproperty(El, :bindings) && isempty(binding_kinds(El))
            @test !any(built, EXT_N.ENTRY_KINDS) && !built(:state0, :value) && !built(:groups, :value)
            @test isequal(Base.invokelatest(P_ONLINE.draws_chart, El, Dk, GDk), fitk)
            @test binding_kinds(El) == (:refit,)
            @test isequal(Base.invokelatest(P_ONLINE.frame_draws, El, fitk.control, Dk),
                          Base.invokelatest(P_ONLINE.frame_draws, E, fitk.control, Dk))
            @test filter(built, EXT_N.ENTRY_KINDS) == (:draws, :frame) && built(:draws, :prepared) &&
                  built(:frame, :prepared) && !built(:state0, :value)
            @test binding_kinds(El) == (:refit, :maps)
            from_draws = Base.invokelatest(EXT_N.entry_part, El, :refit, :binding)
            from_frame = Base.invokelatest(EXT_N.entry_part, El, :maps, :binding)
            layout(x) = x isa AbstractArray ? (typeof(x), size(x)) : typeof(x)
            plan = getfield(El, :plan)
            @test keys(El.state0) == EXT_N.ONLINE_STATE && map(layout, El.state0) == map(layout, EXT_N.plan_state(plan))
            @test keys(EXT_N.online_state_exemplar(d, 4, plan.J, plan.p, plan.N, plan.F, plan.L, plan.K)) ==
                  EXT_N.ONLINE_STATE
            s_l = Base.invokelatest(P_ONLINE.online_start, El, x0)
            @test isequal(El.reports0, NamedTuple{EXT_N.ONLINE_REPORTS}(map(k -> s_l[k], EXT_N.ONLINE_REPORTS)))
            @test isequal(s_l, Base.invokelatest(P_ONLINE.online_start, E, x0))
            @test binding_kinds(El) == (:refit, :maps, :density)
            @test isequal(Base.invokelatest(P_ONLINE.carried_start, El, fitk.X0, fitk.control, log.(s.step)),
                          Base.invokelatest(P_ONLINE.carried_start, E, fitk.X0, fitk.control, log.(s.step)))
            @test !built(:bindings, :binding)
            @test isequal(Base.invokelatest(P_ONLINE.online_step, El, seeds, s_l),
                          Base.invokelatest(P_ONLINE.online_step, E, seeds, s_l))
            @test built(:bindings, :binding) && keys(El.bindings) == EXT_N.STEP_BINDINGS
            @test El.bindings === El.bindings
            @test El.bindings.refit === from_draws.refit && El.bindings.frame_rows === from_frame.frame_rows &&
                  El.bindings.sits === from_frame.sits
            # Draws (and gradients) in a chart's frame (`frame`): the frame density (src/online/chart.jl)
            # maps the positions back, draw by draw, and has the same gradients there. More draws than the window's rows are
            # mapped a window at a time.
            Je, pe = length(t.effects), length(t.shared)
            chart_k = P_ONLINE.chart_from_vector(fitk.control[2:end], Je, pe)
            fr = Base.invokelatest(P_ONLINE.frame_draws, E, fitk.control, Dk)
            back_Dk, want_G = through_frame(t, chart_k, fr.R, GDk)
            @test fr.holds && size(fr.R) == size(Dk) && maximum(abs.(back_Dk .- Dk)) < 1e-11
            @test fr.condition == P_ONLINE.draws_condition(fr.R) &&
                  fr.diagonal_condition == P_ONLINE.draws_condition(Dk ./ std(Dk; dims = 2))
            @test 1 <= fr.condition < Inf && 1 <= fr.diagonal_condition < Inf
            frg = Base.invokelatest(P_ONLINE.frame_draws, E, fitk.control, Dk, GDk)
            @test keys(frg) == (:R, :G, :holds, :loss) && frg.holds
            @test frg.R == fr.R
            @test maximum(abs.(frg.G .- want_G)) < 1e-11           # one rounding of the positions moves `want_G` by 1e-12
            @test length(frg.loss) == d && frg.loss == P_ONLINE.frame_loss(frg.R, frg.G)
            ref_loss = EXT_N.online_new_draw_loss(permutedims(frg.R), permutedims(frg.G), trues(N), t.effects, t.shared)
            @test maximum(frg.loss[t.effects]) ≈ ref_loss[1] && maximum(frg.loss[t.shared]) ≈ ref_loss[2]
            copies = cld(rows + 1, N)
            fr_many = Base.invokelatest(P_ONLINE.frame_draws, E, fitk.control, repeat(Dk, 1, copies))
            @test fr_many.holds && size(fr_many.R, 2) == copies * N > rows && isequal(fr_many.R, repeat(fr.R, 1, copies))
            frg_many = Base.invokelatest(P_ONLINE.frame_draws, E, fitk.control, repeat(Dk, 1, copies), repeat(GDk, 1, copies))
            @test frg_many.holds && isequal(frg_many.R, repeat(frg.R, 1, copies)) &&
                  isequal(frg_many.G, repeat(frg.G, 1, copies)) && frg_many.loss ≈ frg.loss
            # a control whose chart does not sit (its factor's last diagonal 0): `holds` false, `R`, `G`, `loss` NaN
            fr_bad = Base.invokelatest(P_ONLINE.frame_draws, E, bad_control, Dk)
            @test !fr_bad.holds && all(isnan, fr_bad.R) && isnan(fr_bad.condition) &&
                  fr_bad.diagonal_condition == fr.diagonal_condition
            frg_bad = Base.invokelatest(P_ONLINE.frame_draws, E, bad_control, Dk, GDk)
            @test !frg_bad.holds && all(isnan, frg_bad.R) && all(isnan, frg_bad.G) &&
                  length(frg_bad.loss) == d && all(isnan, frg_bad.loss)
            # no chart (flag 0, as `draws_chart` gives from too few draws), wrong lengths, mismatched GD, bad fit
            @test_throws ArgumentError Base.invokelatest(P_ONLINE.frame_draws, E, fitf.control, Dk)
            @test_throws ArgumentError Base.invokelatest(P_ONLINE.frame_draws, E, fitf.control, Dk, GDk)
            @test_throws DimensionMismatch Base.invokelatest(P_ONLINE.frame_draws, E, fitk.control[1:end-1], Dk)
            @test_throws DimensionMismatch Base.invokelatest(P_ONLINE.frame_draws, E, fitk.control, zeros(d + 1, 8))
            @test_throws DimensionMismatch Base.invokelatest(P_ONLINE.frame_draws, E, fitk.control, Dk, zeros(d, N - 1))
            @test_throws ArgumentError Base.invokelatest(P_ONLINE.frame_draws, E, (; inverse_mass = ones(d)), Dk, GDk)
            @test_throws DimensionMismatch Base.invokelatest(P_ONLINE.frame_draws, E,
                                                             (; control = bad_control, inverse_mass = ones(d + 1)), Dk, GDk)
            # Standalone `frame_loss`: unit, diagonal (with and without `metric_valid` / `centre`), and low-rank metric
            # against dense oracle, exact zero on a matching Gaussian, NamedTuple dispatch, edge cases, and single-source
            # ReactiveKernels C++ emission.
            @test P_ONLINE.frame_loss(zeros(3, 0), zeros(3, 0)) |> v -> length(v) == 3 && all(isnan, v)
            @test P_ONLINE.frame_loss(zeros(0, 4), zeros(0, 4)) == Float64[]
            lrng = Xoshiro(77)
            ld, lM, lk = 6, 40, 2
            c_lr = randn(lrng, ld)
            D_lr = exp.(0.6 .* randn(lrng, ld))
            U_lr = Matrix(qr(randn(lrng, ld, lk)).Q)[:, 1:lk]
            S_lr = [0.25, 4.0]
            A_lr = Diagonal(sqrt.(D_lr)) * (I + U_lr * Diagonal(sqrt.(S_lr) .- 1.0) * U_lr')
            M_inv = A_lr * A_lr'
            Z_std = randn(lrng, ld, lM)
            R_gauss = c_lr .+ A_lr * Z_std
            G_gauss = -(M_inv \ (R_gauss .- c_lr))
            @test maximum(P_ONLINE.frame_loss(R_gauss, G_gauss; inverse_mass = D_lr, directions = U_lr,
                                              variances = S_lr, centre = c_lr)) < 1e-26
            # Padded inactive zero column with variance 1 gives the exact same loss.
            U_pad = hcat(U_lr, zeros(ld))
            S_pad = vcat(S_lr, 1.0)
            R_arb, G_arb = randn(lrng, ld, lM), randn(lrng, ld, lM)
            Z_oracle = A_lr \ (R_arb .- c_lr)
            GZ_oracle = A_lr' * G_arb
            loss_oracle = vec(mean((Z_oracle .+ GZ_oracle) .^ 2; dims = 2))
            loss_lr = P_ONLINE.frame_loss(R_arb, G_arb; inverse_mass = D_lr, directions = U_lr,
                                          variances = S_lr, centre = c_lr)
            @test loss_lr ≈ loss_oracle rtol = 1e-12
            @test P_ONLINE.frame_loss(R_arb, G_arb; inverse_mass = D_lr, directions = U_pad,
                                      variances = S_pad, centre = c_lr) ≈ loss_lr rtol = 1e-13
            @test P_ONLINE.frame_loss(R_arb, G_arb,
                                      (; inverse_mass = D_lr, metric_directions = U_pad,
                                         metric_variances = S_pad, centre = c_lr)) ≈ loss_lr rtol = 1e-13
            # Diagonal + centre matches internal `online_diagonal_loss`.
            loss_diag = P_ONLINE.frame_loss(R_arb, G_arb; inverse_mass = D_lr, centre = c_lr)
            od_loss = EXT_N.online_diagonal_loss(permutedims(R_arb), permutedims(G_arb), trues(lM), c_lr, D_lr,
                                                 [1, 2, 3], [4, 5, 6])
            @test maximum(loss_diag[1:3]) ≈ od_loss[1] && maximum(loss_diag[4:6]) ≈ od_loss[2]
            # `metric_valid` follows `online_carried_metric`: invalid entries fall back to mass 1.0.
            mv = Bool[true, false, true, true, false, true]
            bad_mass = copy(D_lr)
            bad_mass[2] = Inf
            bad_mass[4] = -2.0
            eff_mass = [D_lr[1], 1.0, D_lr[3], 1.0, 1.0, D_lr[6]]
            @test P_ONLINE.frame_loss(R_arb, G_arb; inverse_mass = bad_mass, metric_valid = mv) ≈
                  P_ONLINE.frame_loss(R_arb, G_arb; inverse_mass = eff_mass) rtol = 1e-14
            @test P_ONLINE.frame_loss(R_arb, G_arb, (; inverse_mass = bad_mass, metric_valid = mv)) ≈
                  P_ONLINE.frame_loss(R_arb, G_arb; inverse_mass = eff_mass) rtol = 1e-14
            # Refusal checks on malformed `frame_loss` arguments.
            @test_throws DimensionMismatch P_ONLINE.frame_loss(R_arb, G_arb[:, 1:end-1])
            @test_throws DimensionMismatch P_ONLINE.frame_loss(R_arb, G_arb; inverse_mass = ones(ld + 1))
            @test_throws DimensionMismatch P_ONLINE.frame_loss(R_arb, G_arb; centre = zeros(ld + 1))
            @test_throws ArgumentError P_ONLINE.frame_loss(R_arb, G_arb; inverse_mass = bad_mass)
            @test_throws ArgumentError P_ONLINE.frame_loss(R_arb, G_arb; metric_valid = mv)
            @test_throws ArgumentError P_ONLINE.frame_loss(R_arb, G_arb; directions = U_lr)
            @test_throws ArgumentError P_ONLINE.frame_loss(R_arb, G_arb; variances = S_lr)
            @test_throws ArgumentError P_ONLINE.frame_loss(R_arb, G_arb; directions = 2.0 .* U_lr, variances = S_lr)
            @test_throws ArgumentError P_ONLINE.frame_loss(R_arb, G_arb; directions = hcat(U_lr, zeros(ld)),
                                                           variances = vcat(S_lr, 2.0))
            @test_throws ArgumentError P_ONLINE.frame_loss(R_arb, G_arb; centre = [NaN; zeros(ld - 1)])
            # Traceability check: `online_metric_column_loss` compiles cleanly through ReactiveKernels (k = 0 and k = 2)
            # and emits portable C++ (via ReactiveKernelMethods' matrix ABI) and JAX source.
            @eval ReactiveKernels.@kernel _test_loss_k(R::Matrix{Float64}, G::Matrix{Float64}, centre::Vector{Float64},
                                                       inverse_mass::Vector{Float64}, directions::Matrix{Float64},
                                                       variances::Vector{Float64}) = begin
                loss = P_ONLINE.online_metric_column_loss(R, G, centre, inverse_mass, directions, variances)
            end
            prep_l = ReactiveKernels.prepare(_test_loss_k; want = :loss)
            for (U_t, S_t, want_t) in ((zeros(ld, 0), Float64[], loss_diag), (U_lr, S_lr, loss_lr))
                @test Base.invokelatest(prep_l, R_arb, G_arb, c_lr, D_lr, U_t, S_t) ≈ want_t rtol = 1e-13
            end
            @test !isempty(string(ReactiveKernels.jax_source(_test_loss_k;
                have = (:R, :G, :centre, :inverse_mass, :directions, :variances), want = :loss)))
            @eval ReactiveKernelMethods.@kernel _test_loss_phase(R, G, centre, inverse_mass, directions, variances) = begin
                d = size(R, 1)
            end
            @eval ReactiveKernelMethods.@kernel _test_loss_step!(s) = begin
                loss = P_ONLINE.online_metric_column_loss(s.R, s.G, s.centre, s.inverse_mass, s.directions, s.variances)
                return loss
            end
            loss_ins = (; R = R_arb, G = G_arb, centre = c_lr, inverse_mass = D_lr,
                        directions = U_lr, variances = S_lr)
            loss_entry = ReactiveKernelMethods.compile_state_transition(
                _test_loss_phase, _test_loss_step!, loss_ins;
                hints = merge(loss_ins, (; loss = zeros(ld))), outputs = (:loss,))
            @test !isempty(string(ReactiveKernelMethods.cpp_source(loss_entry)))
            # the yardstick: the square root of the covariance's largest over its smallest eigenvalue
            @test P_ONLINE.draws_condition([1.0 -1.0 0.0 0.0; 0.0 0.0 2.0 -2.0]) ≈ 2.0
            @test P_ONLINE.draws_condition([1.0 -1.0 0.0 0.0; 0.0 0.0 1.0 -1.0]) ≈ 1.0
            @test isnan(P_ONLINE.draws_condition(ones(2, 1))) && isnan(P_ONLINE.draws_condition([1.0 NaN; 0.0 1.0]))
            @test P_ONLINE.draws_condition([1.0 -1.0 0.0 0.0; 0.0 0.0 1e-12 -1e-12]) ≈ 1e12
            # A singular covariance gives Inf: no more draws than coordinates (12 coordinates: 6 and 12 draws threw a
            # DomainError, 12 draws over their standard deviations gave 3e8), a repeated coordinate, identical draws
            Xs = randn(Xoshiro(1), 12, 200)
            @test all(n -> P_ONLINE.draws_condition(Xs[:, 1:n]) == P_ONLINE.diagonal_condition(Xs[:, 1:n]) == Inf,
                      (2, 6, 12))
            @test 1 <= P_ONLINE.draws_condition(Xs[:, 1:13]) < Inf && 1 <= P_ONLINE.draws_condition(Xs) < Inf
            @test P_ONLINE.draws_condition(vcat(Xs, Xs[12:12, :])) == Inf && P_ONLINE.draws_condition(ones(3, 5)) == Inf
            # The few-directions chart through its own map: its plain inverse (`few_inverse`), draw by draw. Entries
            # built for emission only map draws too: the frame entry is prepared on its first call.
            few3 = P_ONLINE.FewChartFamily(3)
            Ec = Base.invokelatest(P_ONLINE.online_entries, tc; chains = 4, settings, family = few3, prepare = false)
            mf = Base.invokelatest(EXT_N.few_methods, tc; directions = 3, rows = N)
            cf, _ = Base.invokelatest(EXT_N.few_refit, mf, permutedims(Dk), permutedims(GDk), ones(N),
                                      EXT_N.few_omega(Jc, min(3 + 8, Jc)))
            control_c = EXT_N.few_control_pack(vcat(1.0, zeros(length(Ec.frame_inputs.control) - 1)), cf.dl, cf.UF, cf.e,
                                               cf.B, cf.m, cf.Lp)
            @test Ec.draws_prepared === nothing && isempty(binding_kinds(Ec))
            frc = Base.invokelatest(P_ONLINE.frame_draws, Ec, control_c, Dk)
            @test binding_kinds(Ec) == (:maps,)
            want_c = reduce(hcat, [Base.invokelatest(EXT_N.few_inverse, mf, cf, Dk[:, i]) for i in 1:N])
            @test frc.holds && maximum(abs.(frc.R .- want_c)) < 1e-12 && frc.diagonal_condition == fr.diagonal_condition
            frcg = Base.invokelatest(P_ONLINE.frame_draws, Ec, control_c, Dk, GDk)
            @test frcg.holds && frcg.R == frc.R && frcg.loss == P_ONLINE.frame_loss(frcg.R, frcg.G)
            # Check FewChartFamily's mapped frame gradients against the target's own frame density gradient at each point.
            want_cg = reduce(hcat, [Base.invokelatest(EXT_N.few_frame, mf, cf, want_c[:, i]).g for i in 1:N])
            @test maximum(abs.(frcg.G .- want_cg)) < 1e-11
            few_ref_loss = EXT_N.online_new_draw_loss(permutedims(frcg.R), permutedims(frcg.G), trues(N), tc.effects, tc.shared)
            @test maximum(frcg.loss[tc.effects]) ≈ few_ref_loss[1] && maximum(frcg.loss[tc.shared]) ≈ few_ref_loss[2]
            # Fit one window and score it and a held-out set crossing a window boundary. Supplying only these
            # bindings must suffice. The second pass through the same entries reuses both prepared entries.
            train = 0.3 .* randn(Xoshiro(11), d, 400)
            held_out = 0.3 .* randn(Xoshiro(12), d, 402)
            grads = similar(train)
            held_grads = similar(held_out)
            foreach(i -> t.density(view(grads, :, i), train[:, i]), axes(train, 2))
            foreach(i -> t.density(view(held_grads, :, i), held_out[:, i]), axes(held_out, 2))
            no_density(g, x) = error("scoring saved gradients must not evaluate the density")
            scoring_target = Target(t.names, t.effects, t.form, no_density, t.prior, t.pullback)
            function score(e)
                fit = Base.invokelatest(P_ONLINE.draws_chart, e, train, grads)
                training = Base.invokelatest(P_ONLINE.frame_draws, e, fit.control, train)
                validation = Base.invokelatest(P_ONLINE.frame_draws, e, fit.control, held_out)
                @test fit.used == 400 && training.holds && validation.holds && size(validation.R) == size(held_out)
                val_grad = Base.invokelatest(P_ONLINE.frame_draws, e, fit.control, held_out, held_grads)
                @test val_grad.holds && val_grad.R == validation.R && size(val_grad.G) == size(held_grads)
                @test val_grad.loss == P_ONLINE.frame_loss(val_grad.R, val_grad.G)
                @test isequal(Base.invokelatest(P_ONLINE.frame_draws, e, fit, held_out, held_grads), val_grad)
                scaled_fit = Base.invokelatest(P_ONLINE.draws_chart, e, train, grads; metric = :diagonal)
                @test isequal(fit, NamedTuple{keys(fit)}(scaled_fit))
                @test scaled_fit.metric_usable == d && all(scaled_fit.metric_valid)
                @test scaled_fit.frame_sd ≈ vec(std(training.R; dims = 2))
                val_scaled = Base.invokelatest(P_ONLINE.frame_draws, e, scaled_fit, held_out, held_grads)
                @test val_scaled.holds && val_scaled.R == val_grad.R && val_scaled.G == val_grad.G
                @test val_scaled.loss ≈ P_ONLINE.frame_loss(val_grad.R, val_grad.G, scaled_fit) rtol = 1e-14
                (; fit, training, validation, val_grad, scaled_fit, val_scaled)
            end
            for family in (P_ONLINE.EffectChartFamily(), few3)
                make_entries(b) = Base.invokelatest(P_ONLINE.online_entries, scoring_target; chains = 4, settings,
                                                    family, rows = 400, bindings = b)
                native = make_entries(nothing)
                got = score(native)
                prepared = (native.draws_prepared, native.frame_prepared)
                @test isequal(got, score(native))
                @test prepared === (native.draws_prepared, native.frame_prepared)
                @test binding_kinds(native) == (:refit, :maps)
                chart_only = Base.invokelatest(EXT_N.online_chart_bindings, t, family; rows = 400, settings)
                partial = (; chart_only.refit, chart_only.frame_rows, chart_only.sits)
                supplied = make_entries(partial)
                @test supplied.bindings === partial && isequal(got, score(supplied))
                fc_s = Base.invokelatest(EXT_N.online_frame_control, got.fit.control, native.draws_inputs.effects,
                                         native.draws_inputs.shared, native.draws_inputs.form, native.draws_inputs.data)
                R_s, _, G_s = Base.invokelatest(chart_only.frame_rows, permutedims(train), permutedims(grads),
                                                zeros(size(train, 2)), fc_s)
                @test got.scaled_fit.inverse_mass ≈ vec(std(R_s; dims = 1) ./ std(G_s; dims = 1))
            end
            # The daily update. Its Pareto smoothing is arviz_stats' to rounding, on the stored reference
            # (psis_reference.jl): with yesterday's log weights 0 and today's log density minus yesterday's the
            # reference's log ratios, and no pruning (the entry's `lw` is renormalized over the draws it keeps; the
            # Student-t case has weights below the default 1e-3 / n).
            for ref in PSIS_REFERENCE
                n = length(ref.lr)
                wr = Base.invokelatest(P_ONLINE.daily_weigh, E, zeros(d, n), zeros(n), zeros(n), ref.lr; ess_prev = 1e9,
                                       daily = P_ONLINE.DailySettings(prune = 0.0))
                @test abs(wr.khat - ref.k) <= 1e-12 && maximum(abs.(wr.lw .- ref.lw)) <= 1e-12
            end
            # A day: yesterday's posterior the toy's tempered to 0.9 (its draws the run's stored draws `Dk`, equally
            # weighted), today's the toy's own. The share is Kish's size of the smoothed weights over yesterday's,
            # yesterday's ESS times it is the carried ESS, and the carried estimate is the weighted moments.
            g = zeros(d)
            lp1 = [t.density(g, Dk[:, i]) for i in 1:N]
            lp0 = 0.9 .* lp1
            wd = Base.invokelatest(P_ONLINE.daily_weigh, E, Dk, zeros(N), lp0, lp1; ess_prev = 600.0, u = 0.25)
            wv = exp.(wd.lw)
            @test wd.khat <= 0.7 && !wd.gated && isapprox(sum(wv), 1.0; atol = 1e-12)
            @test isapprox(wd.share, (1 / sum(abs2, wv)) / N; rtol = 1e-12) && wd.ess_carried == 600.0 * wd.share
            @test wd.mean_c ≈ Dk * wv && wd.sd_c ≈ sqrt.(((Dk .- wd.mean_c) .^ 2) * wv)
            # pruning drops the weights below 1e-3 / n; systematic resampling gives the chart its rows
            @test wd.kept == count(>(0.0), wv) && all(wd.lw[wv .> 0.0] .> log(1e-3 / N) - log(1 - wd.dropped_weight) - 1e-9)
            @test sum(wd.count) == min(wd.kept, ceil(Int, 4 * E.inputs.ess_target)) && all(wd.count[wv .== 0.0] .== 0)
            # the gate: a high k-hat or too small a share count the carried draws for nothing
            @test Base.invokelatest(P_ONLINE.daily_weigh, E, Dk, zeros(N), lp0, lp1; ess_prev = 600.0,
                                    daily = P_ONLINE.DailySettings(k_gate = wd.khat - 0.01)).gated
            low = Base.invokelatest(P_ONLINE.daily_weigh, E, Dk, zeros(N), lp0, lp1;
                                    ess_prev = 0.09 * E.inputs.ess_target / wd.share)
            @test low.gated && low.ess_carried == 0.0 && !low.enough
            # enough carried ESS: no gradient today, the result is the weighted carried set
            rich = Base.invokelatest(P_ONLINE.daily_weigh, E, Dk, zeros(N), lp0, lp1; ess_prev = 2 * E.inputs.ess_target / wd.share)
            @test rich.enough
            rr = Base.invokelatest(P_ONLINE.daily_result, E, Dk, lp1, rich)
            kept_rows = findall(>(-Inf), rich.lw)
            @test rr.X == Dk[:, kept_rows] && rr.lw == rich.lw[kept_rows] && rr.lp == lp1[kept_rows] && rr.fresh == 0 &&
                  rr.ess == rich.ess_carried
            # no chart is fitted on such a day, so its rows cost nothing
            @test rr.cost == (; weighing_evaluations = N, chart_gradients = 0, sampling_gradients = 0)
            # Short of it: today's chart and starts from the weighted carried draws (their resampled rows), then the
            # stream to rule B: the fresh draws' ESS the shortfall, and their means agreeing with the carried ones. The
            # tempered day above weighs draws of the toy as if they came from its 0.9 power, so its estimate is not the
            # toy's; here the log ratios are noise independent of the position, an unbiased estimate of the toy.
            # (yesterday's ESS 60 against the target's 100: the carried draws count, short of the target)
            wn = Base.invokelatest(P_ONLINE.daily_weigh, E, Dk, zeros(N), lp1 .+ 0.3 .* randn(Xoshiro(4), N), lp1;
                                   ess_prev = 60.0, u = 0.25)
            @test E.inputs.ess_target == 100.0 && !wn.gated && !wn.enough && wn.ess_carried > 10.0 && wn.khat <= 0.7
            rows_c = findall(>(0), wn.count)
            daily_start() = Base.invokelatest(P_ONLINE.draws_start, E, Dk[:, rows_c], GDk[:, rows_c],
                                              log.(wn.count[rows_c]); log_step = log.(s.step))
            function to_end(st, carried)
                looks = Vector{Float64}[]
                while st.phase != 4
                    st, rep = Base.invokelatest(P_ONLINE.online_step, E, seeds .+ 400, st; carried)
                    isnan(rep.look_row[1]) || push!(looks, copy(rep.look_row))
                end
                st, looks
            end
            need = E.inputs.ess_target - wn.ess_carried
            # the bound for the toy's 8 coordinates at family-wise 1%: Python's statistics.NormalDist().inv_cdf(1 - 0.01 / 16)
            z_cut = Base.invokelatest(ext.online_agreement_cut, 0.01, d)
            @test d == 8 && isapprox(z_cut, 3.227218425963163; rtol = 1e-14)
            sd, looks_b = to_end(daily_start(), (; wn.ess_carried, wn.mean_c, wn.sd_c))
            last_b = last(looks_b)
            # rule B ends it at the first look where the shortfall is met and the means agree; z is NaN at looks short
            # of the shortfall, and no earlier look both met it and agreed
            @test sd.status == 0 && length(last_b) == 8 && min(last_b[4], last_b[5]) >= need && last_b[8] < z_cut
            @test all(r -> isnan(r[8]) == (min(r[4], r[5]) < need), looks_b)
            @test all(r -> !(r[8] < z_cut), looks_b[1:end-1])
            # a carried estimate the fresh draws cannot agree with (its means 10 SD off): the standard end ends the run
            _, looks_f = to_end(daily_start(), (; wn.ess_carried, mean_c = wn.mean_c .+ 10 .* wn.sd_c, wn.sd_c))
            last_f = last(looks_f)
            @test min(last_f[4], last_f[5]) >= E.inputs.ess_target && last_f[6] < E.inputs.rhat_below && last_f[8] >= z_cut
            # the day's result: the carried draws that kept weight at log(a) + lw, then the fresh draws
            rd = Base.invokelatest(P_ONLINE.daily_result, E, Dk, lp1, wn, sd)
            ess_f = min(sd.ess_bulk, sd.ess_tail)
            a = wn.ess_carried / (wn.ess_carried + ess_f)
            nk = count(>(-Inf), wn.lw)
            @test size(rd.X, 2) == nk + rd.fresh && rd.fresh == rd.fresh_wanted && rd.ess ≈ wn.ess_carried + ess_f
            # the cost by stage: the run's gradients to its end, which is the last look's mark (rule B ended it there);
            # read after the end, `online_gradient_total` would count the stream's rounds before its pool round twice
            @test rd.cost.weighing_evaluations == N && rd.cost.chart_gradients == length(rows_c) &&
                  rd.cost.sampling_gradients == ext.online_finished_gradients(sd) == last_b[3]
            @test Int(ext.online_gradient_total(sd.n_nuts, sd.n_first_step, sd.n_model_evaluations, length(sd.counted),
                                                sd.rounds)) == last_b[3] + length(sd.counted) * (1 + sd.pool_round)
            @test rd.lw[1:nk] ≈ log(a) .+ wn.lw[wn.lw .> -Inf] && all(rd.lw[nk+1:end] .≈ log(1 - a) - log(rd.fresh))
            @test isapprox(sum(exp, rd.lw), 1.0; atol = 1e-12) && all(isnan, rd.lp[nk+1:end]) &&
                  rd.lp[1:nk] == lp1[wn.lw .> -Inf] && rd.X[:, 1:nk] == Dk[:, wn.lw .> -Inf]
            # the fresh draws: every stride-th stored draw of each counted chain up to the cut, about 2 ESS_f of them
            # (`stride = max(1, chains n_cut ÷ max(2 ess_f, 1))`, on the store's draws)
            m_f, K_f = count(sd.counted), size(sd.KS, 2) ÷ 4
            stored_f = (sd.cut - 1) ÷ sd.kstride + 1
            stride_f = max(1, floor(Int, m_f * stored_f / max(2 * ess_f, 1.0)))
            picks = [(c - 1) * K_f + 1 + (q - 1) * stride_f for c in findall(sd.counted) for q in 1:((stored_f - 1) ÷ stride_f + 1)]
            @test rd.fresh == length(picks) && rd.X[:, nk+1:end] == sd.KS[:, picks]
            # a gated day: the standard end, and the result is the fresh draws alone, equally weighted; without a run's
            # state the result is refused (the carried draws are not enough)
            sg, looks_g = to_end(daily_start(), (; low.ess_carried, low.mean_c, low.sd_c))
            @test all(r -> isnan(r[8]), looks_g) && min(last(looks_g)[4], last(looks_g)[5]) >= E.inputs.ess_target
            @test_throws ArgumentError Base.invokelatest(P_ONLINE.daily_result, E, Dk, lp1, low)
            rg = Base.invokelatest(P_ONLINE.daily_result, E, Dk, lp1, low, sg)
            @test rg.fresh == size(rg.X, 2) && allequal(rg.lw) && isapprox(sum(exp, rg.lw), 1.0; atol = 1e-12) &&
                  rg.ess == min(sg.ess_bulk, sg.ess_tail)
        end
    end

    @testset "runtime data port and online_rkppl_model" begin
        compiler = something(Sys.which("clang++-21"), Sys.which("c++"), Some(nothing))
        if Base.find_package("ReactiveKernelMethods") === nothing || compiler === nothing
            @test_skip "needs ReactiveKernelMethods and a C++17 compiler"
        else
            @eval using ReactiveKernelMethods
            # Parameterized hierarchical toy model reading (y, s, c) from runtime `data::NamedTuple`
            @eval ReactiveKernels.@traceable function _test_dt_vg(x, data)
                y, s, c = data.y, data.s, data.c
                J = length(y)
                mu, lt = x[1], x[2]
                it2 = exp(-2 * lt)
                lp = -0.5 * (mu / 5)^2 - 0.5 * lt^2
                g = zeros(length(x))
                g[1] = -mu / 25
                g[2] = -lt
                for j in 1:J
                    t = x[j + 2]
                    m = mu + c[j] * lt
                    r = t - m
                    v = s[j]^2
                    lp = lp - 0.5 * r^2 * it2 - lt - 0.5 * (y[j] - t)^2 / v
                    g[j + 2] = -r * it2 + (y[j] - t) / v
                    g[1] = g[1] + r * it2
                    g[2] = g[2] + (r^2 * it2 - 1) + r * it2 * c[j]
                end
                (lp, g)
            end
            @eval ReactiveKernels.@traceable function _test_dt_prior(q, data)
                c = data.c
                J = length(c)
                mu, ls = zeros(J), zeros(J)
                for j in 1:J
                    mu[j] = q[1] + c[j] * q[2]
                    ls[j] = q[2]
                end
                (mu, ls, 0.0)
            end
            @eval ReactiveKernels.@traceable function _test_dt_pull(q, cmu, cls, clambda, data)
                c = data.c
                g = zeros(length(q))
                s1, s2 = 0.0, 0.0
                for j in 1:length(c)
                    s1 = s1 + cmu[j]
                    s2 = s2 + c[j] * cmu[j] + cls[j]
                end
                g[1] = s1
                g[2] = s2
                g
            end
            @eval ReactiveKernels.@traceable function _test_dt_prior_rows(X, data)
                c = data.c
                N, J = size(X, 1), length(c)
                MU, LS, LAM = zeros(N, J), zeros(N, J), zeros(N)
                for b in 1:N
                    for j in 1:J
                        MU[b, j] = X[b, 1] + c[j] * X[b, 2]
                        LS[b, j] = X[b, 2]
                    end
                end
                (MU, LS, LAM)
            end
            @eval ReactiveKernels.@traceable function _test_dt_pull_rows(X, CMU, CLS, CL, data)
                c = data.c
                N, d = size(X)
                G = zeros(N, d)
                for b in 1:N
                    s1, s2 = 0.0, 0.0
                    for j in 1:length(c)
                        s1 = s1 + CMU[b, j]
                        s2 = s2 + c[j] * CMU[b, j] + CLS[b, j]
                    end
                    G[b, 1] = s1
                    G[b, 2] = s2
                end
                G
            end
            @eval ReactiveKernels.@kernel _test_dt_dens_k(x, data) = begin
                res = _test_dt_vg(x, data); lp = res[1]; gx = res[2]
            end
            @eval ReactiveKernels.@kernel _test_dt_prior_k(q, data) = begin
                res = _test_dt_prior(q, data); mu = res[1]; ls = res[2]; lambda = res[3]
            end
            @eval ReactiveKernels.@kernel _test_dt_pull_k(q, cmu, cls, clambda, data) = begin
                out = _test_dt_pull(q, cmu, cls, clambda, data)
            end
            @eval ReactiveKernels.@kernel _test_dt_prr_k(X, data) = begin
                res = _test_dt_prior_rows(X, data); MU = res[1]; LS = res[2]; LAM = res[3]
            end
            @eval ReactiveKernels.@kernel _test_dt_pbr_k(X, CMU, CLS, CL, data) = begin
                OUT = _test_dt_pull_rows(X, CMU, CLS, CL, data)
            end

            Base.invokelatest() do
                rel(a, b) = (a = Float64.(collect(a)); b = Float64.(collect(b));
                             maximum(ifelse.(isequal.(a, b), 0.0, abs.(a .- b) ./ max.(abs.(a), abs.(b), 1.0)); init = 0.0))
                sizes_of(nt) = map(v -> v isa AbstractArray ? size(v) : (), nt)
                make_model(y, s, c) = (; names = ["mu"; "log_tau"; ["theta[$j]" for j in eachindex(y)]],
                                         effects = collect(3:(length(y) + 2)), form = ones(length(y)), data = (; y, s, c),
                                         density = ReactiveKernelMethods.PureKernel(_test_dt_dens_k; have = (:x, :data), want = (:lp, :gx)),
                                         prior = ReactiveKernelMethods.PureKernel(_test_dt_prior_k; have = (:q, :data), want = (:mu, :ls, :lambda)),
                                         pullback = ReactiveKernelMethods.PureKernel(_test_dt_pull_k; have = (:q, :cmu, :cls, :clambda, :data), want = :out),
                                         prior_rows = ReactiveKernelMethods.PureKernel(_test_dt_prr_k; have = (:X, :data), want = (:MU, :LS, :LAM)),
                                         pullback_rows = ReactiveKernelMethods.PureKernel(_test_dt_pbr_k; have = (:X, :CMU, :CLS, :CL, :data), want = :OUT))
                make_target(y, s, c) = begin
                    dat = (; y, s, c)
                    P_ONLINE.Target(["mu"; "log_tau"; ["theta[$j]" for j in eachindex(y)]], collect(3:(length(y) + 2)),
                                    ones(length(y)),
                                    (g, x) -> ((lp, gx) = _test_dt_vg(x, dat); g .= gx; lp),
                                    (mu, ls, q) -> ((m, l, lam) = _test_dt_prior(q, dat); mu .= m; ls .= l; lam),
                                    (g, q, cmu, cls, cl) -> (g .= _test_dt_pull(q, cmu, cls, cl, dat); g))
                end

                y5a, s5a, c5a = [1.0, -2.0, 0.5, 3.0, 0.0], [1.0, 2.0, 0.5, 1.5, 3.0], [0.2, -1.0, 0.0, 0.7, 1.3]
                y5b, s5b, c5b = [-3.5, 4.0, -1.2, 0.8, 2.5], [0.7, 1.3, 2.2, 0.9, 1.1], [-0.8, 0.5, 1.1, -0.3, 0.4]
                y7, s7, c7 = [2.0, -1.5, 0.3, 4.1, -0.7, 1.8, -2.3], [1.2, 0.8, 1.5, 2.1, 0.6, 1.4, 1.9], [0.4, -0.7, 0.9, -0.2, 0.6, -1.1, 0.3]
                settings = P_ONLINE.OnlineSettings(chains = 4, cap = 60, window = 200)

                # Emit-only build via online_entries(model; prepare = false), omitting model.target (auto-derived)
                E5 = P_ONLINE.online_entries(make_model(y5a, s5a, c5a); chains = 4, settings, prepare = false)
                E7 = P_ONLINE.online_entries(make_model(y7, s7, c7); chains = 4, settings, prepare = false)
                @test E5.start_prepared === nothing && E5.carried_prepared === nothing && E5.step_prepared === nothing
                @test_throws ArgumentError P_ONLINE.online_start(E5, zeros(7, 4))
                @test_throws ArgumentError P_ONLINE.carried_start(E5, zeros(7, 4), zeros(length(E5.state0.control)))
                @test_throws ArgumentError P_ONLINE.online_step(E5, Int64[1, 2, 3, 4], E5.state0)

                # Byte-identical C++ across J=5 (d=7) and J=7 (d=9) for online_start & carried_start
                st5 = string(ReactiveKernelMethods.cpp_source(E5.start; bindings = (; vg_model = E5.bindings.vg_model)))
                st7 = string(ReactiveKernelMethods.cpp_source(E7.start; bindings = (; vg_model = E7.bindings.vg_model)))
                @test st5 == st7
                ca5 = string(ReactiveKernelMethods.cpp_source(E5.carried;
                    bindings = (; vg_model = E5.bindings.vg_model, frame_rows = E5.bindings.frame_rows, sits = E5.bindings.sits)))
                ca7 = string(ReactiveKernelMethods.cpp_source(E7.carried;
                    bindings = (; vg_model = E7.bindings.vg_model, frame_rows = E7.bindings.frame_rows, sits = E7.bindings.sits)))
                @test ca5 == ca7

                # ONE compiled C++ binary serving 3 datasets across J=5 (A & B) and J=7 (C), cold and carried
                # A failed @test continues execution. Never pass J=7 buffers to a size-specific J=5 binary.
                st5 == st7 && ca5 == ca7 || error("start or carried start generated size-specific C++")
                with_compiled(st5) do f_st
                    with_compiled(ca5) do f_ca
                        st_s, ca_s = abi_structs(st5), abi_structs(ca5)
                        fs = Dict{String,Vector{Float64}}()
                        for (lbl, y_, s_, c_, E_ref) in (("5a", y5a, s5a, c5a, E5),
                                                         ("5b", y5b, s5b, c5b, E5),
                                                         ("7", y7, s7, c7, E7))
                            t_ = make_target(y_, s_, c_)
                            d_, J_, p_ = P_ONLINE.dimension(t_), length(t_.effects), length(t_.shared)
                            x0 = randn(Xoshiro(17), d_, 4)
                            ds_in = P_ONLINE.online_entry_inputs(t_, settings; data = (; y = y_, s = s_, c = c_))
                            sz = sizes_of(merge(E_ref.state0, E_ref.reports0))
                            got = abi_call(f_st, st_s, merge(E5.start_inputs, ds_in.start, (; X0 = x0)), sz)
                            for c_idx in 1:4
                                fv, gv = P_ONLINE.frame_value_and_gradient(t_, zeros(length(E_ref.state0.control)), x0[:, c_idx])[1:2]
                                @test rel(got[:LP][c_idx], fv) < 1e-12
                                @test rel(got[:GX][:, c_idx], gv) < 1e-12
                            end
                            fs[lbl] = copy(got[:LP])
                            # Carried start with valid chart enters phase = 2; zero control falls back to phase = 0
                            ch = some_chart(Xoshiro(19), J_, p_)
                            ctrl_ok = [1.0; P_ONLINE.chart_vector(ch)]
                            ls_in = fill(-1.5, 4)
                            saved = (; saved_mass = collect(1.0:d_), saved_valid = fill(true, d_))
                            got_c = abi_call(f_ca, ca_s, merge(E5.carried_inputs, ds_in.carried, saved,
                                                               (; X0 = x0, control = ctrl_ok, log_step = ls_in)), sz)
                            @test got_c[:inverse_mass] == saved.saved_mass && got_c[:metric_applied] == d_
                            @test got_c[:phase] == 2 && got_c[:learned] && got_c[:learning] == 1.0 && got_c[:control] == ctrl_ok
                            for c_idx in 1:4
                                fv, gv = P_ONLINE.frame_value_and_gradient(t_, ctrl_ok, got_c[:R][:, c_idx])[1:2]
                                @test rel(got_c[:F][c_idx], fv) < 1e-11
                                @test rel(got_c[:G][:, c_idx], gv) < 1e-10
                            end
                            # A zero flag or a chart of the other size must fall back to today's cold start.
                            other = some_chart(Xoshiro(19), J_ == 5 ? 7 : 5, p_)
                            for control in (zeros(length(ctrl_ok)), [1.0; P_ONLINE.chart_vector(other)])
                                got_fb = abi_call(f_ca, ca_s, merge(E5.carried_inputs, ds_in.carried, saved,
                                                                   (; X0 = x0, control, log_step = ls_in)), sz)
                                @test got_fb[:control] == got[:control] && got_fb[:next_control] == got[:next_control]
                                @test rel(got_fb[:inverse_mass], got[:inverse_mass]) < 1e-12 && got_fb[:metric_applied] == 0
                                @test got_fb[:phase] == 0 && !got_fb[:learned] && rel(got_fb[:LP], got[:LP]) < 1e-13
                            end
                        end
                        @test rel(fs["5a"], fs["5b"]) > 0.1
                    end
                end
                # The frame entry (`frame_draws`): one compiled module maps draws and gradients into a chart's frame
                # for J = 5 and J = 7. The frame density maps the positions back, and gives the gradients there for a
                # density that is linear with the draw's gradient; a chart that does not sit leaves `holds` false, `R` and `G` NaN.
                frame_bindings(E) = (; frame_rows = E.bindings.frame_rows, sits = E.bindings.sits)
                fr5 = string(ReactiveKernelMethods.cpp_source(E5.frame; bindings = frame_bindings(E5)))
                fr7 = string(ReactiveKernelMethods.cpp_source(E7.frame; bindings = frame_bindings(E7)))
                @test fr5 == fr7
                fr5 == fr7 || error("frame generated size-specific C++")
                with_compiled(fr5) do f_fr
                    fr_s = abi_structs(fr5)
                    for (y_, s_, c_) in ((y5a, s5a, c5a), (y7, s7, c7))
                        t_ = make_target(y_, s_, c_)
                        d_, J_, p_ = P_ONLINE.dimension(t_), length(t_.effects), length(t_.shared)
                        ds_in = P_ONLINE.online_entry_inputs(t_, settings; data = (; y = y_, s = s_, c = c_))
                        ch = some_chart(Xoshiro(19), J_, p_)
                        ctl = [1.0; P_ONLINE.chart_vector(ch)]
                        D_ = 0.5 .* randn(Xoshiro(23), d_, E5.rows)
                        GD_ = 0.5 .* randn(Xoshiro(29), d_, E5.rows)
                        ins = (; D = D_, GD = GD_, control = ctl, ds_in.start.effects, ds_in.start.shared,
                               ds_in.start.form, ds_in.start.data)
                        sz_fr = (; R = (d_, E5.rows), G = (d_, E5.rows), holds = ())
                        got = abi_call(f_fr, fr_s, ins, sz_fr)
                        back_D, want_G = through_frame(t_, ch, got[:R], GD_)
                        @test got[:holds] && rel(back_D, D_) < 1e-12 && rel(got[:G], want_G) < 1e-11
                        bad = copy(ctl)
                        bad[end] = 0.0
                        got_bad = abi_call(f_fr, fr_s, merge(ins, (; control = bad)), sz_fr)
                        @test !got_bad[:holds] && all(isnan, got_bad[:R]) && all(isnan, got_bad[:G])
                    end
                end

                # Legacy data-free model auto-adaptation when data === NamedTuple() and refusal when data is non-empty
                @eval ReactiveKernels.@kernel _test_leg_dens(x) = begin; res = toyc_vg(x); lp = res[1]; gx = res[2]; end
                @eval ReactiveKernels.@kernel _test_leg_pr(q) = begin; res = toyc_prior_f(q); mu = res[1]; ls = res[2]; lambda = 0.0; end
                @eval ReactiveKernels.@kernel _test_leg_pb(q, cmu, cls, clambda) = begin; out = toyc_pull(q, cmu, cls); end
                @eval ReactiveKernels.@kernel _test_leg_prr(X) = begin; res = toyc_prior_rows_f(X); MU = res[1]; LS = res[2]; LAM = res[3]; end
                @eval ReactiveKernels.@kernel _test_leg_pbr(X, CMU, CLS, CL) = begin; OUT = toyc_pull_rows(X, CMU, CLS); end
                legacy = Base.invokelatest() do
                    (; density = ReactiveKernelMethods.PureKernel(_test_leg_dens; have = (:x,), want = (:lp, :gx)),
                       prior = ReactiveKernelMethods.PureKernel(_test_leg_pr; have = (:q,), want = (:mu, :ls, :lambda)),
                       pullback = ReactiveKernelMethods.PureKernel(_test_leg_pb; have = (:q, :cmu, :cls, :clambda), want = :out),
                       prior_rows = ReactiveKernelMethods.PureKernel(_test_leg_prr; have = (:X,), want = (:MU, :LS, :LAM)),
                       pullback_rows = ReactiveKernelMethods.PureKernel(_test_leg_pbr; have = (:X, :CMU, :CLS, :CL), want = :OUT))
                end
                t_leg = toyc_target(5)
                @test_throws ArgumentError P_ONLINE.online_closed_bindings(t_leg, legacy; chains = 4, settings, data = (; y = [1.0]))
                cl_leg = P_ONLINE.online_closed_bindings(t_leg, legacy; chains = 4, settings)
                E_leg = P_ONLINE.online_entries(t_leg; chains = 4, settings, bindings = cl_leg, prepare = false)
                leg_st = string(ReactiveKernelMethods.cpp_source(E_leg.start; bindings = (; vg_model = cl_leg.vg_model)))
                @test !isempty(leg_st)

                # online_rkppl_model + online_rkppl_data via public RKPPL 0.1.380 entry_data / entry_kernel
                toy_rkppl = @rkppl begin
                    mu ~ Normal(0.0, 5.0)
                    log_tau ~ Normal(0.0, 1.0)
                    theta[1:n] .~ Normal(mu, exp(log_tau))
                    y .~ Poisson.(exp.(theta))
                end
                # observations bound with `|` (a StructuralPlan): a keyword `y` would only fix y, leaving the model
                # without its likelihood
                p5 = toy_rkppl(; n = 5) | (; y = [1, 2, 3, 4, 5]); b5 = build_kernel(p5)
                p7 = toy_rkppl(; n = 7) | (; y = [3, 0, 7, 1, 2, 5, 4]); b7 = build_kernel(p7)
                cells_r = (theta = (location = :mu, log_scale = :log_tau, target = 1.0),)
                mr5 = P_ONLINE.online_rkppl_model(b5, p5; cells = cells_r)
                mr7 = P_ONLINE.online_rkppl_model(b7, p7; cells = cells_r)
                # It also binds a BoundModel itself: keyword data alone, so no observations. Its likelihood is a law on a
                # computed value, without which ReactiveKernelsPPL 0.2.20 and later give the model no coordinates.
                toy_factor = @rkppl begin
                    mu ~ Normal(0.0, 5.0)
                    log_tau ~ Normal(0.0, 1.0)
                    theta[1:n] .~ Normal(mu, exp(log_tau))
                    r = theta .- y
                    r .~ Normal(0.0, 1.0)
                end
                bmk = toy_factor(; n = 5, y = [1.0, 2.0, 3.0, 4.0, 5.0])
                @test !(bmk isa ReactiveKernelsPPL.StructuralPlan)
                @test P_ONLINE.online_rkppl_model(build_kernel(bind_data(bmk)), bmk; cells = cells_r).data_names == (:n, :y)
                @test P_ONLINE.online_rkppl_data(mr5, p7) == mr7.data
                @test P_ONLINE.online_rkppl_data(p5) == mr5.data
                @test mr5.data_names == (:n, :y) && mr5.derived_names == (:_ppl_lnorm_y_resp,)
                for (role, types5, types7) in (
                        (:density, (; x = Vector{Float64}, data = typeof(mr5.data)), (; x = Vector{Float64}, data = typeof(mr7.data))),
                        (:prior, (; q = Vector{Float64}, data = typeof(mr5.data)), (; q = Vector{Float64}, data = typeof(mr7.data))),
                        (:pullback, (; q = Vector{Float64}, cmu = Vector{Float64}, cls = Vector{Float64}, clambda = Float64, data = typeof(mr5.data)),
                                    (; q = Vector{Float64}, cmu = Vector{Float64}, cls = Vector{Float64}, clambda = Float64, data = typeof(mr7.data))),
                        (:prior_rows, (; X = Matrix{Float64}, data = typeof(mr5.data)), (; X = Matrix{Float64}, data = typeof(mr7.data))),
                        (:pullback_rows, (; X = Matrix{Float64}, CMU = Matrix{Float64}, CLS = Matrix{Float64}, CL = Vector{Float64}, data = typeof(mr5.data)),
                                         (; X = Matrix{Float64}, CMU = Matrix{Float64}, CLS = Matrix{Float64}, CL = Vector{Float64}, data = typeof(mr7.data))))
                    e5_ = ReactiveKernels.cpp_entry(getproperty(mr5, role).spec; types = types5, name = role)
                    e7_ = ReactiveKernels.cpp_entry(getproperty(mr7, role).spec; types = types7, name = role)
                    @test e5_.source == e7_.source
                end
                Er5 = P_ONLINE.online_entries(mr5; chains = 4, settings, prepare = false)
                Er7 = P_ONLINE.online_entries(mr7; chains = 4, settings, prepare = false)
                @test string(ReactiveKernelMethods.cpp_source(Er5.start; bindings = (; vg_model = Er5.bindings.vg_model))) ==
                      string(ReactiveKernelMethods.cpp_source(Er7.start; bindings = (; vg_model = Er7.bindings.vg_model)))
                @test string(ReactiveKernelMethods.cpp_source(Er5.carried;
                          bindings = (; vg_model = Er5.bindings.vg_model, frame_rows = Er5.bindings.frame_rows, sits = Er5.bindings.sits))) ==
                      string(ReactiveKernelMethods.cpp_source(Er7.carried;
                          bindings = (; vg_model = Er7.bindings.vg_model, frame_rows = Er7.bindings.frame_rows, sits = Er7.bindings.sits)))

                # Natively prepared entries take another dataset's runtime data, also one of other array lengths,
                # without a new preparation (ReactiveKernelMethods 0.1.55's declared run-fixed `data`). Entries
                # prepared on dataset A run B's data (`z` of 8 values, A's of 3; the
                # same parameters) as entries prepared on B do, bitwise. The control: A's and B's log densities differ,
                # and each is the hand-written one.
                toy_z = @rkppl begin
                    mu ~ Normal(0.0, 5.0)
                    log_tau ~ Normal(0.0, 1.0)
                    theta[1:n] .~ Normal(mu, exp(log_tau))
                    y .~ Poisson.(exp.(theta))
                    z .~ Normal(mu, 1.0)
                end
                yA, zA = [1, 2, 3, 4, 5], [0.3, -0.2, 1.1]
                yB, zB = [3, 0, 7, 1, 2], [0.5, 0.1, -0.4, 2.0, 0.9, -1.3, 0.2, 0.7]
                pA = toy_z(; n = 5) | (; y = yA, z = zA)
                pB = toy_z(; n = 5) | (; y = yB, z = zB)
                mA = P_ONLINE.online_rkppl_model(build_kernel(pA), pA; cells = cells_r)
                mB = P_ONLINE.online_rkppl_model(build_kernel(pB), pB; cells = cells_r)
                dataB = P_ONLINE.online_rkppl_data(mA, pB)
                @test typeof(dataB) == typeof(mA.data) && dataB == mB.data && length(dataB.z) != length(mA.data.z)
                lfact(k) = sum(log, 1:k; init = 0.0)
                lnormal(v, m, s) = -0.5 * ((v - m) / s)^2 - log(s) - 0.5 * log(2pi)
                hand(x, y, z) = lnormal(x[1], 0, 5) + lnormal(x[2], 0, 1) + sum(lnormal.(x[3:7], x[1], exp(x[2]))) +
                                sum(y .* x[3:7] .- exp.(x[3:7]) .- lfact.(y)) + sum(lnormal.(z, x[1], 1.0))
                X0r = 0.3 .* randn(Xoshiro(7), length(mA.names), 4)
                handA = [hand(X0r[:, c], yA, zA) for c in 1:4]
                handB = [hand(X0r[:, c], yB, zB) for c in 1:4]
                # online_rkppl_model defines the model's functions at run time (ext/online_rkppl.jl), which code
                # compiled before them, such as this testset's, cannot call: the entries run in the latest world.
                Base.invokelatest() do
                    rset = P_ONLINE.OnlineSettings(chains = 4, cap = 60, window = 200)
                    EA = P_ONLINE.online_entries(mA; chains = 4, settings = rset)
                    EB = P_ONLINE.online_entries(mB; chains = 4, settings = rset)
                    same(a, b) = all(k -> isequal(a[k], b[k]), keys(a))
                    function run_on(E, data)
                        s = P_ONLINE.online_start(E, X0r; data)
                        states, reports = Any[s], Any[]
                        for _ in 1:40
                            s, r = P_ONLINE.online_step(E, Int64[11, 12, 13, 14], s; data)
                            push!(states, s); push!(reports, r)
                            r.finished && break
                        end
                        states, reports
                    end
                    sameruns(a, b) = length(a[1]) == length(b[1]) && all(i -> same(a[1][i], b[1][i]), eachindex(a[1])) &&
                                     all(i -> same(a[2][i], b[2][i]), eachindex(a[2]))
                    runAA = run_on(EA, mA.data)
                    runAB = run_on(EA, dataB)
                    runBB = run_on(EB, mB.data)
                    @test runAA[1][1].LP ≈ handA && runAB[1][1].LP ≈ handB && !isapprox(handA, handB)
                    @test length(runAB[1]) > 2 && sameruns(runAB, runBB)
                    @test sameruns(run_on(EA, mA.data), runAA)      # A's data again after B's: as before
                    last_B = runBB[1][end]
                    control_B, log_step_B = last_B.next_control, log.(last_B.step)
                    @test same(P_ONLINE.carried_start(EA, X0r, control_B, log_step_B; data = dataB),
                               P_ONLINE.carried_start(EB, X0r, control_B, log_step_B))
                    D = hcat((s.X for s in runBB[1][2:end])...)[:, 1:min(end, 64)]
                    GD = hcat((s.GX for s in runBB[1][2:end])...)[:, 1:size(D, 2)]
                    @test same(P_ONLINE.draws_chart(EA, D, GD; data = dataB), P_ONLINE.draws_chart(EB, D, GD))
                    @test same(P_ONLINE.draws_chart(EA, D, GD; data = dataB, metric = :diagonal),
                               P_ONLINE.draws_chart(EB, D, GD; metric = :diagonal))
                    fA = P_ONLINE.frame_draws(EA, control_B, D; data = dataB)
                    @test fA.holds && same(fA, P_ONLINE.frame_draws(EB, control_B, D))
                    fgA = P_ONLINE.frame_draws(EA, control_B, D, GD; data = dataB)
                    @test fgA.holds && same(fgA, P_ONLINE.frame_draws(EB, control_B, D, GD)) &&
                          fgA.loss == P_ONLINE.frame_loss(fgA.R, fgA.G)
                    # the first stage's entries, with the model's density as a black box (as a host binds it)
                    EXT_RD = Base.get_extension(P_ONLINE, :PreWarmupHMCReactiveKernelMethodsExt)
                    dens = ReactiveKernels.prepare(mA.density.spec)
                    dens_fn(x, data) = ((lp, gx) = dens(collect(Float64, x), data); (Float64(lp), collect(Float64, gx)))
                    dr = length(mA.names)
                    FA = EXT_RD.first_stage_entries(dr, 4, mA.shared, dens_fn; max_steps = 50, states = 256, pool = 4,
                                                    data = mA.data)
                    FB = EXT_RD.first_stage_entries(dr, 4, mB.shared, dens_fn; max_steps = 50, states = 256, pool = 4,
                                                    data = mB.data)
                    fAA = EXT_RD.first_stage_run(FA, X0r)
                    fAB = EXT_RD.first_stage_run(FA, X0r; data = dataB)
                    fBB = EXT_RD.first_stage_run(FB, X0r)
                    @test isequal(fAB.x, fBB.x) && isequal(fAB.gradients, fBB.gradients) && same(fAB.state, fBB.state)
                    @test isequal(EXT_RD.first_stage_run(FA, X0r).x, fAA.x) && !isequal(fAA.x, fAB.x)
                    # The group entries take another dataset's data the same way: groups prepared on A run
                    # B's data, the grouping changing at every barrier, to the state `step` prepared on B ends in.
                    EAg = P_ONLINE.online_entries(mA; chains = 4, settings = rset, groups = true)
                    seeds_r = Int64[11, 12, 13, 14]
                    function step_to_end(E, data)
                        s, r, n = P_ONLINE.online_start(E, X0r; data), nothing, 0
                        while (r === nothing || !r.finished) && n < 5000
                            s, r = P_ONLINE.online_step(E, seeds_r, s; data)
                            n += 1
                        end
                        s, r
                    end
                    groupings_r = ([1:4], [1:2, 3:4], [[1], [2], [3], [4]], [[1, 3], [2, 4]])
                    function groups_to_end(E, data)
                        record, rep = P_ONLINE.online_coordinate(E, seeds_r, P_ONLINE.online_start(E, X0r; data); data)
                        n = 0
                        while !rep.finished && n < 5000
                            n += 1
                            groups = groupings_r[mod1(n, length(groupings_r))]
                            parts = [P_ONLINE.online_group(E, seeds_r, record, g; data) for g in groups]
                            record = P_ONLINE.online_join(E, record, parts, groups)
                            record, rep = P_ONLINE.online_coordinate(E, seeds_r, record; data)
                        end
                        record, rep, n
                    end
                    sB, rB = step_to_end(EB, mB.data)
                    gAB, rAB, nAB = groups_to_end(EAg, dataB)
                    gAA, rAA, _ = groups_to_end(EAg, mA.data)
                    @test rB.finished && rAB.finished && nAB > length(groupings_r)
                    # the browser module of the entries (`online_wasm_sources`), without emitting the large ones: its
                    # inputs and an entry's outputs give every input of every entry
                    module_entries, module_inputs = EXT_RD.online_module_entries(EAg), EXT_RD.online_module_inputs(EAg)
                    @test first.(module_entries) == [:online_start, :carried_start, :online_step, :online_inputs,
                                                     :online_group, :online_coordinate]
                    given = (:X0, :seeds, :data, keys(module_inputs)..., keys(module_inputs.group0)...,
                             EXT_RD.ONLINE_STATE..., EXT_RD.ONLINE_REPORTS...)
                    @test all(((name, entry, bindings),) -> issubset(keys(entry.inputs), given), module_entries)
                    @test keys(module_inputs.group0) == keys(EXT_RD.GROUP_OUT_SIZES) == EXT_RD.GROUP_OUT
                    out_5 = EXT_RD.online_group_out_exemplar(5, 2, 7, 3)
                    @test size(out_5.g_X) == (5, 6) && size(out_5.r_acc) == (6,) && size(out_5.ran) == (2,)
                    @test eltype(out_5.g_div) == Bool && eltype(out_5.r_n) == Int && eltype(out_5.g_F) == Float64
                    module_meta = EXT_RD.online_module_meta(EAg)
                    @test module_meta.coordinates == mA.names && module_meta.bulk == rset.bulk
                    @test module_meta.control.length == length(gAA.control) && module_meta.trace.length == length(rAA.trace)
                    mktempdir() do dir
                        inputs_entry = ReactiveKernels.cpp_entry(ReactiveKernelMethods.resolved_kernel(EAg.entry_inputs;
                            bindings = EAg.entry_inputs_bindings); want = :result, name = :online_inputs)
                        ReactiveKernelMethods.wasm_sources(dir, [inputs_entry]; inputs = module_inputs, meta = module_meta)
                        page = read(joinpath(dir, "meta.mjs"), String)
                        @test all(k -> occursin(k, page), ("chart_family", "control", "trace", "per_chain", "g_div"))
                    end
                    @test all(k -> isequal(gAB[k], sB[k]), EXT_RD.ONLINE_STATE)
                    @test rAA.finished && !isequal(gAA.X, gAB.X)
                end

                # The entry that gives a dataset's inputs from its runtime data (ext/online_inputs.jl). Its sizes are
                # those of src/online/stepsize.jl and its families' rules their native controls.
                EXT_IN = Base.get_extension(P_ONLINE, :PreWarmupHMCReactiveKernelMethodsExt)
                for d in (1, 2, 7, 9, 52, 56, 1000)
                    @test EXT_IN.online_sized(d, 10.0) == (P_ONLINE.arrival_band(d), 10.0 * sqrt(d / 2), log(8.0 * d^-0.25))
                end
                few = P_ONLINE.FewChartFamily(3)
                for (J, p) in ((5, 2), (2, 4), (45, 7), (45, 11), (3, 0))
                    tl = EXT_IN.layout_only_target((; names = ["x$i" for i in 1:(J + p)], effects = collect((p + 1):(p + J)),
                                                     form = ones(J)))
                    @test EXT_IN.online_default_control(tl, P_ONLINE.EffectChartFamily()) ==
                          vcat(0.0, P_ONLINE.chart_vector(P_ONLINE.Chart(tl)))
                    # the first chart's rows: the regressors an effect's fit has besides the shared
                    # values' slopes, which the fit shrinks until the rows support them (`online_support`)
                    @test EXT_IN.online_min_rows(tl, P_ONLINE.EffectChartFamily()) == 32
                    K = min(3, J)
                    packed = EXT_IN.few_control_pack(zeros(EXT_IN.few_control_length(J, K, p)), zeros(J), zeros(J, K), zeros(J),
                                                     zeros(J, p), zeros(p), Matrix{Float64}(I, p, p))
                    @test EXT_IN.online_default_control(tl, few) == [0.0; packed[2:end]]
                    @test EXT_IN.online_min_rows(tl, few) == 2 * (1 + K)
                end
                # a page's layout of a control names the numbers where the chart's packing puts them: with and without
                # centre features, and past the shared values up to which slopes and factor are dense
                parts_of(family, control, J, p) = ReactiveKernelMethods.unpack_layout(ReactiveKernelMethods.packed_layout(
                    EXT_IN.online_control_parts(family, control, J, p)), control)
                layout_rng = Xoshiro(81)
                for (J, p) in ((5, 2), (2, 4), (3, 0), (6, P_ONLINE.DENSE_SHARED_LIMIT + 1)), F in (0, 2)
                    K = min(3, J)
                    numbers(n...) = randn(layout_rng, n...)
                    packed_parts = (; dl = numbers(J), UF = numbers(J, K), e = numbers(J),
                                    B = numbers(EXT_IN.few_slope_rows(J, p), EXT_IN.few_predictors(J, p)), m = numbers(p),
                                    Lp = numbers(p, EXT_IN.few_factor_columns(p)), DF = numbers(J, F))
                    named = parts_of(few, EXT_IN.few_control_pack_features(
                        zeros(EXT_IN.few_control_length(J, K, p, F)), packed_parts...), J, p)
                    @test named.flag == 1 && all(k -> named[k] == packed_parts[k], keys(packed_parts))
                    @test F == 0 || named.feature_count == F
                end
                effects_chart = some_chart(layout_rng, 5, 3)
                named_effects = parts_of(P_ONLINE.EffectChartFamily(), [1.0; P_ONLINE.chart_vector(effects_chart)], 5, 3)
                @test all(k -> named_effects[k] == getfield(effects_chart, k), (:d, :beta, :rho, :m, :L))
                own(m, family = P_ONLINE.EffectChartFamily()) =
                    P_ONLINE.online_entry_inputs(EXT_IN.layout_only_target(m), settings; data = m.data, family)
                @test mr5.layout !== nothing && mr7.layout !== nothing
                @test isequal(P_ONLINE.online_entry_inputs(mr5, settings; data = mr7.data), own(mr7))
                @test isequal(P_ONLINE.online_entry_inputs(Er5; data = mr7.data), own(mr7))
                # an array before the cell whose length is data: the cell's coordinates move with it
                moving_r = @rkppl begin
                    alpha[1:m] .~ Normal(0.0, 1.0)
                    mu ~ Normal(0.0, 5.0)
                    log_tau ~ Normal(0.0, 1.0)
                    theta[1:n] .~ Normal(mu, exp(log_tau))
                    y .~ Poisson.(exp.(theta .+ sum(alpha)))
                end
                pmA = moving_r(; m = 2, n = 4) | (; y = [1, 2, 3, 4])
                pmB = moving_r(; m = 0, n = 6) | (; y = [3, 0, 7, 1, 2, 5])
                mmA = P_ONLINE.online_rkppl_model(build_kernel(pmA), pmA; cells = cells_r)
                mmB = P_ONLINE.online_rkppl_model(build_kernel(pmB), pmB; cells = cells_r)
                @test mmA.effects == 5:8 && mmB.effects == 3:8
                for family in (P_ONLINE.EffectChartFamily(), few)
                    @test isequal(P_ONLINE.online_entry_inputs(mmA, settings; data = mmB.data, family), own(mmB, family))
                end
                # A coupled cell (`coupled = true`: data that hold its effects only in combination) makes the
                # few-directions chart the record's default family, in its inputs
                # and its entries; a record without `coupled` (made by hand) has no coupled cell.
                few8 = P_ONLINE.FewChartFamily(8)
                cells_c = (theta = (location = :mu, log_scale = :log_tau, target = 1.0, coupled = true),)
                mc5 = P_ONLINE.online_rkppl_model(b5, p5; cells = cells_c)
                @test mc5.coupled == trues(5) && mr5.coupled == falses(5) && mc5.effects == mr5.effects
                @test P_ONLINE.default_family(mc5) == few8 && P_ONLINE.default_family(mr5) == P_ONLINE.EffectChartFamily()
                @test P_ONLINE.default_family((; mr5.names, mr5.effects, mr5.form)) == P_ONLINE.EffectChartFamily()
                @test isequal(P_ONLINE.online_entry_inputs(mc5, settings), own(mc5, few8))
                @test !isequal(P_ONLINE.online_entry_inputs(mc5, settings), own(mc5))
                Ec5 = P_ONLINE.online_entries(mc5; chains = 4, settings, prepare = false)
                @test Ec5.inputs.default_control == EXT_IN.online_default_control(EXT_IN.layout_only_target(mc5), few8)
                # and its default settings aim at the target acceptance 0.95 (the few-directions chart's steps diverge
                # in a GP's tail at 0.8: EpiNow2, `default_settings`); a `target` given wins, other settings pass
                @test P_ONLINE.default_settings(mc5; chains = 4).target == 0.95
                @test P_ONLINE.default_settings(mr5; chains = 4).target == P_ONLINE.ONLINE_TARGET == 0.8
                @test P_ONLINE.default_settings((; mr5.names, mr5.effects, mr5.form); chains = 4).target == 0.8
                @test P_ONLINE.default_settings(mc5; chains = 4, target = 0.9).target == 0.9
                @test P_ONLINE.default_settings(mc5; chains = 4, cap = 123).cap == 123
                @test P_ONLINE.default_settings(mc5; chains = 4).chains == 4
                @test P_ONLINE.online_entries(mc5; chains = 4, prepare = false).inputs.target == 0.95
                @test P_ONLINE.online_entries(mr5; chains = 4, prepare = false).inputs.target == 0.8
                @test P_ONLINE.online_entries(mc5; chains = 4, settings, prepare = false).inputs.target == settings.target
                @test Er5.inputs.default_control == EXT_IN.online_default_control(EXT_IN.layout_only_target(mr5),
                                                                                  P_ONLINE.EffectChartFamily())
                # `coupled` is true or false (Target's docstring)
                @test_throws ArgumentError P_ONLINE.online_rkppl_model(b5, p5; cells = (theta = (location = :mu,
                    log_scale = :log_tau, target = 1.0, coupled = 1),))
                # one emitted module gives each binding its own inputs, bitwise as natively
                in_src(E) = ReactiveKernels.cpp_entry(ReactiveKernelMethods.resolved_kernel(E.entry_inputs;
                    bindings = E.entry_inputs_bindings); want = :result, name = :online_inputs).source
                entry5, entry7 = in_src(Er5), in_src(Er7)
                @test entry5 == entry7
                inputs_cpp(E) = string(ReactiveKernelMethods.cpp_source(E.entry_inputs; bindings = E.entry_inputs_bindings))
                in_cpp, in_cpp7 = inputs_cpp(Er5), inputs_cpp(Er7)
                @test in_cpp == in_cpp7
                entry5 == entry7 && in_cpp == in_cpp7 || error("inputs entry generated size-specific C++")
                with_compiled(in_cpp) do f_in
                    in_s = abi_structs(in_cpp)
                    for m in (mr5, mr7)
                        nat = P_ONLINE.online_entry_inputs(Er5; data = m.data).step
                        got = abi_call(f_in, in_s, (; data = m.data, settings.bulk),
                                       sizes_of(NamedTuple{EXT_IN.ONLINE_INPUTS}(nat)))
                        @test all(k -> isequal(got[k], nat[k]) && isequal(nat[k], own(m).step[k]), EXT_IN.ONLINE_INPUTS)
                    end
                    # the settings' `bulk` is the entry's input, as every setting is an emitted entry's: the same
                    # module gives another bulk's band, as entries built for it
                    settings5 = P_ONLINE.OnlineSettings(chains = 4, cap = 60, window = 200, bulk = 5.0)
                    own5 = P_ONLINE.online_entry_inputs(EXT_IN.layout_only_target(mr7), settings5; data = mr7.data).step
                    nat5 = P_ONLINE.online_entry_inputs(Er5; data = mr7.data, bulk = 5.0).step
                    got5 = abi_call(f_in, in_s, (; data = mr7.data, bulk = 5.0), sizes_of(NamedTuple{EXT_IN.ONLINE_INPUTS}(nat5)))
                    @test all(k -> isequal(got5[k], nat5[k]) && isequal(nat5[k], own5[k]), EXT_IN.ONLINE_INPUTS)
                    @test isequal(P_ONLINE.online_entry_inputs(mr5, settings5; data = mr7.data).step, nat5)
                    @test nat5.bulk_band == 5.0 * sqrt(length(mr7.names) / 2) != own(mr7).step.bulk_band
                end
                # entries built without a model's layout have no inputs entry to run
                @test E5.entry_inputs === nothing
                @test_throws ArgumentError P_ONLINE.online_entry_inputs(E5)

                # Constant-prior fast path (zero AD in pullback), data-free @rkppl, and `:data` port name collision
                const_r = @rkppl begin
                    theta[1:n] .~ Normal(0.0, 1.0)
                    y .~ Poisson.(exp.(theta))
                end
                pc = const_r(; n = 4) | (; y = [1, 2, 3, 4]); bc = build_kernel(pc)
                mc = P_ONLINE.online_rkppl_model(bc, pc; cells = (theta = (location = 0.0, log_scale = 0.0, target = 0.0),))
                epbc = ReactiveKernels.cpp_entry(mc.pullback.spec;
                    types = (; q = Vector{Float64}, cmu = Vector{Float64}, cls = Vector{Float64}, clambda = Float64, data = typeof(mc.data)),
                    name = :const_pb)
                @test !occursin("__enzyme_autodiff", epbc.source)

                df_r = @rkppl begin
                    mu ~ Normal(0.0, 2.0)
                    theta[1:3] .~ Normal(mu, 1.0)
                    s = sum(theta)
                    s ~ Normal(0.0, 1.0)      # a likelihood without data
                end
                pdf = bind_data(df_r()); bdf = build_kernel(pdf)
                mdf = P_ONLINE.online_rkppl_model(bdf, pdf; cells = (theta = (location = :mu, log_scale = 0.0, target = 1.0),))
                @test mdf.data === NamedTuple()
                @test P_ONLINE.online_entry_inputs(mdf, settings).step.effects == mdf.effects
                @test !isempty(ReactiveKernels.cpp_entry(mdf.density.spec; types = (; x = Vector{Float64}, data = typeof(mdf.data)), name = :df_dens).source)

                col_r = @rkppl begin
                    mu ~ Normal(0.0, 2.0)
                    theta[1:n] .~ Normal(mu, 1.0)
                    data .~ Normal.(theta, 1.0)
                end
                pcol = col_r(; n = 3) | (; data = [1.0, 2.0, 3.0]); bcol = build_kernel(pcol)
                mcol = P_ONLINE.online_rkppl_model(bcol, pcol; cells = (theta = (location = :mu, log_scale = 0.0, target = 1.0),))
                @test haskey(mcol.data, :data)
                @test !isempty(ReactiveKernels.cpp_entry(mcol.density.spec; types = (; x = Vector{Float64}, data = typeof(mcol.data)), name = :col_dens).source)
                @test_throws ArgumentError P_ONLINE.online_rkppl_data(mr5, pcol)
                @test P_ONLINE.online_entry_inputs(mcol, settings).step.shared == mcol.shared

                # Multi-dimensional and ragged plate-member endpoints in online_rkppl_model:
                # top-level Matrix, ragged Vector{Vector}, ragged Vector{Matrix}, explicit plate centre_features,
                # runtime data re-binding across member counts/sizes, byte-identical C++ emission, and refusals.
                @eval ReactiveKernels.@traceable function _test_online_vec_lin(a, w, b)
                    out = zeros(length(w))
                    for k in 1:length(w)
                        out[k] = a * w[k] + b[k]
                    end
                    out
                end
                @eval ReactiveKernels.@traceable function _test_online_mat_lin(a, W, B)
                    a .* W .+ B
                end
                @eval ReactiveKernels.@traceable function _test_online_mat_transpose(M)
                    nr, nc = size(M, 1), size(M, 2)
                    out = zeros(nc, nr)
                    for c in 1:nc
                        for r in 1:nr
                            out[c, r] = M[r, c]
                        end
                    end
                    out
                end
                Base.invokelatest() do
                    as_plan(b) = b isa ReactiveKernelsPPL.StructuralPlan ? b : bind_data(b)
                    function check_rkppl_parity(mod, t)
                        d_, J_ = length(t.names), length(t.effects)
                        u = collect(range(-0.3, 0.4; length = d_))
                        cmu, cls = collect(range(-0.8, 1.1; length = J_)), collect(range(0.2, 1.3; length = J_))
                        mu_w, ls_w = zeros(J_), zeros(J_)
                        lam_w = t.prior(mu_w, ls_w, u)
                        pb_w = zeros(d_)
                        t.pullback(pb_w, u, cmu, cls, 0.0)
                        p_pr = ReactiveKernels.prepare(mod.prior.spec; have = (:q, :data), want = (:mu, :ls, :lambda),
                                                       exemplars = (u, mod.data))
                        p_pb = ReactiveKernels.prepare(mod.pullback.spec; have = (:q, :cmu, :cls, :clambda, :data), want = :out,
                                                       exemplars = (u, cmu, cls, 0.0, mod.data))
                        mu_m, ls_m, lam_m = Base.invokelatest(p_pr, u, mod.data)
                        pb_m = Base.invokelatest(p_pb, u, cmu, cls, 0.0, mod.data)
                        @test mu_m ≈ mu_w && ls_m ≈ ls_w && lam_m == lam_w && pb_m ≈ pb_w
                        N = 2
                        X = reduce(vcat, [permutedims(u .+ 0.1 * b) for b in 1:N])
                        CMU = reduce(vcat, [permutedims(cmu .* b) for b in 1:N])
                        CLS = reduce(vcat, [permutedims(cls .* b) for b in 1:N])
                        CL = zeros(N)
                        p_prr = ReactiveKernels.prepare(mod.prior_rows.spec; have = (:X, :data), want = (:MU, :LS, :LAMBDA),
                                                        exemplars = (X, mod.data))
                        p_pbr = ReactiveKernels.prepare(mod.pullback_rows.spec; have = (:X, :CMU, :CLS, :CL, :data), want = :OUT,
                                                        exemplars = (X, CMU, CLS, CL, mod.data))
                        MU_r, LS_r, LAM_r = Base.invokelatest(p_prr, X, mod.data)
                        OUT_r = Base.invokelatest(p_pbr, X, CMU, CLS, CL, mod.data)
                        for b in 1:N
                            m_b, l_b, g_b = zeros(J_), zeros(J_), zeros(d_)
                            t.prior(m_b, l_b, X[b, :])
                            t.pullback(g_b, X[b, :], CMU[b, :], CLS[b, :], CL[b])
                            @test MU_r[b, :] ≈ m_b && LS_r[b, :] ≈ l_b && LAM_r[b] == 0.0 && OUT_r[b, :] ≈ g_b
                        end
                    end

                    # Top-level 2D Matrix cell endpoints
                    top_m = @rkppl begin
                        mu ~ Normal(0.0, 1.0)
                        sigma ~ Exponential(1.0)
                        loc_m = _test_online_mat_lin(mu, Wloc, Bloc)
                        ls_m = _test_online_mat_lin(log(sigma), Wls, Bls)
                        z[1:r, 1:c] .~ Normal(0.0, 1.0)
                        eta = loc_m + exp.(ls_m) .* z
                        y ~ Normal(sum(eta), 0.5)
                    end
                    ptm = as_plan(top_m(; r = 2, c = 3,
                                        Wloc = [0.2 0.7 1.1; -0.3 0.5 0.9], Bloc = [0.1 0.2 0.3; 0.4 0.5 0.6],
                                        Wls  = [0.4 0.6 0.8; 0.3 0.9 1.2],  Bls  = [-0.1 0.0 0.1; 0.2 -0.2 0.05]) | (; y = 0.1))
                    btm = build_kernel(ptm)
                    cells_tm = (; z = (; location = :loc_m, log_scale = :ls_m, target = 0.0))
                    check_rkppl_parity(P_ONLINE.online_rkppl_model(btm, ptm; cells = cells_tm),
                                       P_ONLINE.Target(btm, ptm; cells = cells_tm))

                    # Ragged Vector{Vector{Float64}} + explicit plate centre_features + re-binding across member counts
                    plate_v = @rkppl begin
                        @plate for i in 1:length(ks)
                            mu[i] ~ Normal(0.0, 1.0)
                            sigma[i] ~ Exponential(1.0)
                            loc_vec[i] = _test_online_vec_lin(mu[i], wloc[i], bloc[i])
                            ls_vec[i] = _test_online_vec_lin(log(sigma[i]), wls[i], bls[i])
                            feat_vec[i] = _test_online_vec_lin(mu[i] * mu[i], wloc[i], bls[i])
                            bad_swap[i] = fill(log(sigma[i]), ks[length(ks) - i + 1])
                            bad_len[i] = fill(log(sigma[i]), ks[i] + 1)
                            z[i][1:ks[i]] .~ Normal(0.0, 1.0)
                            eta[i] = loc_vec[i] + exp.(ls_vec[i]) .* z[i]
                            y[i] ~ Normal(sum(eta[i]), 0.5)
                        end
                    end
                    mk_pv(ks) = (; ks,
                        wloc = [[0.5 + 0.2 * j + 0.2 * i for j in 1:k] for (i, k) in enumerate(ks)],
                        bloc = [[0.1 * j - 0.05 * i for j in 1:k] for (i, k) in enumerate(ks)],
                        wls  = [[0.8 + 0.1 * j + 0.1 * i for j in 1:k] for (i, k) in enumerate(ks)],
                        bls  = [[-0.2 + 0.07 * j + 0.03 * i for j in 1:k] for (i, k) in enumerate(ks)])
                    ppv1 = as_plan(plate_v(; mk_pv([3, 4])...) | (; y = [0.2, -0.3]))
                    ppv2 = as_plan(plate_v(; mk_pv([2, 5, 3])...) | (; y = [0.2, -0.3, 0.4]))
                    bpv1, bpv2 = build_kernel(ppv1), build_kernel(ppv2)
                    cells_pv = (; z = (; location = :loc_vec, log_scale = :ls_vec, target = 0.0,
                                         coupled = true, centre_candidates = :none, centre_features = (:feat_vec,)))
                    mpv1 = P_ONLINE.online_rkppl_model(bpv1, ppv1; cells = cells_pv)
                    mpv2 = P_ONLINE.online_rkppl_model(bpv2, ppv2; cells = cells_pv)
                    tpv1 = P_ONLINE.Target(bpv1, ppv1; cells = cells_pv)
                    tpv2 = P_ONLINE.Target(bpv2, ppv2; cells = cells_pv)
                    check_rkppl_parity(mpv1, tpv1)
                    check_rkppl_parity(mpv2, tpv2)
                    # Runtime data re-bind from ks=[3,4] to ks=[2,5,3]
                    dpv2 = P_ONLINE.online_rkppl_data(mpv1, ppv2)
                    @test dpv2 == mpv2.data
                    inpv2 = P_ONLINE.online_entry_inputs(mpv1, settings; data = dpv2)
                    @test inpv2.step.effects == tpv2.effects && inpv2.step.shared == tpv2.shared && inpv2.step.form == tpv2.form
                    u2 = collect(range(-0.25, 0.35; length = length(tpv2.names)))
                    p_pr_rebind = ReactiveKernels.prepare(mpv1.prior.spec; have = (:q, :data), want = (:mu, :ls, :lambda),
                                                          exemplars = (u2, dpv2))
                    mu2_m, ls2_m, _ = Base.invokelatest(p_pr_rebind, u2, dpv2)
                    mu2_t, ls2_t = zeros(10), zeros(10)
                    tpv2.prior(mu2_t, ls2_t, u2)
                    @test mu2_m ≈ mu2_t && ls2_m ≈ ls2_t
                    # Plate centre_features parity on both datasets
                    for (m, t) in ((mpv1, tpv1), (mpv2, tpv2))
                        d_, J_ = length(t.names), length(t.effects)
                        u = collect(range(-0.2, 0.3; length = d_))
                        C = reshape(collect(range(-0.5, 0.9; length = J_)), J_, 1)
                        Fw, pw = zeros(J_, 1), zeros(d_)
                        t.centres.values!(Fw, u)
                        t.centres.pullback!(pw, u, C)
                        pf = ReactiveKernels.prepare(m.features.spec; have = (:q, :data), want = :features, exemplars = (u, m.data))
                        pp = ReactiveKernels.prepare(m.feature_pullback.spec; have = (:q, :C, :data), want = :out, exemplars = (u, C, m.data))
                        @test Base.invokelatest(pf, u, m.data) ≈ Fw
                        @test Base.invokelatest(pp, u, C, m.data) ≈ pw
                    end
                    # Byte-identical C++ emission across ks=[3,4] and ks=[2,5,3]
                    for (role, t1, t2) in (
                        (:prior, (; q = Vector{Float64}, data = typeof(mpv1.data)), (; q = Vector{Float64}, data = typeof(mpv2.data))),
                        (:pullback, (; q = Vector{Float64}, cmu = Vector{Float64}, cls = Vector{Float64}, clambda = Float64, data = typeof(mpv1.data)),
                                    (; q = Vector{Float64}, cmu = Vector{Float64}, cls = Vector{Float64}, clambda = Float64, data = typeof(mpv2.data))),
                        (:features, (; q = Vector{Float64}, data = typeof(mpv1.data)), (; q = Vector{Float64}, data = typeof(mpv2.data))),
                        (:feature_pullback, (; q = Vector{Float64}, C = Matrix{Float64}, data = typeof(mpv1.data)),
                                            (; q = Vector{Float64}, C = Matrix{Float64}, data = typeof(mpv2.data))),
                    )
                        @test ReactiveKernels.cpp_entry(getproperty(mpv1, role).spec; types = t1, name = role).source ==
                              ReactiveKernels.cpp_entry(getproperty(mpv2, role).spec; types = t2, name = role).source
                    end
                    Epv1 = P_ONLINE.online_entries(mpv1; chains = 4, settings, prepare = false)
                    Epv2 = P_ONLINE.online_entries(mpv2; chains = 4, settings, prepare = false)
                    @test string(ReactiveKernelMethods.cpp_source(Epv1.entry_inputs; bindings = Epv1.entry_inputs_bindings)) ==
                          string(ReactiveKernelMethods.cpp_source(Epv2.entry_inputs; bindings = Epv2.entry_inputs_bindings))
                    @test_throws ArgumentError P_ONLINE.online_rkppl_model(bpv1, ppv1;
                        cells = (; z = (; location = :loc_vec, log_scale = :bad_len, target = 0.0)))
                    @test_throws ArgumentError P_ONLINE.online_rkppl_model(bpv1, ppv1;
                        cells = (; z = (; location = :loc_vec, log_scale = :bad_swap, target = 0.0)))

                    # Ragged Vector{Matrix{Float64}} + byte-identical C++ + transpose refusal
                    plate_m = @rkppl begin
                        @plate for i in 1:length(rs)
                            mu[i] ~ Normal(0.0, 1.0)
                            sigma[i] ~ Exponential(1.0)
                            loc_mat[i] = _test_online_mat_lin(mu[i], Wloc[i], Bloc[i])
                            ls_mat[i] = _test_online_mat_lin(log(sigma[i]), Wls[i], Bls[i])
                            bad_transp[i] = _test_online_mat_transpose(ls_mat[i])
                            z[i][1:rs[i], 1:cs[i]] .~ Normal(0.0, 1.0)
                            eta[i] = loc_mat[i] + exp.(ls_mat[i]) .* z[i]
                            y[i] ~ Normal(sum(eta[i]), 0.5)
                        end
                    end
                    mk_pm(rs, cs) = (; rs, cs,
                        Wloc = [reshape([0.3 + 0.17 * j + 0.2 * i for j in 1:(r * c)], r, c) for (i, (r, c)) in enumerate(zip(rs, cs))],
                        Bloc = [reshape([0.05 * j - 0.1 * i for j in 1:(r * c)], r, c) for (i, (r, c)) in enumerate(zip(rs, cs))],
                        Wls  = [reshape([0.5 + 0.11 * j + 0.1 * i for j in 1:(r * c)], r, c) for (i, (r, c)) in enumerate(zip(rs, cs))],
                        Bls  = [reshape([-0.15 + 0.04 * j + 0.02 * i for j in 1:(r * c)], r, c) for (i, (r, c)) in enumerate(zip(rs, cs))])
                    ppm1 = as_plan(plate_m(; mk_pm([3, 2], [2, 3])...) | (; y = [0.2, -0.3]))
                    ppm2 = as_plan(plate_m(; mk_pm([2, 3, 1], [1, 2, 2])...) | (; y = [0.2, -0.3, 0.1]))
                    bpm1, bpm2 = build_kernel(ppm1), build_kernel(ppm2)
                    cells_pm = (; z = (; location = :loc_mat, log_scale = :ls_mat, target = 0.0))
                    mpm1 = P_ONLINE.online_rkppl_model(bpm1, ppm1; cells = cells_pm)
                    mpm2 = P_ONLINE.online_rkppl_model(bpm2, ppm2; cells = cells_pm)
                    check_rkppl_parity(mpm1, P_ONLINE.Target(bpm1, ppm1; cells = cells_pm))
                    check_rkppl_parity(mpm2, P_ONLINE.Target(bpm2, ppm2; cells = cells_pm))
                    @test ReactiveKernels.cpp_entry(mpm1.prior.spec; types = (; q = Vector{Float64}, data = typeof(mpm1.data)), name = :prior).source ==
                          ReactiveKernels.cpp_entry(mpm2.prior.spec; types = (; q = Vector{Float64}, data = typeof(mpm2.data)), name = :prior).source
                    @test ReactiveKernels.cpp_entry(mpm1.pullback.spec;
                              types = (; q = Vector{Float64}, cmu = Vector{Float64}, cls = Vector{Float64}, clambda = Float64, data = typeof(mpm1.data)), name = :pullback).source ==
                          ReactiveKernels.cpp_entry(mpm2.pullback.spec;
                              types = (; q = Vector{Float64}, cmu = Vector{Float64}, cls = Vector{Float64}, clambda = Float64, data = typeof(mpm2.data)), name = :pullback).source
                    @test_throws ArgumentError P_ONLINE.online_rkppl_model(bpm1, ppm1;
                        cells = (; z = (; location = :loc_mat, log_scale = :bad_transp, target = 0.0)))
                end
            end
        end
    end
end

# A model, its entries and its sampling in one function, called directly: a method defined while the function runs
# would be too new for it (Julia's world age). Returns the model's own values too, for the gradient checks.
function build_and_sample(model, n, cell)
    plan = model(; n) | (; y = collect(1:n))
    m = P_ONLINE.online_rkppl_model(build_kernel(plan), plan;
        cells = (; theta = merge((; location = :mu, log_scale = :log_tau, target = 1.0), cell)))
    d = length(m.names)
    x = collect(range(-0.4, 0.5; length = d))
    cmu, cls = collect(range(-1.0, 1.0; length = n)), collect(range(0.3, 0.9; length = n))
    lp, g = m.density.prepared(x, m.data)
    checked = (; x, lp, g, cmu, cls, density = numerical_gradient(u -> first(m.density.prepared(u, m.data)), x),
                 back = m.pullback.prepared(x, cmu, cls, 0.0, m.data), rows = m.prior_rows.prepared(reshape(x, 1, d), m.data))
    entries = P_ONLINE.online_entries(m; chains = 2,
        settings = P_ONLINE.default_settings(m; chains = 2, cap = 40, window = 60))
    s = P_ONLINE.online_start(entries, 0.3 .* randn(Xoshiro(7), d, 2))
    finished, steps = false, 0
    while !finished && steps < 2000
        s, r = P_ONLINE.online_step(entries, Int64[11, 12], s)
        finished, steps = r.finished, steps + 1
    end
    (; checked..., finished, steps)
end

@testset "one function builds a model and samples it" begin
    if Base.find_package("ReactiveKernelMethods") === nothing
        @test_skip "needs ReactiveKernelMethods"
    else
        model = @rkppl begin
            mu ~ Normal(0.0, 5.0)
            log_tau ~ Normal(0.0, 1.0)
            bend = 0.1 * mu * mu
            theta[1:n] .~ Normal(mu, exp(log_tau))
            y .~ Poisson.(exp.(theta .+ bend))
        end
        for (n, cell) in ((5, (;)), (7, (;)), (5, (; coupled = true, centre_features = (:bend,), centre_candidates = :none)))
            got = build_and_sample(model, n, cell)
            @test got.finished
            @test got.g ≈ got.density rtol = 1e-6
            mu, log_tau = got.x[1], got.x[2]
            @test got.back ≈ [sum(got.cmu); sum(got.cls); zeros(n)]
            @test vec(got.rows[1]) ≈ fill(mu, n) && vec(got.rows[2]) ≈ fill(log_tau, n)
        end
    end
end
