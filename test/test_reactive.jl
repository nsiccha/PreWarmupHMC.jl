# The lane step as a ReactiveKernelMethods method against the plain Julia step, from identical lane states.

# A lane's stored points on the fixed shapes the method carries: newest last, the columns before them repeat the oldest.
function fixed_shapes(lane::PreWarmupHMC.Lane)
    M = PreWarmupHMC.MEMORY
    m, d = length(lane.X), length(lane.X[1])
    X, GX, LP = zeros(d, M), zeros(d, M), zeros(M)
    for k in 1:M
        i = max(k - (M - m), 1)
        X[:, k] .= lane.X[i]; GX[:, k] .= lane.GX[i]; LP[k] = lane.LP[i]
    end
    X, GX, LP, m
end

# Run the plain lanes from `x0` for at most `rounds` rounds. Before every plain step, take the same step with the
# method, and count the steps on which the two differ in anything: status, gradients taken, stored points (bit for
# bit). `coordinates` is :shared (the stand-ins solved between rounds, as `lanes` does), :prior (no stand-ins) or a
# function of the round that makes them up. With `plain`, a function returning the log density and its gradient, the
# method is the one in that function's own coordinates, and `t` is the same function as a target without effects.
function steps_beside(t, x0; rounds, coordinates = :shared, metric = :blocks, plain = nothing)
    method = plain === nothing ? PreWarmupHMC.reactive_lane_step(t; metric) : PreWarmupHMC.reactive_lbfgs_step(plain, PreWarmupHMC.dimension(t))
    blocks = metric === :blocks ? [i in t.shared for i in 1:PreWarmupHMC.dimension(t)] : nothing
    all_lanes = [PreWarmupHMC.Lane(t, view(x0, :, i)) for i in axes(x0, 2)]
    S = StandIns(length(t.effects), length(t.shared))
    active = [i for i in eachindex(all_lanes) if all_lanes[i].status === :moving]
    seen = Dict{Symbol,Int}()
    count!(k) = (seen[k] = get(seen, k, 0) + 1)
    for round in 0:rounds-1
        isempty(active) && break
        if coordinates isa Function
            S = coordinates(round)
        elseif round > 0 && coordinates === :shared
            pool = PreWarmupHMC.pooled_points(t, all_lanes)
            if pool !== nothing
                solved = PreWarmupHMC.shared_standins(t, pool...)
                all(isfinite, solved) && (S = solved)
            end
        end
        active = filter(active) do i
            lane = all_lanes[i]
            X, GX, LP, m = fixed_shapes(lane)
            before = lane.gradients
            r = plain === nothing ? PreWarmupHMC.reactive_step(method, X, GX, LP, m, S) : PreWarmupHMC.reactive_step(method, X, GX, LP, m)
            moving = PreWarmupHMC.step!(lane, t, S; blocks)
            X2, GX2, LP2, m2 = fixed_shapes(lane)
            same = r.status === lane.status && r.gradients == lane.gradients - before && r.count == m2 &&
                   isequal(r.X, X2) && isequal(r.GX, GX2) && isequal(r.LP, LP2)
            count!(:steps)
            same || count!(:different)
            count!(lane.status)
            r.direction == 2 && count!(:along_gradient_after_a_failed_search)
            r.forgot && count!(:forgot)
            r.search.doublings > 1 && count!(:bracket_doubled)
            r.search.shrinks > 0 && count!(:bracket_shrunk)
            r.search.halvings >= 0 && count!(:halved)
            r.search.halvings >= 0 && r.search.from_tried && moving && count!(:took_a_length_tried_before)
            moving
        end
    end
    seen
end

# Points spread over (-width, width) without a random number generator, so that they are the same on every Julia.
spread_points(d, n, width; shift = 0.0) = [width * (2 * mod(0.6180339887 * i + 0.4142135623 * k + 0.0731 * i * k + shift, 1) - 1) for k in 1:d, i in 1:n]

@testset "the lane step as a ReactiveKernelMethods method" begin
    if Base.find_package("ReactiveKernelMethods") === nothing
        @test_skip "ReactiveKernelMethods is not in this environment"
    else
        @eval using ReactiveKernelMethods
        extension = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)

        # The direction on fixed shapes against the plain direction, bit for bit: every number of stored points, fewer
        # usable columns than stored points, both first metrics, log densities with and without positive curvature
        # along every axis (so that pairs are left out), and columns before the usable ones that are not finite.
        let n = 9, M = PreWarmupHMC.MEMORY, cases = 0, with_pairs = 0, left_out = 0, none_kept = 0
            mask = [isodd(i) || i > 6 for i in 1:n]
            for case in 1:84
                curvature = [0.5 + mod(0.37 * i + 0.11 * case, 1) for i in 1:n]
                case % 3 == 1 && (curvature[1 + case % n] = -1.5)                   # no positive curvature along one axis
                case % 3 == 2 && (curvature .= -curvature; curvature[1 + case % n] = 0.4)   # nor along all but one
                Q = spread_points(n, M, 2.0; shift = 0.013 * case)
                stored = 1 + case % M
                Q[:, 1:M-stored] .= Q[:, M-stored+1]                                # the columns before the stored ones repeat the oldest
                G = -curvature .* Q .+ 0.1 .* sin.(Q)
                for usable in unique((stored, max(stored - 2, 1), 1)), by_blocks in (true, false), unfinished in (false, true)
                    Qu, Gu = copy(Q), copy(G)
                    unfinished && (Qu[:, 1:M-usable] .= NaN; Gu[2, 1:M-usable] .= Inf)
                    columns = M-usable+1:M
                    step, pairs = PreWarmupHMC.direction([Qu[:, k] for k in columns], [Gu[:, k] for k in columns], by_blocks ? mask : nothing)
                    fixed_step, fixed_pairs = extension.fixed_direction(Qu, Gu, usable, mask, findall(mask), by_blocks)
                    @test isequal(fixed_step, step)
                    @test fixed_pairs == pairs
                    cases += 1; with_pairs += pairs > 0; left_out += 0 < pairs < usable - 1; none_kept += usable > 1 && pairs == 0
                end
            end
            println("the direction on fixed shapes beside the plain direction: cases $cases, with pairs $with_pairs, ",
                    "some pairs left out $left_out, all pairs left out $none_kept")
            @test with_pairs > 150 && left_out > 50 && none_kept > 20
        end
        J = 6
        y, s, c = [2.0, -1.0, 0.5, 3.0, 1.5, -0.5], [1.0, 2.0, 0.5, 1.5, 1.0, 3.0], [0.3, -1.2, 0.8, 0.0, 1.5, -0.4]
        t = toy_target(y, s, c, Float64.(isodd.(1:J)); noisy = true)     # effects 1, 3, 5 as they are, the others scaled
        d, shared = PreWarmupHMC.dimension(t), length(t.shared)
        all_seen = Dict{Symbol,Int}()
        function beside(args...; kwargs...)
            seen = steps_beside(args...; kwargs...)
            @test seen[:steps] > 0
            @test get(seen, :different, 0) == 0
            mergewith!(+, all_seen, seen)
            seen
        end

        # the recipe as it runs: stand-ins solved between rounds, from near and from far
        near = beside(t, spread_points(d, 16, 2.0); rounds = 80)
        @test near[:gain_below_tolerance] + get(near, :gradient_below_tolerance, 0) == 16      # every lane ends
        beside(t, spread_points(d, 16, 20.0; shift = 0.3); rounds = 60)
        beside(t, spread_points(d, 8, 2.0; shift = 0.6); rounds = 40, coordinates = :prior)
        beside(t, spread_points(d, 8, 2.0; shift = 0.1); rounds = 40, metric = :scalar)

        # Stand-ins made up anew every round. In some rounds one location overflows where the first shared parameter
        # is positive (stored points that cannot be written), in some a precision is infinite (no point can be).
        function made_up(round)
            u = spread_points(J, 2 + shared, 1.0; shift = 0.17 * round)
            S = StandIns(u[:, 1], 0.3 .* u[:, 3:end], exp.(u[:, 2]))
            round % 5 == 3 && (S.D[1] = 1.7e308; S.B[1, 1] = 1e307)
            round % 11 == 9 && (S.kappa[2] = Inf)
            S
        end
        beside(t, spread_points(d, 16, 2.0; shift = 0.2); rounds = 30, coordinates = made_up)

        # a wall: beyond it the log density and its gradient are not numbers
        wall = Target(t.names, t.effects, t.form, (g, x) -> maximum(abs, x) < 2.5 ? t.density(g, x) : (fill!(g, NaN); NaN), t.prior, t.pullback)
        beside(wall, spread_points(d, 16, 2.0; shift = 0.4); rounds = 40)
        beside(wall, spread_points(d, 16, 2.0; shift = 0.5); rounds = 30, coordinates = made_up)

        # no top: the log density rises along one direction for ever, so the bracket doubles until the search gives up
        tilt = [0.7, -0.4, 1.1, 0.2, -0.9, 0.5, 0.3, -1.3, 0.8, -0.6]
        ramp = Target(t.names, t.effects, t.form, (g, x) -> (g .= tilt; dot(tilt, x)), t.prior, t.pullback)
        beside(ramp, spread_points(d, 4, 2.0; shift = 0.7); rounds = 6, coordinates = :prior)

        # a model written as a ReactiveKernelsPPL program
        plan, built = toy_model()
        model = Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 1.0),))
        beside(model, toy_starts(model, 12); rounds = 60)

        # The same step in the coordinates of a function handed in, with nothing but that function left as plain
        # Julia: against the plain step on a target without effects, whose lane coordinates are the model's.
        value_and_gradient(q) = (out = similar(q); (t.density(out, q), out))
        nothing_to_read(mu, ls, x) = 0.0
        nothing_to_pull(out, x, cmu, cls, clambda) = (fill!(out, 0.0); nothing)
        plain_seen = Dict{Symbol,Int}()
        function beside_plain(args...; kwargs...)
            seen = beside(args...; coordinates = :prior, metric = :scalar, kwargs...)
            mergewith!(+, plain_seen, seen)
            seen
        end
        flat = Target(t.names, Int[], Float64[], t.density, nothing_to_read, nothing_to_pull)
        beside_plain(flat, spread_points(d, 16, 2.0; shift = 0.8); rounds = 60, plain = value_and_gradient)
        beside_plain(flat, spread_points(d, 16, 20.0; shift = 0.9); rounds = 40, plain = value_and_gradient)
        walled(q) = maximum(abs, q) < 2.5 ? value_and_gradient(q) : (NaN, fill(NaN, length(q)))
        flat_wall = Target(t.names, Int[], Float64[], wall.density, nothing_to_read, nothing_to_pull)
        beside_plain(flat_wall, spread_points(d, 16, 2.0; shift = 0.45); rounds = 40, plain = walled)
        # a log density with a top, a curved valley, on which every lane ends
        function valley(q)
            r = q[2:end] .- q[1:end-1] .^ 2
            g = -q
            g[2:end] .-= 4.0 .* r
            g[1:end-1] .+= 8.0 .* r .* q[1:end-1]
            (-0.5 * sum(abs2, q) - 2.0 * sum(abs2, r), g)
        end
        valley_target = Target(t.names, Int[], Float64[], (g, x) -> ((f, gx) = valley(x); g .= gx; f), nothing_to_read, nothing_to_pull)
        ended = beside_plain(valley_target, spread_points(d, 16, 2.0; shift = 0.35); rounds = 120, plain = valley)
        @test get(ended, :gain_below_tolerance, 0) + get(ended, :gradient_below_tolerance, 0) == 16
        for way in (:along_gradient_after_a_failed_search, :forgot, :bracket_doubled, :bracket_shrunk, :halved)
            @test get(plain_seen, way, 0) > 0
        end
        println("of these, in the coordinates of a function handed in: ", join(("$k $v" for (k, v) in sort!(collect(plain_seen); by = first)), ", "))

        # every way through the step was taken at least once
        for way in (:gain_below_tolerance, :gradient_below_tolerance, :no_step_gains, :nonfinite_coordinates,
                    :along_gradient_after_a_failed_search, :forgot, :bracket_doubled, :bracket_shrunk, :halved,
                    :took_a_length_tried_before)
            @test get(all_seen, way, 0) > 0
        end
        @test all_seen[:steps] > 1000
        println("the method's step beside the plain step: ", join(("$k $v" for (k, v) in sort!(collect(all_seen); by = first)), ", "))
    end
end
