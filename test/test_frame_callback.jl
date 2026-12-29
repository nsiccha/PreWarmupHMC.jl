using Test, LinearAlgebra, Random, PreWarmupHMC, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelMethods

# The gradient site a NUTS leaf and the step-size search call (`NativeFrameOracle` on the few chart's frame, as
# `advance_prepared` binds it) fills the caller's gradient. Once warm, with the model, the sizes and the chart the same,
# it allocates nothing, with the chart off or on: also alternating, and after new numbers in the same control vector.
# Each worker's frame keeps its own storage, and the owning call still hands back arrays of the caller's own. An
# analytic Gaussian: the chart below puts the first effect at half scale.
function frame_gaussian!(g, x)
    v = 0.0
    @inbounds for i in eachindex(x)
        v += x[i]^2
        g[i] = -x[i]
    end
    -0.5 * v
end
frame_prior!(mu, ls, x) = (fill!(mu, 0.0); fill!(ls, 0.0); 0.0)
frame_pullback!(out, x, a, b, l) = (fill!(out, 0.0); nothing)

# The most a warmed call allocates at the points, each called several times first.
function warmed_bytes(f::F, xs) where {F}
    for _ in 1:3, x in xs
        f(x)
    end
    most = 0
    for _ in 1:2, x in xs
        most = max(most, @allocated f(x))
    end
    most
end

@testset "few-chart frame gradient into the caller's buffer" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    P = PreWarmupHMC
    # the last has more shared values than a dense chart takes (64): its slopes are on fewer predictors
    for (p, J) in ((3, 12), (6, 200), (70, 90))
        d = p + J
        t = P.Target(string.(1:d), p+1:d, ones(J), frame_gaussian!, frame_prior!, frame_pullback!;
                     coupled = trues(J))
        family = P.default_family(t)
        @test family isa P.FewChartFamily
        n = P.segment_online_nuts(t; family, max_depth = 3)
        oracle = ext.NativeFrameOracle(n.frame)
        cold = ext.online_default_control(t, family)
        @test cold[1] == 0.0
        # unit prior and zero slopes; the first effect's curvature 3, so x[p+1] = r[p+1] / 2, log volume -log(2)
        chart = copy(cold)
        chart[1] = 1.0
        chart[2] = 3.0
        @test ext.few_control_valid(chart, J, p)
        points = [sin.(Float64.(1:d) .* a) for a in (0.25, 0.125)]
        frozen = deepcopy((points, chart, cold))
        g, out = zeros(d), zeros(d)
        for r in points
            lp = frame_gaussian!(g, r)
            @test oracle(out, r, cold) == lp
            @test out == g == -r
            x = copy(r)
            x[p + 1] *= 0.5
            v = frame_gaussian!(g, x) - log(2.0)
            g[p + 1] *= 0.5
            @test oracle(out, r, chart) ≈ v
            @test out ≈ g
            # the owning call: the same numbers, in arrays the caller keeps
            owned = n.frame(chart, r)
            @test owned[1] == oracle(out, r, chart)
            @test owned[2] == out && owned[2] !== out
            kept = copy(owned[2])
            n.frame(chart, points[1] .+ 1.0)
            oracle(out, points[1] .+ 1.0, chart)
            @test owned[2] == kept
        end
        # The frame kernel's prepared transition alone, on the same chart, then the callback around it. The transition is
        # taken out of the state first: read from its untyped field, each call would box its arguments.
        state = n.frame.call
        c = ext.few_frame_chart!(state, chart)
        prepared = ext._few_frame_prepared(state)
        kernel(r) = transition!(prepared; r, dl = c.dl, UF = c.UF, e = c.e, B = c.B, DF = c.DF, cm = c.m, cL = c.Lp,
                                data = (;))
        @test warmed_bytes(kernel, points) == 0
        @test warmed_bytes(r -> oracle(out, r, cold), points) == 0
        @test warmed_bytes(r -> oracle(out, r, chart), points) == 0
        @test warmed_bytes(r -> (oracle(out, r, cold); oracle(out, r, chart)), points) == 0

        # New numbers in the same vector take effect at once, and are unpacked once.
        moved = copy(chart)
        before = oracle(out, points[1], moved)
        moved[2] = 1.0
        fresh = ext.NativeFrameOracle(P.segment_online_nuts(t; family, max_depth = 3).frame)
        want, gw = fresh(similar(out), points[1], moved), similar(out)
        fresh(gw, points[1], moved)
        @test oracle(out, points[1], moved) == want != before
        @test out == gw
        @test warmed_bytes(r -> oracle(out, r, moved), points) == 0

        # Two workers, each with its own frame: interleaved calls give each its own numbers and touch no other's
        # buffers or the caller's retained results.
        other = P.segment_online_nuts(t; family, max_depth = 3)
        @test other.frame.call.cache !== n.frame.call.cache
        oracle2 = ext.NativeFrameOracle(other.frame)
        out2 = zeros(d)
        a = oracle(out, points[1], chart)
        retained = copy(out)
        b = oracle2(out2, points[2], chart)
        @test out == retained
        @test a == oracle2(out2, points[1], chart) && out2 == retained
        @test b == oracle(out, points[2], chart)
        @test warmed_bytes(r -> (oracle(out, r, chart); oracle2(out2, r, cold)), points) == 0
        @test (points, chart, cold) == frozen
    end
end

# The gradient of a chart with every part in use (directions, slopes, both forms of an effect, prior locations and scales
# that move with the shared values) is the derivative of its value, which is the model's density plus the map's log volume.
# Narrow and wide charts, one or several directions, one effect or many.
@testset "few-chart gradient against its value" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    P = PreWarmupHMC
    rng = Xoshiro(20)
    for (p, J, K) in ((3, 12, 1), (4, 30, 6), (2, 1, 1), (70, 90, 3))
        d = p + J
        slopes, scales = randn(rng, J), 0.5 .* randn(rng, J)
        moving_prior!(mu, ls, x) = (mu .= slopes .* x[1]; ls .= scales .+ 0.3 .* x[2]; 0.0)
        moving_pullback!(out, x, a, b, l) = (fill!(out, 0.0); out[1] = dot(slopes, a); out[2] = 0.3 * sum(b); nothing)
        t = P.Target(string.(1:d), p+1:d, Float64.(isodd.(1:J)), frame_gaussian!, moving_prior!, moving_pullback!;
                     coupled = trues(J))
        methods = ext.few_methods(t; directions = K, rows = 8)
        empty = ext.few_chart_of(ext.online_default_control(t, P.FewChartFamily(K)), J, K, p)
        Lp = copy(empty.Lp)
        if size(Lp, 2) == p
            Lp .+= 0.2 .* LowerTriangular(randn(rng, p, p))
        else
            Lp[:, 1] .= exp.(0.2 .* randn(rng, p))
            Lp[:, 2:end-1] .= Matrix(qr(randn(rng, p, size(Lp, 2) - 2)).Q)
            Lp[1:size(Lp, 2)-2, end] .= exp.(0.2 .* randn(rng, size(Lp, 2) - 2))
        end
        chart = ext.FewChart(exp.(randn(rng, J)), randn(rng, J, K), randn(rng, J), 0.2 .* randn(rng, size(empty.B)...),
                             0.1 .* randn(rng, p), Lp)
        r = 0.4 .* randn(rng, d)
        at(r) = ext.few_frame(methods, chart, r)
        here = at(r)
        @test ext.few_inverse(methods, chart, here.x) ≈ r atol = 1e-10
        h = 1e-5
        for _ in 1:12
            v = normalize!(randn(rng, d))
            @test dot(here.g, v) ≈ (at(r .+ h .* v).f - at(r .- h .* v).f) / 2h rtol = 1e-6 atol = 1e-7
        end
        volume(r) = (m = at(r); m.f - m.lp)
        if d < 40
            jac = reduce(hcat, ((at(r .+ h .* (1:d .== i)).x .- at(r .- h .* (1:d .== i)).x) ./ 2h for i in 1:d))
            @test volume(r) ≈ logabsdet(jac)[1] atol = 1e-7
        end
    end
end

# The same with a ReactiveKernelsPPL model: cells whose prior location and log scale are model values, and centre
# features of different types, numbers beside vectors, as an automatic pool has them. A `Target` reads both through
# queries that return tuples of those types. The narrow pool gives the chart a column a feature, the wide one is compact
# (`compact_centres`), so its control names the slots.
const MIXED_CENTRES = @rkppl begin
    a ~ Normal(0.0, 1.0)
    b ~ Normal(0.0, 1.0)
    log_tz ~ Normal(0.0, 1.0)
    loc = a .* x
    z[1:n] .~ Normal.(loc, exp(log_tz))
    w[1:m] .~ Normal.(b, 1.0)
    s1 = a * b
    s2 = exp(a)
    s3 = exp(b)
    s4 = a * a
    s5 = b * b
    v1 = b .* x
    v2 = exp.(a .* x)
    v3 = exp.(b .* x)
    v4 = s1 .* x
    v5 = v1 .+ a
    v6 = loc .* x
    y .~ Normal.(z .+ v4 .+ s1, 0.5)
    q .~ Normal.(w .+ s3, 0.5)
end

# Every entry of a query's result over its own column, and back into its cotangent buffer.
function spread_and_gather!(seen, buffers, vals)
    PreWarmupHMC._map_entries(PreWarmupHMC._clear_centre!, buffers)
    for i in 1:length(vals)
        PreWarmupHMC._at_entry(PreWarmupHMC._spread_entry!, (vals,), i, seen, 1:2, i, false)
        PreWarmupHMC._at_entry(PreWarmupHMC._gather_entry!, (buffers, vals), i, seen, 1:2, i, false)
    end
    PreWarmupHMC._query_seed(buffers, Val(false))
    nothing
end

@testset "queried priors and mixed centre values add no allocation" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    P = PreWarmupHMC
    n, m = 12, 5
    binding = MIXED_CENTRES(; n, m, x = collect(range(-1.0, 1.0; length = n))) | (; y = zeros(n), q = zeros(m))
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(plan)
    zcell = (; location = :loc, log_scale = :log_tz, target = 0.0, coupled = true)
    wcell = (; location = :b, log_scale = 0.0, target = 0.0, coupled = true)
    narrow = (; z = (; zcell..., centre_candidates = (:s1, :v1, :s2, :v4)), w = (; wcell..., centre_candidates = (:s1, :s3)))
    for (cells, compact) in ((narrow, false), ((; z = zcell, w = wcell), true))
        t = Target(built, plan; cells)
        J, d, F = length(t.effects), length(t.names), P.centre_width(t)
        @test P.compact_centres(t) == compact
        @test length(unique(typeof.(collect(Any, t.centres.pullback!.exemplar)))) > 1
        points = [0.2 .* sin.((1:d) .* s) for s in (1.0, 2.0)]
        g, out, mu, ls, DF = zeros(d), zeros(d), zeros(J), zeros(J), zeros(J, F)
        cmu, cls, C = cos.(1.0:J), sin.(1.0:J), cos.(reshape(1.0:J*F, J, F))
        @test warmed_bytes(x -> t.density(g, x), points) == 0
        @test warmed_bytes(x -> t.prior(mu, ls, x), points) == 0
        @test warmed_bytes(x -> t.pullback(g, x, cmu, cls, 0.5), points) == 0
        # Any vector serves as the point and as the gradient, such as a column of a matrix.
        X, G, mu1, ls1 = reduce(hcat, points), zeros(d, 2), zeros(J), zeros(J)
        @test t.prior(mu1, ls1, view(X, :, 1)) == t.prior(mu, ls, points[1]) && mu1 == mu && ls1 == ls
        t.pullback(view(G, :, 2), view(X, :, 1), cmu, cls, 0.5)
        t.pullback(g, points[1], cmu, cls, 0.5)
        @test G[:, 2] == g && iszero(G[:, 1])
        @test_throws DimensionMismatch t.prior(mu, ls, view(X, 1:d-1, 1))
        @test warmed_bytes(x -> t.centres.values!(DF, x), points) == 0
        @test warmed_bytes(x -> t.centres.pullback!(g, x, C), points) == 0

        # A chart that reads a number and a vector: in the compact control the second half of a row holds their slots.
        family = P.configured_family(t, P.default_family(t))
        names = P.centre_candidate_names(t)
        cold = ext.online_default_control(t, family)
        K, nf = ext.few_family_width(t, family), family.centre_width
        slopes = zeros(J, nf)
        for (k, slot) in enumerate(sort([findfirst(==(:s1), names), findfirst(==(:v4), names)]))
            compact ? (slopes[1:n, k] .= 0.3k; slopes[1:n, div(nf, 2) + k] .= slot) : (slopes[1:n, slot] .= 0.3k)
        end
        chart = ext.few_chart_of(cold, J, K, length(t.shared))
        control = ext.few_control_pack_features(cold, fill(0.3, J), zeros(J, K), chart.e, chart.B, chart.m, chart.Lp, slopes)
        oracle = ext.NativeFrameOracle(P.segment_online_nuts(t; family, max_depth = 3).frame)
        f = oracle(out, points[1], control)
        v = cos.(1.0:d)
        rise(h) = oracle(g, points[1] .+ h .* v, control)
        @test dot(out, v) ≈ (rise(1e-6) - rise(-1e-6)) / 2e-6 rtol = 1e-6
        @test f != oracle(g, points[1], cold)
        @test warmed_bytes(x -> oracle(out, x, control), points) == 0
        if compact
            # Reuse the same arrays across changes of slots, including a scalar
            # used both directly and logged, a vector and a cell with no picks.
            bindings = ext.online_bindings(t)
            forward = ext.FewSlotBinding(bindings.features)
            reverse = ext.FewSlotBinding(bindings.feature_pullback)
            h = div(nf, 2)
            values, seed = zeros(J, h), C[:, 1:h]
            ids = view(slopes, :, h+1:nf)
            function check_slots(x)
                pool = bindings.features(x, (;))
                expected = ext.few_stream_values(pool, slopes)
                @test size(expected) == (J, h)
                @test forward(values, x, slopes, (;)) == expected
                full = ext.few_stream_seeds(seed, slopes, F)
                @test reverse(out, x, seed, slopes, (;)) ≈ bindings.feature_pullback(x, full, (;))
            end
            check_slots(points[1])
            @test forward.plan isa ext.FewQuerySlots && reverse.plan isa ext.FewQuerySlots
            @test length.(forward.plan.values!.slots) == [2, 0]
            kept = forward.plan
            slopes[:, 1] .*= -1
            check_slots(points[2])
            @test forward.plan === kept
            slots = sort([findfirst(==(name), names) for name in (:s2, Symbol("log(s2)"))])
            ids[:, 1:2] .= slots'
            check_slots(points[1])
            @test forward.plan !== kept && reverse.plan.logs
            @test warmed_bytes(x -> reverse(out, x, seed, slopes, (;)), points) == 0
            # A sampler's private plan follows the version of its unpacked
            # chart, even when the caller edits the same control in place.
            old = copy(control)
            control .= ext.few_control_pack_features(cold, fill(0.3, J), zeros(J, K), chart.e, chart.B,
                                                     chart.m, chart.Lp, slopes)
            fresh = ext.NativeFrameOracle(P.segment_online_nuts(t; family, max_depth = 3).frame)
            changed = fresh(g, points[1], control)
            @test oracle(out, points[1], control) == changed != f
            @test out == g
            @test warmed_bytes(x -> oracle(out, x, control), points) == 0
            control .= old
            @test oracle(out, points[1], control) == f
            @test fresh(g, points[1], control) == f && out == g

            # A user-supplied chart can select different columns within one
            # cell. Its dense fallback must not keep seeds of a previous call.
            ids[1, 2] = 0
            check_slots(points[2])
            @test forward.plan isa ext.FewPoolSlots
            seed .*= -2
            check_slots(points[1])
            fill!(ids, 0)
            check_slots(points[2])
            @test iszero(values) && iszero(out)
        end
    end
    # A pool of any width: past 31 entries Julia's own `map` over a tuple allocates.
    wide = ntuple(i -> isodd(i) ? Float64(i) : fill(Float64(i), 2), 40)
    buffers, seen = P._map_entries(P._centre_buffer, wide), zeros(2, 40)
    @test warmed_bytes(v -> spread_and_gather!(seen, buffers, v), (wide, wide)) == 0
    @test seen == [Float64(i) for _ in 1:2, i in 1:40]
    @test P._query_seed(buffers, Val(false)) == ntuple(i -> isodd(i) ? 2.0i : fill(Float64(i), 2), 40)
    @test_throws BoundsError P._at_entry(P._spread_entry!, (wide,), 41, seen, 1:2, 1, false)
end

# A control that counts how often a number of it is read.
mutable struct ReadCount{N} <: AbstractArray{Float64,N}
    data::Array{Float64,N}
    reads::Int
end
Base.size(v::ReadCount) = size(v.data)
Base.IndexStyle(::Type{<:ReadCount}) = IndexLinear()
Base.getindex(v::ReadCount, i::Int) = (v.reads += 1; v.data[i])

# A call that stays in one chart (a step-size search, a segment, a leapfrog step of the entries) reads the control's
# numbers once, before its first gradient (`bound_control`). Its gradients read nothing of it, and the next call sees
# every change the caller made meanwhile, to the last number.
@testset "a chart bound for one call" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    P = PreWarmupHMC
    for (p, J) in ((3, 12), (70, 90))
        d = p + J
        t = P.Target(string.(1:d), p+1:d, ones(J), frame_gaussian!, frame_prior!, frame_pullback!; coupled = trues(J))
        family = P.default_family(t)
        segment() = P.segment_online_nuts(t; family, max_depth = 3)
        n = segment()
        state = n.frame.call
        cold = ext.online_default_control(t, family)
        L = length(cold)
        chart = copy(cold)
        chart[1] = 1.0
        chart[2] = 3.0
        # the last number the chart reads, a scale of the shared coordinates' factor (a wide chart's has unused numbers
        # after it): moved, it moves the density
        at = p > 64 ? L - p + 8 : L
        moved = copy(chart)
        moved[at] = 0.5
        @test ext.few_control_valid(chart, J, p) && ext.few_control_valid(moved, J, p)
        fresh(control, r) = (g = zeros(d); (ext.NativeFrameOracle(segment().frame)(g, r, control), g))
        r, out, scratch = sin.(0.25 .* (1:d)), zeros(d), fill(NaN, L)
        oracle = ext.NativeFrameOracle(n.frame)

        control = ReadCount(copy(chart), 0)
        bound = ext.bound_control(n.frame, control, scratch)
        @test bound == chart && bound !== control.data
        control.reads = 0
        @test ext.bound_control(n.frame, control, scratch) === bound
        @test control.reads <= L + 1
        # the bound control is the state's own: taken without comparing it, for the same numbers as the caller's
        control.reads = 0
        for _ in 1:5
            @test (oracle(out, r, bound), copy(out)) == fresh(chart, r)
        end
        @test control.reads == 0
        # an unbound call still compares every number, and finds a change of the last one in the same vector
        control.reads = 0
        oracle(out, r, control)
        @test control.reads >= L
        control.data[at] = moved[at]
        @test (oracle(out, r, control), copy(out)) == fresh(moved, r) != fresh(chart, r)
        control.data[at] = chart[at]
        @test ext.bound_control(n.frame, control, scratch) == chart
        control.data[at] = moved[at]
        rebound = ext.bound_control(n.frame, control, scratch)
        @test rebound == moved && (control.data[end] += 0.125; ext.bound_control(n.frame, control, scratch)[end] ==
                                                                 control.data[end])
        control.data[end] -= 0.125
        rebound = ext.bound_control(n.frame, control, scratch)
        @test rebound == moved && (oracle(out, r, rebound), copy(out)) == fresh(moved, r)
        # no chart: the numbers in `scratch`, and the kept chart stays
        @test ext.bound_control(n.frame, cold, scratch) === scratch == cold
        @test state.cache.control == moved
        @test ext.bound_control(identity, chart, scratch) === scratch == chart
        for control in (chart, cold), frame in (n.frame, identity)
            @test_throws DimensionMismatch ext.bound_control(frame, control[1:end-1], scratch)
        end

        # The entries' leapfrog step takes the chains' charts as columns of one matrix, which it leaves alone. Two chains
        # with charts of their own and one without, interleaved: each has the step a worker of its own gives for its
        # control alone. Then the same after one number of a column changes in place.
        worker() = (m = segment(); ext.advance_bindings(ext.advance_prepared(m, 0), m, zeros(L)))
        shared_worker = worker()
        pinned = hcat(chart, moved, cold)
        (; tree) = ext.advance_method(ext.online_joint_target(n.frame), n.rule, d, 3, 0, L)
        v = ext.nuts_variates(1, 1, 1, d, 3)
        function leaf(w, pinned, c; trajectory = 1, start = fresh(pinned[:, c], r))
            step = pinned[1, c] == 0 ? w.advance_model : w.advance_frame
            deepcopy(step(tree, v, 1, r, start..., 0.1, ones(d), zeros(d, 0), zeros(0), pinned, c, trajectory, t.effects,
                          t.shared, t.form, (;), 3, 1000.0))
        end
        for _ in 1:2
            before = copy(pinned)
            alone = [leaf(worker(), pinned[:, c:c], 1) for c in 1:3]
            @test alone[1] != alone[2] != alone[3]
            for c in (1, 2, 3, 2, 1, 1, 3)
                @test isequal(leaf(shared_worker, pinned, c), alone[c])
            end
            @test pinned == before
            pinned[at, 1] = 0.75
        end

        # Under a native entry's call (`owning_charts`), which writes a column only with a new trajectory number, a
        # trajectory's chart is read at its first step and not again.
        counted = ReadCount(hcat(chart, chart, moved, cold), 0)
        starts = [fresh(counted.data[:, c], r) for c in 1:4]
        alone = [leaf(worker(), counted.data[:, c:c], 1; start = starts[c]) for c in 1:4]
        w = worker()
        function reads(c, trajectory)
            counted.reads = 0
            @test isequal(leaf(w, counted, c; trajectory, start = starts[c]), alone[c])
            counted.reads
        end
        # `leaf` itself reads a flag before the step
        ext.owning_charts(w.advance_frame) do
            @test reads(1, 5) >= L
            @test all(reads(1, 5) <= 1 for _ in 1:3)
            @test reads(2, 5) >= L                          # another chain, the same chart
            @test reads(1, 5) <= 1 && reads(2, 5) <= 1
            @test reads(4, 5) <= 1 && reads(1, 5) <= 1      # a chain without a chart leaves the others' alone
            @test reads(3, 5) >= 2                          # a chain on another chart takes the frame's place,
            @test reads(1, 5) >= 2 && reads(2, 5) >= L      # so the others are checked again
            @test reads(1, 5) <= 1 && reads(2, 5) <= 1
            # the next trajectory is pinned to new numbers: only the last one read differs
            counted.data[:, 1] = moved
            starts[1], alone[1] = starts[3], alone[3]
            @test reads(1, 6) >= 2 && reads(1, 6) <= 1
        end
        # Outside such a call, and at the start of the next, the same trajectory's numbers may have changed.
        for owned in (false, true)
            counted.data[:, 1] = owned ? moved : chart
            starts[1], alone[1] = starts[owned ? 3 : 2], alone[owned ? 3 : 2]
            owned ? ext.owning_charts(() -> (@test reads(1, 6) >= 2), w.advance_frame) : (@test reads(1, 6) >= 2)
        end
        @test reads(1, 6) >= L && reads(1, 6) >= L
        # an entry that throws gives the charts up
        @test_throws ErrorException ext.owning_charts(() -> (reads(1, 6); error("stop")), w.advance_frame)
        @test !w.advance_frame.charts.owned && reads(1, 6) >= L
        @test ext.owning_charts(() -> 7, identity) == 7

        # A segment and a step-size search on one frame, before and after the caller's vector changes in place.
        mine = copy(chart)
        search = ext.NativeSearchCall(ext.online_native_search(t, n.frame, L, 0), L, true)
        run_segment(m, control) = ext.segment_run(m, r, fresh(control, r)..., 0.1, control, 7, 1, 2)
        run_search(s, control) = s(cos.(1.0:d), r, ones(d), zeros(d, 0), zeros(0), (; control),
                                   ext.online_search_settings(0.8), 0.1, 0.8, 220, 1e6, 1e-250, 1e-290)
        for number in (chart[at], moved[at], 0.25)
            mine[at] = number
            other = ext.NativeSearchCall(ext.online_native_search(t, segment().frame, L, 0), L, true)
            @test isequal(run_segment(n, mine), run_segment(segment(), copy(mine)))
            @test run_search(search, mine) == run_search(other, copy(mine))
            @test mine[at] == number && deleteat!(copy(mine), at) == deleteat!(copy(chart), at)
        end
    end
end
