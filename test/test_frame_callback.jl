using Test, LinearAlgebra, PreWarmupHMC, ReactiveKernels, ReactiveKernelMethods

# The gradient site a NUTS leaf and the step-size search call (`NativeFrameOracle` on the few chart's frame, as
# `advance_prepared` binds it) fills the caller's gradient. Once warm, with the model, the sizes and the chart the same,
# it allocates nothing with the chart off, and with the chart on nothing beyond the frame kernel's own prepared
# transition: also alternating, and after new numbers in the same control vector. Each worker's frame keeps its own
# storage, and the owning call still hands back arrays of the caller's own. An analytic Gaussian: the chart below puts
# the first effect at half scale.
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
    for (p, J) in ((3, 12), (6, 200))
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
        # The frame kernel's prepared transition alone, on the same chart: the callback adds nothing to it.
        state = n.frame.call
        c = ext.few_frame_chart!(state, chart)
        kernel(r) = transition!(ext._few_frame_prepared(state); r, dl = c.dl, UF = c.UF, e = c.e, B = c.B, DF = c.DF,
                                cm = c.m, cL = c.Lp, data = (;))
        own = warmed_bytes(kernel, points)
        @test warmed_bytes(r -> oracle(out, r, cold), points) == 0
        @test warmed_bytes(r -> oracle(out, r, chart), points) <= own
        @test warmed_bytes(r -> (oracle(out, r, cold); oracle(out, r, chart)), points) <= own
        # The transition itself still allocates: ReactiveKernels' nonallocating preparation runs the chart's tuple-valued
        # and nesting `@traceable` helpers (`few_parts`, `few_to_model`, `few_cotangents`, ...) natively (ReactiveKernels
        # snag `prepare-nonalloc-131b52fd`).
        @test_broken own == 0

        # New numbers in the same vector take effect at once, and are unpacked once.
        moved = copy(chart)
        before = oracle(out, points[1], moved)
        moved[2] = 1.0
        fresh = ext.NativeFrameOracle(P.segment_online_nuts(t; family, max_depth = 3).frame)
        want, gw = fresh(similar(out), points[1], moved), similar(out)
        fresh(gw, points[1], moved)
        @test oracle(out, points[1], moved) == want != before
        @test out == gw
        @test warmed_bytes(r -> oracle(out, r, moved), points) <= own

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
        @test warmed_bytes(r -> (oracle(out, r, chart); oracle2(out2, r, cold)), points) <= own
        @test (points, chart, cold) == frozen
    end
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
        tree = ext.nuts_advance_state(zeros(d), 3; rule = n.rule)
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
