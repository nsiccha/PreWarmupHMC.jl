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
