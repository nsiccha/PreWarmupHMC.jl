# The precompile workload (ext/precompile_workload.jl): its hand-written models have exact gradients and centre
# pullbacks, and the workload runs, so a change to the entries cannot leave it failing where only a fresh package
# image would show it.
using ReactiveKernelMethods

@testset "precompile workload" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    @test PreWarmupHMC.PRECOMPILE_WORKLOAD isa Bool
    x = [0.3, -0.2, 0.7, -0.4, 1.1]
    for (coupled, features) in ((false, false), (true, false), (true, true))
        t = ext.workload_target(; coupled, features)
        @test PreWarmupHMC.default_family(t) isa (coupled ? PreWarmupHMC.FewChartFamily : PreWarmupHMC.EffectChartFamily)
        @test PreWarmupHMC.centre_width(t) == (features ? 1 : 0)
        g = zeros(5)
        t.density(g, x)
        @test g ≈ numerical_gradient(y -> t.density(zeros(5), y), x) rtol = 1e-6
        if features
            c = reshape([0.5, -1.0, 2.0], 3, 1)
            weighted(y) = (out = zeros(3, 1); t.centres.values!(out, y); sum(c .* out))
            pb = zeros(5)
            t.centres.pullback!(pb, x, c)
            @test pb ≈ numerical_gradient(weighted, x) rtol = 1e-6 atol = 1e-9
        end
    end
    @test ext.precompile_workload() === nothing
end
