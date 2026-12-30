using ReactiveKernelsCpp
using Test, Random, PreWarmupHMC, ReactiveKernels, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

const REFIT_EXT = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)

# Emit just the effects refit. One compiled entry takes all column counts and masks.
@kernel refit_groups_point(xc, glik, LS, lambda, theta, w, grid, levels, ridge) = begin
    fit = REFIT_EXT.online_refit_effects(xc, glik, LS, lambda, theta, w, grid, levels, ridge)
    d = fit[1]
    beta = fit[2]
    rho = fit[3]
    loss = fit[4]
end

function refit_group_inputs(ids; masked = false)
    rng = Xoshiro(93)
    J = length(ids)
    xc, glik, theta = randn(rng, 9, J), randn(rng, 9, J), randn(rng, 9, 1)
    LS = [0.0001 * j * i for i in 1:9, j in ids]
    w = ones(9)
    if masked
        w[5] = 0
        LS[5, :] .= (1:J) ./ 100
    end
    (; xc, glik, LS, lambda = zeros(9), theta, w, grid = [0.0, 0.5, 1.0], levels = 3, ridge = 0.0)
end

function refit_individually(c)
    fits = map(axes(c.LS, 2)) do j
        REFIT_EXT.online_refit_effects(c.xc[:, j:j], c.glik[:, j:j], c.LS[:, j:j], c.lambda,
                                      c.theta, c.w, c.grid, c.levels, c.ridge)
    end
    (; d = reduce(vcat, first.(fits)), beta = reduce(vcat, getindex.(fits, 2)),
       rho = reduce(vcat, getindex.(fits, 3)), loss = reduce(vcat, last.(fits)))
end

@testset "varying scale groups" begin
    # Each worker gets 67 varying effects with more than 64 distinct scales.
    # Repeat an uncached scale, revisit a cached one, and mix in a constant.
    wide = refit_group_inputs([1:131; 65; 65; 1; 0])
    masked = refit_group_inputs(ones(Int, 65); masked = true)
    cases = (refit_group_inputs(1:64), refit_group_inputs(1:65), wide, masked)
    refs = map(refit_individually, cases)

    @testset "cache membership and order" begin
        live = masked.w .> 0
        order, nv, groups, counts = REFIT_EXT.online_group_varying_effects(masked.LS, live, falses(65))
        @test nv == counts[1] == 65
        @test all(==(1), groups)
        @test order == 1:65

        # A difference away from the three keys must still split a group.
        scales = copy(masked.LS)
        scales[3, 2:2:end] .+= 0.1
        @test REFIT_EXT.online_order_varying_effects(scales, live, falses(65)) == [1:2:65; 2:2:64]
        constant = vec(all(iszero, wide.LS; dims = 1))
        @test REFIT_EXT.online_order_varying_effects(wide.LS, trues(9), constant) == [1; 134; 2:133]
        _, nv, groups, counts = REFIT_EXT.online_group_varying_effects(wide.LS, trues(9), constant)
        @test nv == 134
        @test groups[1] == groups[134] == 1
        @test counts[1] == 2
        @test all(==(65), groups[65:133])
        @test counts[65] == 0
    end

    @testset "serial and two tasks" begin
        for (c, ref) in zip(cases, refs)
            for got in (REFIT_EXT.online_refit_effects(c...), REFIT_EXT.online_refit_effects_threaded(c..., 2))
                for (a, b) in zip(got, ref)
                    @test all(isapprox.(a, b; rtol = 1e-10, atol = 1e-12))
                end
            end
        end
    end

    @testset "portable C++" begin
        if Sys.which("clang++-21") === nothing && Sys.which("c++") === nothing
            @test_skip "needs a C++17 compiler"
        else
            isdefined(@__MODULE__, :with_compiled) || include(joinpath(@__DIR__, "..", "bench", "online_cpp_check.jl"))
            entry = ReactiveKernelMethods.compile_state_transition(refit_groups_point, REFIT_EXT.online_evaluate!,
                first(cases); hints = (; fit = Tuple(first(refs))), outputs = keys(first(refs)))
            source = string(ReactiveKernelMethods.cpp_source(entry))
            structs = abi_structs(source)
            with_compiled(source) do f
                for (c, ref) in zip(cases, refs)
                    out = abi_call(f, structs, c, map(size, ref))
                    for (name, b) in pairs(ref)
                        @test all(isapprox.(out[name], b; rtol = 1e-10, atol = 1e-12))
                    end
                end
            end
        end
    end
end
