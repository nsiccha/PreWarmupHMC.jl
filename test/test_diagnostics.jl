# ReactiveKernelMethods' ESS and R-hat, which end a run, and its Pareto smoothing, which weighs carried draws, against
# recorded values of MCMCDiagnosticTools, NumPyro and arviz-stats: a version whose estimators give other numbers would end runs at other
# draws. Needs no Python and no model.
using Test
using PreWarmupHMC, ReactiveKernels, ReactiveKernelMethods

isdefined(@__MODULE__, :DIAGNOSTICS_REFERENCE) || include("diagnostics_reference.jl")
isdefined(@__MODULE__, :PSIS_REFERENCE) || include("psis_reference.jl")

@testset "ESS, R-hat and PSIS against MCMCDiagnosticTools, NumPyro and arviz-stats" begin
    # a NaN must be a NaN; else relative to the larger of 1 and the value
    agrees(got, want) = isnan(want) ? isnan(got) : abs(got - want) <= 1e-9 * max(1.0, abs(want))
    # numpy's min (NaN if any is) and nanmax over the coordinates, as the look reports them
    lowest(x) = any(isnan, x) ? NaN : minimum(x)
    highest(x) = all(isnan, x) ? NaN : maximum(filter(!isnan, x))

    @testset "$(case.name)" for case in DIAGNOSTICS_REFERENCE
        m, n, coordinates = case.chains, case.draws, case.coordinates
        V = [reference_draws(c.kind, m, n, c.seed) for c in coordinates]
        for (v, c) in zip(V, coordinates)
            got = coordinate_ess_rhat(v, m, n)
            @test all(agrees.(got, (c.bulk, c.tail, c.rhat)))
        end
        # the same draws in the entries' store, with a chain that does not count and room past the draws, both NaN:
        # reading either would make `finite` false
        capacity = n + 3
        KS = fill(NaN, length(V), capacity * (m + 1))
        counted = [c != 2 for c in 1:m+1]
        for (k, c) in enumerate(findall(counted)), (j, v) in enumerate(V)
            KS[j, (c-1)*capacity+1:(c-1)*capacity+n] .= view(v, (k-1)*n+1:k*n)
        end
        bulk, tail, rhat, finite = worst_ess_rhat(KS, counted, n)
        @test finite
        @test agrees(bulk, lowest([c.bulk for c in coordinates])) && agrees(tail, lowest([c.tail for c in coordinates]))
        @test agrees(rhat, highest([c.rhat for c in coordinates]))
    end

    @testset "short chains can give R-hat before they give ESS" begin
        ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
        for n in 8:10
            v = reference_draws(:normal, 4, n, 101)
            bulk, tail, rhat, finite = worst_ess_rhat(reshape(v, 1, :), trues(4), n)
            @test finite && isfinite(rhat)
            @test (isnan(bulk), isnan(tail)) == (n < 10, n < 10)
            @test ext.online_ess_reached(bulk, tail, rhat, 1.0, Inf) == (n == 10)
            @test ext.online_ess_progress(bulk, tail, 1.0) == (n == 10 ? 1.0 : 0.0)
        end
    end

    @testset "PSIS, $(ref.name)" for ref in PSIS_REFERENCE
        n = length(ref.lr)
        lw, k = psis_log_weights([ref.lr; zeros(5)], n)      # five entries past the draws, not read
        @test abs(k - ref.k) <= 1e-12 && maximum(abs.(lw[1:n] .- ref.lw)) <= 1e-12
        @test all(==(-Inf), lw[n+1:end])
    end
end
