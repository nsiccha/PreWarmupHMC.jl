using Test, LinearAlgebra
using PreWarmupHMC, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelMethods

# Without Enzyme's pool for saved references the plate kernel itself can
# allocate. Measure it separately to check the centre wrapper adds nothing.
function plate_reverse_cost(pb, out, seed, x)
    ReactiveKernels.ad_value_and_pullback!(pb, out, seed, x)
    bytes = @allocated ReactiveKernels.ad_value_and_pullback!(pb, out, seed, x)
    count = @allocations ReactiveKernels.ad_value_and_pullback!(pb, out, seed, x)
    bytes, count
end

function check_column_storage(f::F, out, x, args::Vararg{Any,N}; plate_reverse = false) where {F,N}
    enzyme = PreWarmupHMC.Enzyme
    pooled = isdefined(enzyme, :has_dogfood_repair) && enzyme.has_dogfood_repair(:tracked_tape_pool)
    # Warm the buffered program and its reuse path on two nearby points.
    y = x .+ 0.1
    f(out, y, args...)
    f(out, x, args...)
    for point in (y, x)
        bytes = @allocated f(out, point, args...)
        count = @allocations f(out, point, args...)
        # Both plate queries here return two vectors of vectors. Their
        # pullbacks leave the corresponding seeds in the two buffers.
        expected = plate_reverse && !pooled ?
            Base.invokelatest(plate_reverse_cost, f.prepared, similar(out), f.buffers, point) : (0, 0)
        @test bytes == first(expected)
        @test count == last(expected)
    end
end

@testset "column scatter and gather reuse their storage" begin
    P = PreWarmupHMC
    block = P.centre_column_positions(2, [2, 0, 1], 3, 2)
    @test block == [5, 6, 10]
    vals = [[1.0, 2.0], Float64[], [3.0]]
    buf = P._centre_buffer(vals)
    F = zeros(11, 1)
    for pass in 1:3
        scatter = @allocated P._spread_centre!(F, block, 1, vals, false)
        gather = @allocated P._gather_centre!(buf, F, block, 1, vals, false)
        @test findall(!iszero, vec(F)) == block
        @test buf == pass .* vals
        if pass > 1
            @test scatter == gather == 0
        end
    end
end

# One prior per matrix. The feature for the second column has zero first
# derivatives at the origin, but still has to put column one first.
const MATRIX_CENTRE = @rkppl begin
    a ~ Normal(0.0, 1.0)
    z[1:n, 1:k] .~ Normal(0.0, 1.0)
    cross2 = a .* z[:, 1]
    own2 = a .* z[:, 2]
    cross3 = own2 .+ z[:, 1]
    bad_prior = sum(z)
    wrong = fill(a, n + 1)
    y ~ Normal(sum(z) + sum(cross2) + sum(own2), 1.0)
end

const SEPARATE_CENTRES = @rkppl begin
    a ~ Normal(0.0, 1.0)
    left[1:n] .~ Normal(0.0, 1.0)
    right[1:n] .~ Normal(0.0, 1.0)
    cross2 = a .* left
    own2 = a .* right
    y ~ Normal(sum(left) + sum(right) + sum(cross2) + sum(own2), 1.0)
end

const PLATE_MATRIX_CENTRE = @rkppl begin
    a ~ Normal(0.0, 1.0)
    @plate for i in eachindex(ns)
        z[i][1:ns[i], 1:k] .~ Normal(0.0, 1.0)
        f[i] = a .* w[i]
        h[i] = a .* w[i] .+ w[i]
        cross2[i] = a .* z[i][:, 1]
        cross3[i] = a .* z[i][:, 2] .+ z[i][:, 1]
        wrong[i] = fill(a, ns[length(ns) - i + 1])
        y[i] ~ Normal(sum(z[i]) + sum(cross2[i]) + sum(cross3[i]), 1.0)
    end
end

@testset "one matrix prior with column-local centres" begin
    P = PreWarmupHMC
    ext = Base.get_extension(P, :PreWarmupHMCReactiveKernelMethodsExt)
    asplan(b) = b isa ReactiveKernelsPPL.StructuralPlan ? b : bind_data(b)
    dense(n, k = 2) = asplan(MATRIX_CENTRE(; n, k) | (; y = 0.1))
    plate(ns, k = 3) = asplan(PLATE_MATRIX_CENTRE(; ns, k, w = [collect(1.0:n) for n in ns]) |
                       (; y = zeros(length(ns))))
    plain = (; location = 0.0, log_scale = 0.0, target = 0.0)
    feature(name) = (; centre_features = (name,))
    second, third = feature(:cross2), feature(:cross3)
    split(cols...) = merge(plain, (; columns = cols))
    cells = (; z = split((;), second))
    pcells = (; z = split((;), second, third))
    plan, pplan = dense(3), dense(3, 3)
    built, pbuilt = build_kernel(plan), build_kernel(pplan)
    rp = plate([2, 4, 1])
    rb = build_kernel(rp)
    levels = [[1, 2, 3], [4, 5, 6]]
    plevels = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    rlevels = [[1, 2, 7, 8, 9, 10, 19], [3, 4, 11, 12, 13, 14, 20], [5, 6, 15, 16, 17, 18, 21]]

    # Check the model graph itself, separately from the ownership projection.
    for (b, p, f, cols) in ((built, plan, :cross2, levels[1]), (pbuilt, pplan, :cross2, plevels[1]),
                             (pbuilt, pplan, :cross3, [plevels[1]; plevels[2]]),
                             (rb, rp, :cross2, rlevels[1]), (rb, rp, :cross3, [rlevels[1]; rlevels[2]]))
        q = ReactiveKernelsPPL.prepare_query(b, p, (f,))
        for u in (zeros(b.layout.total), fill(0.4, b.layout.total))
            @test ReactiveKernels.partition_footprint(q, u).unconstrained == sort([1; cols .+ 1])
        end
    end

    # As for separate cells, Target requires a known acyclic order and
    # shared-only prior reads. A column's shape must match every member.
    @test_throws ArgumentError P.centre_levels([:z], [(:cross2,)], [:whole])
    for builder in (Target, P.online_rkppl_model)
        @test_throws ArgumentError builder(built, plan; cells = (; a = split((;))))
        for z in (split(), split((;)), split((;), (; location = :a)), split((;), feature(:wrong)),
                  split((;), (; centre_features = (:cross2, :cross2))),
                  split((;), feature(:own2)), split(feature(:own2), second),
                  merge(cells.z, (; centre_features = (:a,))), merge(cells.z, (; log_scale = :bad_prior)))
            @test_throws ArgumentError builder(built, plan; cells = (; z))
        end
        @test_throws ArgumentError builder(pbuilt, pplan; cells = (; z = split((;), feature(:wrong), third)))
        @test_throws ArgumentError builder(rb, rp; cells = (; z = split(second, (;), third)))
    end

    t = Target(built, plan; cells)
    pt = Target(pbuilt, pplan; cells = pcells)
    ragged = Target(rb, rp; cells = pcells)
    model = P.online_rkppl_model(built, plan; cells)
    pmodel = P.online_rkppl_model(pbuilt, pplan; cells = pcells)
    rmodel = P.online_rkppl_model(rb, rp; cells = pcells)
    # A different width can leave the packed dimension unchanged.
    @test_throws ArgumentError P.online_rkppl_data(model, dense(2, 3))
    sp = asplan(SEPARATE_CENTRES(; n = 3) | (; y = 0.1))
    control = Target(build_kernel(sp), sp; cells = (; left = plain, right = merge(plain, second)))
    @test control.centres.levels == t.centres.levels == levels
    @test pt.centres.levels == plevels

    # A preceding whole site shifts the positions of both columns. Both
    # the site and the first column are needed before cross2 can be read.
    mixed = (; a = plain, z = cells.z)
    mixed_model = P.online_rkppl_model(built, plan; cells = mixed)
    @test Base.invokelatest(mixed_model.chart_levels.prepared, mixed_model.data) ==
          ([1, 2, 3, 4], [5, 6, 7])
    repeated = Target(built, plan; cells = (; z = split(feature(:a), feature(:a))))
    for scale in (1.0, -0.5)
        g = zeros(7)
        repeated.centres.pullback!(g, zeros(7), fill(scale, 6, 1))
        @test g == [6scale; zeros(6)]
    end

    for (target, m, b, p, expected) in ((t, model, built, plan, levels), (pt, pmodel, pbuilt, pplan, plevels),
                                         (ragged, rmodel, rb, rp, rlevels))
        unchanged = Target(b, p; cells = (; z = plain))
        @test target.names == m.names == unchanged.names
        @test target.effects == m.effects == unchanged.effects
        @test target.form == m.form == unchanged.form
        @test target.coupled == m.coupled == unchanged.coupled
        @test target.shared == m.shared == unchanged.shared == [1]
        @test target.centres.levels == expected
        @test P.default_family(target) == P.default_family(m) == P.FewChartFamily(0, 1, length(expected))
        @test Base.invokelatest(m.chart_levels.prepared, m.data) == Tuple(expected)
        J, d = length(target.effects), length(target.names)
        x = collect(range(-0.2, 0.6; length = d))
        g, g0 = zeros(d), zeros(d)
        lp = target.density(g, x)
        @test lp ≈ unchanged.density(g0, x) && g ≈ g0
        lpm, gm = Base.invokelatest(m.density.prepared, x, m.data)
        @test lpm ≈ lp && gm ≈ g

        F, C = zeros(J, 1), reshape(collect(1.0:J), J, 1)
        check_column_storage(target.centres.values!, F, x)
        check_column_storage(target.centres.pullback!, g, x, C; plate_reverse = target === ragged)
        @test Base.invokelatest(m.features.prepared, x, m.data) ≈ F
        @test Base.invokelatest(m.feature_pullback.prepared, x, C, m.data) ≈ g
        if target === t
            F0 = similar(F)
            control.centres.values!(F0, x)
            control.centres.pullback!(g0, x, C)
            @test F ≈ F0 && g ≈ g0
            @test lp ≈ control.density(g0, x) && g0 ≈ gm
        end

        chart = ext.FewChart(fill(0.3, J), zeros(J, 0), zeros(J), zeros(J, 1), zeros(1), ones(1, 1), fill(0.4, J, 1))
        methods = ext.few_methods(target; directions = 0, rows = 32)
        mapped = ext.few_frame(methods, chart, x)
        @test ext.few_inverse(methods, chart, mapped.x) ≈ x atol = 2e-12
        if target === t
            reference = ext.few_methods(control; directions = 0, rows = 32)
            other = ext.few_frame(reference, chart, x)
            @test mapped.x ≈ other.x && mapped.f ≈ other.f && mapped.g ≈ other.g
            @test ext.few_inverse(reference, chart, mapped.x) ≈ x atol = 2e-12
        end
        v = collect(range(0.7, -0.5; length = d))
        score(h) = ext.few_frame(methods, chart, x .+ h .* v).f
        @test dot(mapped.g, v) ≈ (score(1e-6) - score(-1e-6)) / 2e-6 rtol = 2e-6
    end

    # Run each compiled graph on a new binding, using one slot for both cross terms.
    for (m, p, cols) in ((model, dense(2), ([1, 2], [3, 4])),
                         (pmodel, dense(2, 3), ([1, 2], [3, 4], [5, 6])),
                         (rmodel, plate([3, 1]), ([1, 2, 3, 10], [4, 5, 6, 11], [7, 8, 9, 12])))
        data = P.online_rkppl_data(m, p)
        @test Base.invokelatest(m.chart_levels.prepared, data) == cols
        J = sum(length, cols)
        u = collect(range(0.2, 0.8; length = J + 1))
        a, z = u[1], u[2:end]
        C = reshape(collect(1.0:J), J, 1)
        F, dz = zeros(J, 1), zeros(J)
        F[cols[2], 1] = a .* z[cols[1]]
        dz[cols[1]] = a .* C[cols[2]]
        da = dot(z[cols[1]], C[cols[2]])
        if length(cols) == 3
            F[cols[3], 1] = a .* z[cols[2]] .+ z[cols[1]]
            dz[cols[1]] .+= C[cols[3]]
            dz[cols[2]] = a .* C[cols[3]]
            da += dot(z[cols[2]], C[cols[3]])
        end
        @test Base.invokelatest(m.features.prepared, u, data) ≈ F
        @test Base.invokelatest(m.feature_pullback.prepared, u, C, data) ≈ [da; dz]
    end

    # The lengths and number of members of this plate can change. One
    # column occupies disjoint runs, and the two predictors share a slot.
    rc = (; a = plain, z = split((;), feature(:f), feature(:h)))
    for builder in (Target, P.online_rkppl_model)
        @test_throws ArgumentError builder(rb, rp; cells = (; z = cells.z))
        @test_throws ArgumentError builder(rb, rp; cells = (; z = split((;), feature(:wrong), (;))))
    end
    rt = Target(rb, rp; cells = rc)
    rm = P.online_rkppl_model(rb, rp; cells = rc)
    @test_throws ArgumentError P.online_rkppl_data(rm, plate([3, 1], 2))
    offered = (; z = merge(rc.z, (; coupled = true, centre_candidates = (:a,))))
    choices = P.online_rkppl_model(rb, rp; cells = offered)
    @test choices.centre_sites == Tuple(Symbol("z[:,", j, "]") for j in 1:3)
    for (p, cols) in ((rp, ([2, 3, 8, 9, 10, 11, 20], [4, 5, 12, 13, 14, 15, 21], [6, 7, 16, 17, 18, 19, 22])),
                      (plate([3, 1]), ([2, 3, 4, 11], [5, 6, 7, 12], [8, 9, 10, 13])))
        data = P.online_rkppl_data(rm, p)
        expected = ([1], vcat(cols...))
        @test Base.invokelatest(rm.chart_levels.prepared, data) == expected
        d = sum(length, expected)
        u = collect(range(0.3, 0.8; length = d))
        C = reshape(collect(1.0:d), d, 1)
        w = vcat(data.w...)
        F, g = zeros(d, 1), zeros(d)
        F[cols[2], 1] = u[1] .* w
        F[cols[3], 1] = (u[1] + 1) .* w
        g[1] = dot(w, C[cols[2]] + C[cols[3]])
        @test Base.invokelatest(rm.features.prepared, u, data) ≈ F
        @test Base.invokelatest(rm.feature_pullback.prepared, u, C, data) ≈ g
        owners = zeros(d - 1)
        for (i, col) in enumerate(cols)
            owners[col .- 1] .= i
        end
        @test Base.invokelatest(choices.candidate_cells.prepared, reshape(u, 1, d), data) ==
              (owners, [0.0, 1.0, 1.0])
        if p === rp
            @test choices.centre_cells == owners
            @test rt.centres.levels == collect(expected)
            vals, grad = similar(F), similar(g)
            check_column_storage(rt.centres.values!, vals, u)
            check_column_storage(rt.centres.pullback!, grad, u, C; plate_reverse = true)
            @test vals ≈ F && grad ≈ g
        end
    end
end
