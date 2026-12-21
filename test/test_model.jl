if Base.find_package("Treebars") !== nothing
    import Treebars
end

@testset "a ReactiveKernelsPPL model with its cells" begin
    plan, built = toy_model()
    cells = (x = (location = :m, log_scale = :x_ls, target = 1.0),)
    t = Target(built, plan; cells)
    d, J = length(t.names), length(TOY_Y)
    @test d == J + 2
    @test length(t.effects) == J
    @test t.names[t.shared] == ["m", "s"]
    @test t.names[t.effects] == ["x.$j" for j in 1:J]
    @test t.form == ones(J)

    u = collect(range(-0.4, 0.6; length = d))
    g = zeros(d)
    lp = t.density(g, u)
    @test isfinite(lp)
    @test g ≈ numerical_gradient(x -> t.density(zeros(d), x), u) rtol = 1e-6

    # the prior location is m; the prior log scale is log s, which is the model's own coordinate for s
    im, is = findfirst(==("m"), t.names), findfirst(==("s"), t.names)
    mu, ls = zeros(J), zeros(J)
    t.prior(mu, ls, u)
    @test mu == fill(u[im], J)
    @test ls ≈ fill(u[is], J)
    cmu, cls = collect(1.0:J), collect(0.5:0.5:J/2)
    out = fill(NaN, d)
    @test t.prior(mu, ls, u) == 0
    t.pullback(out, u, cmu, cls, 7.0)
    @test out[im] ≈ sum(cmu)
    @test out[is] ≈ sum(cls)
    @test all(iszero, out[t.effects])

    # a constant location, and what is refused
    constant = Target(built, plan; cells = (x = (location = 0.5, log_scale = :x_ls, target = 1.0),))
    constant.prior(mu, ls, u)
    @test mu == fill(0.5, J)
    @test_throws ArgumentError Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls),))
    @test_throws ArgumentError Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 0.5),))
    @test_throws ArgumentError Target(built, plan; cells, noise_log_scale = :x)

    # a coupled cell: the data hold its effects only in combination, and the entries' default chart is the
    # few-directions one; cells are not coupled unless they say so
    @test t.coupled == falses(J) && PreWarmupHMC.default_family(t) == PreWarmupHMC.EffectChartFamily()
    coupled = Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 1.0, coupled = true),))
    @test coupled.coupled == trues(J) && PreWarmupHMC.default_family(coupled) == PreWarmupHMC.FewChartFamily(8)
    @test coupled.effects == t.effects && coupled.form == t.form
    # `coupled` is true or false (Target's docstring)
    @test_throws ArgumentError Target(built, plan; cells = (x = (location = :m, log_scale = :x_ls, target = 1.0, coupled = 1),))

    # a declared noise scale: its logarithm and how it moves with the coordinates
    plan, built = toy_noisy_model()
    noisy = Target(built, plan; cells, noise_log_scale = :sigma_ls)
    @test noisy.names[noisy.shared] == ["m", "s", "sigma"]
    v = collect(range(-0.4, 0.6; length = length(noisy.names)))
    @test noisy.prior(mu, ls, v) ≈ v[3]
    out = fill(NaN, length(noisy.names))
    noisy.pullback(out, v, zeros(J), zeros(J), 2.5)
    @test out ≈ [0.0, 0.0, 2.5, zeros(J)...]
end

ReactiveKernels.@traceable function _test_model_vec_lin(a, w, b)
    out = zeros(length(w))
    for k in 1:length(w)
        out[k] = a * w[k] + b[k]
    end
    out
end

ReactiveKernels.@traceable function _test_model_mat_lin(a, W, B)
    a .* W .+ B
end

ReactiveKernels.@traceable function _test_model_mat_transpose(M)
    nr, nc = size(M, 1), size(M, 2)
    out = zeros(nc, nr)
    for c in 1:nc
        for r in 1:nr
            out[c, r] = M[r, c]
        end
    end
    out
end

@testset "multi-dimensional and plate-member cell endpoints" begin
    as_plan(b) = b isa ReactiveKernelsPPL.StructuralPlan ? b : bind_data(b)

    # 1. Top-level 2D Matrix endpoints (read in Julia's column-major order).
    top_mat = @rkppl begin
        mu ~ Normal(0.0, 1.0)
        sigma ~ Exponential(1.0)
        loc_m = _test_model_mat_lin(mu, Wloc, Bloc)
        ls_m = _test_model_mat_lin(log(sigma), Wls, Bls)
        z[1:r, 1:c] .~ Normal(0.0, 1.0)
        eta = loc_m + exp.(ls_m) .* z
        y ~ Normal(sum(eta), 0.5)
    end
    Wloc = [0.2 0.7 1.1; -0.3 0.5 0.9]
    Bloc = [0.1 0.2 0.3; 0.4 0.5 0.6]
    Wls  = [0.4 0.6 0.8; 0.3 0.9 1.2]
    Bls  = [-0.1 0.0 0.1; 0.2 -0.2 0.05]
    ptop = as_plan(top_mat(; r = 2, c = 3, Wloc, Bloc, Wls, Bls) | (; y = 0.1))
    btop = build_kernel(ptop)
    t_top = Target(btop, ptop; cells = (; z = (; location = :loc_m, log_scale = :ls_m, target = 0.0)))
    u_top = collect(range(-0.3, 0.4; length = length(t_top.names)))
    mu_top, ls_top = zeros(6), zeros(6)
    @test t_top.prior(mu_top, ls_top, u_top) == 0.0
    q_top = ReactiveKernelsPPL.prepare_query(btop, ptop, (:loc_m, :ls_m))
    want_loc_m, want_ls_m = Base.invokelatest(q_top, u_top)
    @test mu_top ≈ vec(want_loc_m) && ls_top ≈ vec(want_ls_m)
    cmu_top, cls_top = collect(1.0:6.0), collect(-0.5:0.3:1.0)
    pb_top = fill(NaN, length(u_top))
    t_top.pullback(pb_top, u_top, cmu_top, cls_top, 0.0)
    @test all(iszero, pb_top[t_top.effects])
    @test pb_top ≈ numerical_gradient(x -> begin
        m_, l_ = zeros(6), zeros(6)
        t_top.prior(m_, l_, x)
        dot(cmu_top, m_) + dot(cls_top, l_)
    end, u_top) rtol = 1e-5 atol = 1e-6

    # 2. Plate-member Vector{Vector{Float64}}: ks=[1,1], ragged ks=[3,4], shared loc==ls, explicit plate centre_features.
    plate_vec = @rkppl begin
        @plate for i in 1:length(ks)
            mu[i] ~ Normal(0.0, 1.0)
            sigma[i] ~ Exponential(1.0)
            loc_vec[i] = _test_model_vec_lin(mu[i], wloc[i], bloc[i])
            ls_vec[i] = _test_model_vec_lin(log(sigma[i]), wls[i], bls[i])
            feat_vec[i] = _test_model_vec_lin(mu[i] * mu[i], wloc[i], bls[i])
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

    # Single-entry-per-member plate: length(v) == length(block) == 2, must still unpack per member.
    p11 = as_plan(plate_vec(; mk_pv([1, 1])...) | (; y = [0.2, -0.3]))
    b11 = build_kernel(p11)
    t11 = Target(b11, p11; cells = (; z = (; location = :loc_vec, log_scale = :ls_vec, target = 0.0)))
    u11 = collect(range(-0.3, 0.4; length = length(t11.names)))
    mu11, ls11 = zeros(2), zeros(2)
    @test t11.prior(mu11, ls11, u11) == 0.0
    q11 = ReactiveKernelsPPL.prepare_query(b11, p11, (:loc_vec, :ls_vec))
    wloc11, wls11 = Base.invokelatest(q11, u11)
    @test mu11 ≈ reduce(vcat, wloc11) && ls11 ≈ reduce(vcat, wls11)
    pb11 = fill(NaN, length(u11))
    t11.pullback(pb11, u11, [1.2, -0.7], [0.4, 0.9], 0.0)
    @test pb11 ≈ numerical_gradient(x -> begin
        m_, l_ = zeros(2), zeros(2)
        t11.prior(m_, l_, x)
        dot([1.2, -0.7], m_) + dot([0.4, 0.9], l_)
    end, u11) rtol = 1e-5 atol = 1e-6

    # Ragged ks=[3,4], shared endpoint, and explicit plate centre_features.
    p34 = as_plan(plate_vec(; mk_pv([3, 4])...) | (; y = [0.2, -0.3]))
    b34 = build_kernel(p34)
    cells_pv = (; z = (; location = :loc_vec, log_scale = :ls_vec, target = 0.0,
                         coupled = true, centre_candidates = :none, centre_features = (:feat_vec,)))
    t34 = Target(b34, p34; cells = cells_pv)
    d34, J34 = length(t34.names), length(t34.effects)
    @test J34 == 7 && PreWarmupHMC.centre_width(t34) == 1
    u34 = collect(range(-0.35, 0.45; length = d34))
    mu34, ls34 = zeros(J34), zeros(J34)
    @test t34.prior(mu34, ls34, u34) == 0.0
    q34 = ReactiveKernelsPPL.prepare_query(b34, p34, (:loc_vec, :ls_vec, :feat_vec))
    wloc34, wls34, wfeat34 = Base.invokelatest(q34, u34)
    @test mu34 ≈ reduce(vcat, wloc34) && ls34 ≈ reduce(vcat, wls34)
    cmu34, cls34 = collect(range(-1.0, 1.4; length = J34)), collect(range(0.2, 1.5; length = J34))
    pb34 = fill(NaN, d34)
    t34.pullback(pb34, u34, cmu34, cls34, 0.0)
    @test all(iszero, pb34[t34.effects])
    @test pb34 ≈ numerical_gradient(x -> begin
        m_, l_ = zeros(J34), zeros(J34)
        t34.prior(m_, l_, x)
        dot(cmu34, m_) + dot(cls34, l_)
    end, u34) rtol = 1e-5 atol = 1e-6

    F34 = zeros(J34, 1)
    t34.centres.values!(F34, u34)
    @test vec(F34) ≈ reduce(vcat, wfeat34)
    C34 = reshape(collect(range(-0.6, 1.1; length = J34)), J34, 1)
    pb_cf = fill(NaN, d34)
    t34.centres.pullback!(pb_cf, u34, C34)
    @test pb_cf ≈ numerical_gradient(x -> (F_ = zeros(J34, 1); t34.centres.values!(F_, x); sum(F_ .* C34)), u34) rtol = 1e-5 atol = 1e-6

    # Same plate endpoint used for both location and log_scale.
    t_same = Target(b34, p34; cells = (; z = (; location = :ls_vec, log_scale = :ls_vec, target = 0.0)))
    mu_s, ls_s = zeros(J34), zeros(J34)
    t_same.prior(mu_s, ls_s, u34)
    @test mu_s == ls_s && mu_s ≈ reduce(vcat, wls34)
    pb_s = zeros(d34)
    t_same.pullback(pb_s, u34, cmu34, cls34, 0.0)
    @test pb_s ≈ numerical_gradient(x -> begin
        m_, l_ = zeros(J34), zeros(J34)
        t_same.prior(m_, l_, x)
        dot(cmu34, m_) + dot(cls34, l_)
    end, u34) rtol = 1e-5 atol = 1e-6

    # Refusals: wrong total count, swapped member shapes, and non-scalar noise_log_scale.
    @test_throws ArgumentError Target(b34, p34; cells = (; z = (; location = :loc_vec, log_scale = :bad_len, target = 0.0)))
    @test_throws ArgumentError Target(b34, p34; cells = (; z = (; location = :loc_vec, log_scale = :bad_swap, target = 0.0)))
    @test_throws ArgumentError Target(b34, p34; cells = (; z = (; location = :loc_vec, log_scale = :ls_vec, target = 0.0)),
                                      noise_log_scale = :ls_vec)

    # 3. Plate-member Vector{Matrix{Float64}}: distinct entries (member + column-major order),
    #    per-member Vector for (r, 1) matrix latent, and transposed-member refusal.
    plate_mat = @rkppl begin
        @plate for i in 1:length(rs)
            mu[i] ~ Normal(0.0, 1.0)
            sigma[i] ~ Exponential(1.0)
            loc_mat[i] = _test_model_mat_lin(mu[i], Wloc[i], Bloc[i])
            ls_mat[i] = _test_model_mat_lin(log(sigma[i]), Wls[i], Bls[i])
            bad_transp[i] = _test_model_mat_transpose(ls_mat[i])
            vec_1col[i] = _test_model_vec_lin(mu[i], Wvec[i], Bvec[i])
            z[i][1:rs[i], 1:cs[i]] .~ Normal(0.0, 1.0)
            eta[i] = loc_mat[i] + exp.(ls_mat[i]) .* z[i]
            y[i] ~ Normal(sum(eta[i]), 0.5)
        end
    end
    mk_pm(rs, cs) = (; rs, cs,
        Wloc = [reshape([0.3 + 0.17 * j + 0.2 * i for j in 1:(r * c)], r, c) for (i, (r, c)) in enumerate(zip(rs, cs))],
        Bloc = [reshape([0.05 * j - 0.1 * i for j in 1:(r * c)], r, c) for (i, (r, c)) in enumerate(zip(rs, cs))],
        Wls  = [reshape([0.5 + 0.11 * j + 0.1 * i for j in 1:(r * c)], r, c) for (i, (r, c)) in enumerate(zip(rs, cs))],
        Bls  = [reshape([-0.15 + 0.04 * j + 0.02 * i for j in 1:(r * c)], r, c) for (i, (r, c)) in enumerate(zip(rs, cs))],
        Wvec = [[0.4 + 0.19 * j + 0.15 * i for j in 1:r] for (i, r) in enumerate(rs)],
        Bvec = [[0.03 * j - 0.08 * i for j in 1:r] for (i, r) in enumerate(rs)])
    ppm = as_plan(plate_mat(; mk_pm([3, 2], [2, 3])...) | (; y = [0.2, -0.3]))
    bpm = build_kernel(ppm)
    tpm = Target(bpm, ppm; cells = (; z = (; location = :loc_mat, log_scale = :ls_mat, target = 0.0)))
    dpm, Jpm = length(tpm.names), length(tpm.effects)
    @test Jpm == 12
    upm = collect(range(-0.3, 0.4; length = dpm))
    mupm, lspm = zeros(Jpm), zeros(Jpm)
    @test tpm.prior(mupm, lspm, upm) == 0.0
    qpm = ReactiveKernelsPPL.prepare_query(bpm, ppm, (:loc_mat, :ls_mat))
    wloc_pm, wls_pm = Base.invokelatest(qpm, upm)
    @test mupm ≈ reduce(vcat, vec.(wloc_pm)) && lspm ≈ reduce(vcat, vec.(wls_pm))
    cmupm, clspm = collect(range(-1.1, 1.3; length = Jpm)), collect(range(0.1, 1.6; length = Jpm))
    pbpm = fill(NaN, dpm)
    tpm.pullback(pbpm, upm, cmupm, clspm, 0.0)
    @test pbpm ≈ numerical_gradient(x -> begin
        m_, l_ = zeros(Jpm), zeros(Jpm)
        tpm.prior(m_, l_, x)
        dot(cmupm, m_) + dot(clspm, l_)
    end, upm) rtol = 1e-5 atol = 1e-6
    @test_throws ArgumentError Target(bpm, ppm; cells = (; z = (; location = :loc_mat, log_scale = :bad_transp, target = 0.0)))

    ppm1 = as_plan(plate_mat(; mk_pm([3, 2], [1, 1])...) | (; y = [0.2, -0.3]))
    bpm1 = build_kernel(ppm1)
    tpm1 = Target(bpm1, ppm1; cells = (; z = (; location = :vec_1col, log_scale = :ls_mat, target = 0.0)))
    mu1, ls1 = zeros(5), zeros(5)
    u1 = collect(range(-0.2, 0.3; length = length(tpm1.names)))
    @test tpm1.prior(mu1, ls1, u1) == 0.0
    q1 = ReactiveKernelsPPL.prepare_query(bpm1, ppm1, (:vec_1col, :ls_mat))
    w1_loc, w1_ls = Base.invokelatest(q1, u1)
    @test mu1 ≈ reduce(vcat, w1_loc) && ls1 ≈ reduce(vcat, vec.(w1_ls))

    # 4. Early validation: invalid cells/endpoints/effect reads refuse before density or gradient compilation.
    if Base.find_package("Treebars") !== nothing
        for (bad_cells, kw) in (
            ((; z = (; location = :loc_vec, log_scale = :bad_len, target = 0.0)), (;)),
            ((; z = (; location = :loc_vec, log_scale = :bad_swap, target = 0.0)), (;)),
            ((; z = (; location = :loc_vec, log_scale = :ls_vec, target = 0.5)), (;)),
            ((; z = (; location = :loc_vec, log_scale = :ls_vec, target = 0.0, coupled = 1)), (;)),
            ((; z = (; location = :z, log_scale = :ls_vec, target = 0.0)), (;)),
            ((; z = (; location = :loc_vec, log_scale = :ls_vec, target = 0.0)), (; noise_log_scale = :ls_vec)),
        )
            root = Treebars.initialize_progress!(:state; description = "early-check")
            err = try
                Target(b34, p34; cells = bad_cells, progress = root, kw...)
                nothing
            catch e
                e
            end
            rendered = Treebars.render_text(root)
            Treebars.finalize_progress!(root)
            @test err isa ArgumentError
            @test !occursin("prepare the density program", rendered)
            @test !occursin("prepare its gradient", rendered)
        end
    end
end

# `progress`: a Treebars node shows the phases of what `Target` compiles, under that node, and changes no result.
if Base.find_package("Treebars") !== nothing
    @testset "a target shows the phases of its preparation" begin
        plan, built = toy_model()
        cells = (x = (location = :m, log_scale = :x_ls, target = 1.0),)
        plain = Target(built, plan; cells)
        root = Treebars.initialize_progress!(:state; description = "host")
        shown = Target(built, plan; cells, prepare = true, progress = root)
        @test plain.density.sampler === nothing && shown.density.sampler !== nothing
        rows = split(Treebars.render_text(root), '\n')
        row(label) = findfirst(contains(label), rows)
        depth(label) = first(findfirst(r"[·▶✓↺✗⊘]", rows[row(label)]))
        mine = ("prepare the density program", "prepare its gradient", "prepare the query program", "prepare its derivative")
        @test issorted(map(row, mine)) && allequal(map(depth, mine)) && depth(first(mine)) > depth("host")
        # ReactiveKernels' own phases, the native compile among them, under the gradient's
        compile = "prepare, compile and check the derivative"
        @test row("prepare its gradient") < row(compile) < row("prepare the query program")
        @test depth(compile) > depth("prepare its gradient")
        Treebars.finalize_progress!(root)

        d, J = length(plain.names), length(plain.effects)
        u = collect(range(-0.4, 0.6; length = d))
        g, h = zeros(d), zeros(d)
        @test shown.density(g, u) == plain.density(h, u) && g == h
        out, want = zeros(d), zeros(d)
        shown.pullback(out, u, ones(J), ones(J), 1.0)
        plain.pullback(want, u, ones(J), ones(J), 1.0)
        @test out == want && shown.names == plain.names
    end
end
