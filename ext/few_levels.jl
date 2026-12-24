# The few-directions chart in levels: where a cell's centre features read another cell's effects (`centre_levels`,
# src/target.jl), the read cell is charted first, and the reading cell's centre follows that cell's effects as they are
# mapped. Each level has its own chart of the effects given the shared values and the levels before it: its directions
# are a block of the columns of `UF` (`Kb` = min(directions, J) columns a level, the unused ones zero), fitted on that
# level's effects alone (`few_level_fit_put`). Nothing couples two levels' effects but the features, so no matrix
# of every effect against every other is formed.
#
# With `UF` block-diagonal across the levels, `A'A`, its Cholesky factor `Lg` and so the whole map of few_chart.jl are
# block-diagonal too: given the features, the joint map is every level's own map at once, and its log volume the sum of
# theirs (the Jacobian of the levels' map is block-triangular, its off-diagonal blocks being the features' reads). The
# same arithmetic therefore serves; what changes is where the features are read:
#
#   - from frame to model the features of level l read the effects of levels before l, which are mapped first: L
#     passes, the k-th reading the features at the point the (k-1)-th mapped (the first at the chart position `q`, as
#     with one level), each pass mapping every level and fixing one more;
#   - from model to frame the features are read at the model point `x` itself, which holds every level: one pass;
#   - the model's gradient `gx` sends a cotangent to the location of every level, and the features carry the part of
#     level l to the effects of the levels before it. The effects' total cotangent `xbar` solves
#     `xbar = gx + E(xbar)`, `E` the effects' part of the features' pullback of the location's cotangent, whose
#     powers vanish after L - 1 steps (it only ever moves cotangent to an earlier level): L passes of the cotangents,
#     each adding to `gx` the effects' part of the previous pass's pullback. The last pass gives the chart's gradient,
#     and its pullback's shared part the features' share of the shared values' gradient. The shared part of the
#     earlier passes and the effects' part of the last one are not used (`online_chart_gradient` reads the shared
#     part only).
#   - From frame gradient to model gradient (`model_rows`) the chart's gradient gives `xbar` in closed form at once, and
#     the model's gradient in the effects is `xbar` less `E(xbar)`: one pass.
#
# A target with one level keeps the kernels of few_chart.jl and few_family.jl; those of L levels are generated here,
# each once (`few_level_kernels`).

# `gx` with the effects' entries of `fp` added (a feature pullback's part that goes to earlier levels).
@traceable function few_effects_added(gx, fp, effects)
    out = copy(gx)
    for j in 1:length(effects)
        i = effects[j]
        out[i] = gx[i] + fp[i]
    end
    out
end

# Per row: `GX` with the effects' entries of `FP` added.
@traceable function few_effects_added_rows(GX, FP, effects)
    out = copy(GX)
    for b in 1:size(GX, 1)
        for j in 1:length(effects)
            i = effects[j]
            out[b, i] = GX[b, i] + FP[b, i]
        end
    end
    out
end

# Per row: `GXE` with the effects' entries of `FP` taken away.
@traceable function few_effects_less_rows(GXE, FP, effects)
    out = copy(GXE)
    for b in 1:size(GXE, 1)
        for j in 1:length(effects)
            i = effects[j]
            out[b, i] = GXE[b, i] - FP[b, i]
        end
    end
    out
end

# The model point of chart position `q` with the features `F` held (one pass from frame to model).
@traceable function few_point_at(q, mu, s, fe, theta, form, dl, UF, e, B, DF, F, effects)
    parts = few_parts(s, theta, dl, UF, few_feature_location(e, DF, F), B)
    way = few_to_model(q, mu, fe, form, parts[8], parts[3], parts[4], parts[5], effects)
    way[1]
end

# The columns `idx` of `M`.
@traceable function few_level_columns(M, idx)
    N = size(M, 1)
    n = length(idx)
    out = zeros(N, n)
    for b in 1:N
        for jj in 1:n
            out[b, jj] = M[b, idx[jj]]
        end
    end
    out
end

# The feature columns of the effects `idx` in rows `F` (a row's features of J effects: feature k of effect j in column
# (k - 1) J + j), in the same layout for those effects.
@traceable function few_level_feature_columns(F, idx, J)
    N = size(F, 1)
    n = length(idx)
    nf = div(size(F, 2), J)
    out = zeros(N, n * nf)
    for b in 1:N
        for k in 1:nf
            for jj in 1:n
                out[b, (k - 1) * n + jj] = F[b, (k - 1) * J + idx[jj]]
            end
        end
    end
    out
end

# The chart's numbers `acc` (dl, UF, e, B, ec, DF of every effect) with a level's fit `fit` (the same of its effects
# `idx`) written in: its directions in the columns after `offset`, its spread `ec` after the levels' before.
@traceable function few_level_put(acc, fit, idx, offset, features)
    dl = copy(acc[1])
    UF = copy(acc[2])
    e = copy(acc[3])
    B = copy(acc[4])
    DF = copy(acc[6])
    n = length(idx)
    p = size(B, 2)
    nf = size(DF, 2)
    K = size(fit[2], 2)
    for jj in 1:n
        j = idx[jj]
        dl[j] = fit[1][jj]
        e[j] = fit[3][jj]
        for k in 1:K
            UF[j, offset + k] = fit[2][jj, k]
        end
        for k in 1:p
            B[j, k] = fit[4][jj, k]
        end
        for k in 1:nf
            # Unused slots contain only zeros. Discard roundoff in their slopes when packing a level.
            # A small nonzero feature can carry a large slope, so the scale floor is no test for padding.
            used = size(features, 1) == 0  # compact slopes were checked before the IDs were added
            for b in 1:size(features, 1)
                used = used | (features[b, (k - 1) * n + jj] != 0.0)
            end
            DF[j, k] = ifelse(used, fit[6][jj, k], 0.0)
        end
    end
    m = length(acc[5])
    ec = zeros(m + K)
    for k in 1:m
        ec[k] = acc[5][k]
    end
    for k in 1:K
        ec[m + k] = fit[5][k]
    end
    (dl, UF, e, B, ec, DF)
end

# ---------------------------------------------------------------- the generated functions and kernels

const FEW_LEVEL_KERNELS = Dict{Tuple{Int,Bool},Any}()

# `few_effects_fit_features` level by level: the refit's kernel starts with `few_level_start` and adds one level a
# call (`few_level_fit_put`), each level's effects `idx` (positions among the effects) getting min(Kb, n) directions
# from their own range finder (`few_omega(n, ...)`, the same fixed key), in their block of Kb columns of `UF` from
# `offset` on, which has L Kb.
@traceable function few_level_start(Z, T, F, KL)
    J = size(Z, 2)
    nf = div(size(F, 2), J)
    (zeros(J), zeros(J, KL), zeros(J), zeros(J, size(T, 2)), zeros(0), zeros(J, nf))
end

@traceable function few_level_fit_put(acc, Z, G, S, T, F, w, Kb, idx, offset, ridge)
    J = size(Z, 2)
    n = length(idx)
    K = min(Kb, n)
    features = few_level_feature_columns(F, idx, J)
    fit = few_effects_fit_features(few_level_columns(Z, idx), few_level_columns(G, idx), few_level_columns(S, idx), T,
                                   features, w, few_omega(n, min(K + 8, n)), K, ridge)
    few_level_put(acc, fit, idx, offset, features)
end

# Keep the global candidate indices and trace offsets when fitting a level.
# Each cell lies in just one level, so the padded picks can be summed.
@traceable function few_level_start_candidates(Z, T, F, KL, counts, declared, slots)
    acc = few_level_start(Z, T, F, KL)
    cap = min(slots, size(acc[6], 2) - declared)
    (acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], zeros(length(counts) * cap))
end

@traceable function few_level_fit_candidates_put(acc, Z, G, S, T, F, w, Kb, idx, offset, chains, cells, counts,
                                                declared, slots, ridge)
    n = length(idx)
    K = min(Kb, n)
    features = few_level_feature_columns(F, idx, size(Z, 2))
    local_cells = zeros(n)
    for j in 1:n
        local_cells[j] = cells[idx[j]]
    end
    fit = few_effects_fit_candidates(few_level_columns(Z, idx), few_level_columns(G, idx), few_level_columns(S, idx),
                                     T, features, w, chains, local_cells, counts, declared, slots,
                                     few_omega(n, min(K + 8, n)), K, ridge)
    out = few_level_put(acc, fit, idx, offset, features)
    (out[1], out[2], out[3], out[4], out[5], out[6], acc[7] .+ fit[7])
end

# The statements of L - 1 passes from frame to model, from chart positions `Q` (rows) with the prior's `pr`: each reads
# the features at the point the last one mapped (`Q` first) and maps every row. Returns the statements and the name of
# the point the last pass mapped, at which the final features are read.
function few_level_forward_rows(L, Q, pr, tag, compact)
    body, at = Any[], Q
    (; intercept, slopes) = few_row_terms(compact)
    for k in 1:L-1
        FV, XK = Symbol(:FV_, tag, k), Symbol(:X_, tag, k)
        push!(body, :($FV = $(few_row_features(at, compact))),
              :($XK = few_model_points_rows($Q, $pr[1], $pr[2], $FV, dl, UF, $intercept, B, $slopes, effects, shared,
                                            form)))
        at = XK
    end
    body, at
end

few_level_kernel(label, args, body) = runtime_kernel(label, args, body).value

# What the rows' statements call. A compact chart's rows hold each effect's location, whose slopes and slot IDs the
# queries read from the control (few_stream.jl): the row functions then take the intercept 0 and one slope of 1, which
# `given` makes. Any other chart's hold every feature's value, and the row functions its own intercept and slopes.
few_row_terms(compact) = compact ?
    (; given = Any[:(no_intercept = zeros(length(e))), :(unit_slope = ones(length(e), 1))],
       intercept = :no_intercept, slopes = :unit_slope) : (; given = Any[], intercept = :e, slopes = :DF)
few_row_features(at, compact) = compact ? :(feature_rows($at, e, DF, data)) : :(feature_rows($at, data))
few_row_feature_pullback(at, C, compact) =
    compact ? :(feature_pullback_rows($at, $C, DF, data)) : :(feature_pullback_rows($at, $C, data))

# The frame runs at every leapfrog step, so its features are the model's own functions of one point, whose storage a
# prepared method reuses. In a compact chart they read the whole pool: the frame then picks the slots its control names,
# and puts their cotangents back into the pool's columns.
function few_level_frame_kernel(L, compact)
    function features!(body, F, at, k)
        compact || return push!(body, :($F = features($at, data)))
        pool = Symbol(:pool_, k)
        push!(body, :($pool = features($at, data)), :($F = few_stream_values($pool, DF)))
    end
    function feature_pullback!(body, out, CF, k)
        compact || return push!(body, :($out = feature_pullback(x, $CF, data)))
        pool, seeds = Symbol(:pool_, k), Symbol(:seeds_, k)
        push!(body, :($seeds = few_stream_seeds($CF, DF, size($pool, 2))), :($out = feature_pullback(x, $seeds, data)))
    end
    b = Any[:(q = online_unwhiten(r, cm, cL, shared)), :(theta = online_theta(q, shared)), :(pr = prior(q, data)),
            :(mu = pr[1]), :(ls = pr[2]), :(sf = few_scales(ls, form)), :(s = sf[1]), :(fe = sf[2])]
    at = :q
    for k in 1:L-1
        Fk, xk = Symbol(:F_, k), Symbol(:x_, k)
        features!(b, Fk, at, k)
        push!(b, :($xk = few_point_at(q, mu, s, fe, theta, form, dl, UF, e, B, DF, $Fk, effects)))
        at = xk
    end
    features!(b, :F, at, L)
    push!(b, :(ef = few_feature_location(e, DF, F)),
          :(parts = few_parts(s, theta, dl, UF, ef, B)), :(c = parts[1]), :(dg = parts[2]), :(h = parts[3]),
          :(A = parts[4]), :(Lg = parts[5]), :(w = parts[6]), :(beta = parts[7]), :(a = parts[8]),
          :(way = few_to_model(q, mu, fe, form, a, h, A, Lg, effects)), :(x = way[1]),
          :(model = density(x, data)), :(lp = model[1]), :(gx = model[2]),
          :(volume = few_log_volume(ls, form, dg, Lg, cL)), :(f = lp + volume))
    cotangents(g) = :(few_cotangents($g, mu, s, fe, form, dl, UF, B, c, dg, h, A, Lg, w, beta, a, way[2], way[3],
                                     way[4], way[5], way[6], way[7], effects))
    g = :gx
    for k in 1:L-1
        cot, CF, fp, gk = Symbol(:cot_, k), Symbol(:CF_, k), Symbol(:fp_, k), Symbol(:gx_, k)
        push!(b, :($cot = $(cotangents(g))), :($CF = few_feature_cotangents($cot[5], DF)))
        feature_pullback!(b, fp, CF, k)
        push!(b, :($gk = few_effects_added(gx, $fp, effects)))
        g = gk
    end
    push!(b, :(cot = $(cotangents(g))), :(pulled = pullback(q, cot[2], cot[3], 0.0, data)),
          :(CF = few_feature_cotangents(cot[5], DF)))
    feature_pullback!(b, :feature_pulled, :CF, L)
    push!(b, :(gq = online_chart_gradient(gx, cot[1], pulled .+ feature_pulled, cot[4], effects, shared)),
          :(g = online_frame_gradient(gq, cL, shared)))
    few_level_kernel(:few_frame_point_levels,
                     (:r, :dl, :UF, :e, :B, :DF, :cm, :cL, :effects, :shared, :form, :data, :prior, :density, :pullback,
                      :features, :feature_pullback), b)
end

@traceable function few_one_level(effects)
    idx = fill(0, length(effects))
    for j in 1:length(effects)
        idx[j] = j
    end
    (idx,)
end

function few_level_refit_kernel(L, candidates = false, compact = false)
    terms = candidates ? :readable : :(div(size(F, 2), size(packed[1], 2)))
    b = Any[:(pr = prior_rows(X, data)), :(MU = pr[1]), :(LS = pr[2]),
            :(packed = few_pack(X, GX, MU, LS, effects, shared, form)),  :(T = packed[4]),
            :(P = few_projection(T, GX, shared, packed[2], packed[3], w)), :(predictors = few_design(T, P)),
            L == 1 ? :(lv = few_one_level(effects)) : :(lv = chart_levels(data)), :(Kb = div(size(oUF, 2), $L)),
            :(sigma = online_support(w, size(predictors, 2), 1.0 + $terms + Kb)),
            :(ridge = online_ridge(sigma))]
    compact || pushfirst!(b, :(F = feature_rows(X, data)))
    if candidates
        push!(b, :(layout = candidate_cells(X, data)), :(cells = layout[1]), :(counts = layout[2]),
              compact ? :(acc_0 = few_stream_start(packed[1], predictors, size(oUF, 2), counts, declared, slots, pool_width)) :
                        :(acc_0 = few_level_start_candidates(packed[1], predictors, F, size(oUF, 2), counts, declared, slots)))
    else
        push!(b, :(acc_0 = few_level_start(packed[1], predictors, F, size(oUF, 2))))
    end
    add = candidates ? :few_level_fit_candidates_put : :few_level_fit_put
    extra = candidates ? (:chains, :cells, :counts, :declared, :slots) : ()
    for l in 1:L
        into = l == L ? :fit : Symbol(:acc_, l)
        prev = Symbol(:acc_, l - 1)
        if compact
            omega = L == 1 ? :omega : Symbol(:omega_, l)
            L == 1 || push!(b, :($omega = few_omega(length(lv[$l]), min(Kb + 8, length(lv[$l])))))
            push!(b, :($into = candidate_fit($prev, X, packed[1], packed[2], packed[3], predictors, w, Kb,
                                             lv[$l], $(l - 1) * Kb, $(extra...), pool_width, ridge, $omega, data)))
        else
            push!(b, :($into = $add($prev, packed[1], packed[2], packed[3], predictors, F, w, Kb,
                                    lv[$l], $(l - 1) * Kb, $(extra...), ridge)))
        end
    end
    candidates && push!(b, :(picks = fit[7]))
    push!(b, :(dl = fit[1]), :(UF = fit[2]), :(e = fit[3]), :(B = few_slopes(fit[4], P)), :(ec = fit[5]), :(DF = fit[6]))
    (; given, intercept, slopes) = few_row_terms(compact)
    append!(b, given)
    compact && push!(b, :(F = $(few_row_features(:X, compact))))
    rows(g) = :(few_rows_cotangents(X, $g, MU, LS, T, F, dl, UF, $intercept, B, $slopes, effects, shared, form))
    g = :GX
    for k in 1:L-1
        rk, fk, gk = Symbol(:rows_, k), Symbol(:fpr_, k), Symbol(:GX_, k)
        push!(b, :($rk = $(rows(g))), :($fk = $(few_row_feature_pullback(:X, :($rk[5]), compact))),
              :($gk = few_effects_added_rows(GX, $fk, effects)))
        g = gk
    end
    push!(b, :(rows = $(rows(g))), :(pulled = pullback_rows(X, rows[1], rows[2], rows[4], data)),
          :(feature_pulled = $(few_row_feature_pullback(:X, :(rows[5]), compact))),
          :(Gt = few_shared_gradient(GX, pulled .+ feature_pulled, rows[3], shared)),
          :(gauss = few_shared_fit(T, Gt, w, sigma)), :(m = gauss[1]), :(Lp = gauss[2]))
    inputs = candidates ? (:chains, :oUF, :declared, :slots, :readable) : (:oUF,)
    bindings = candidates ? (:chart_levels, :candidate_cells) : (:chart_levels,)
    if compact
        inputs = L == 1 ? (inputs..., :pool_width, :omega) : (inputs..., :pool_width)
        bindings = L == 1 ? (:candidate_cells, :candidate_fit) : (bindings..., :candidate_fit)
    end
    few_level_kernel(:few_refit_point_levels,
                     (:X, :GX, :w, inputs..., :effects, :shared, :form, :data, :prior_rows, :pullback_rows,
                      :feature_rows, :feature_pullback_rows, bindings...), b)
end

function few_level_model_rows_kernel(L, compact)
    forward, at = few_level_forward_rows(L, :Q, :pr, :m, compact)
    (; given, intercept, slopes) = few_row_terms(compact)
    b = Any[:(Q = online_unwhiten_rows(RR, cm, cL, shared)), :(pr = prior_rows(Q, data)),
            :(GQ = online_chart_gradient_rows(GR, cL, shared)), given..., forward...,
            :(feature_values = $(few_row_features(at, compact))),
            :(parts = few_model_rows_parts(Q, GQ, pr[1], pr[2], feature_values, dl, UF, $intercept, B, $slopes, cL,
                                           effects, shared, form)),
            :(X = parts[1]), :(pulled = pullback_rows(Q, parts[3], parts[4], parts[6], data)),
            :(feature_pulled = $(few_row_feature_pullback(:X, :(parts[8]), compact))),
            :(GXE = few_effects_less_rows(parts[2], feature_pulled, effects)),
            :(GX = few_model_gradient_rows(GQ, GXE, pulled .+ feature_pulled, parts[5], effects, shared)),
            :(LP = FR .- parts[7])]
    few_level_kernel(:few_model_rows_point_levels,
                     (:RR, :GR, :FR, :dl, :UF, :e, :B, :DF, :cm, :cL, :effects, :shared, :form, :data, :prior_rows,
                      :pullback_rows, :feature_rows, :feature_pullback_rows), b)
end

function few_level_frame_rows_kernel(L, compact)
    (; given, intercept, slopes) = few_row_terms(compact)
    parts(g) = :(few_frame_rows_parts(X, $g, pr[1], pr[2], feature_values, dl, UF, $intercept, B, $slopes, cm, cL,
                                      effects, shared, form))
    b = Any[:(pr = prior_rows(X, data)), given..., :(feature_values = $(few_row_features(:X, compact)))]
    g = :GX
    for k in 1:L-1
        pk, fk, gk = Symbol(:parts_, k), Symbol(:fpr_, k), Symbol(:GX_, k)
        push!(b, :($pk = $(parts(g))), :($fk = $(few_row_feature_pullback(:X, :($pk[8]), compact))),
              :($gk = few_effects_added_rows(GX, $fk, effects)))
        g = gk
    end
    push!(b, :(parts = $(parts(g))), :(R = parts[1]), :(pulled = pullback_rows(X, parts[3], parts[4], parts[6], data)),
          :(feature_pulled = $(few_row_feature_pullback(:X, :(parts[8]), compact))),
          :(G = few_frame_gradient_rows(parts[2], pulled .+ feature_pulled, parts[5], cL, shared)),
          :(F = LP .+ parts[7]))
    few_level_kernel(:few_frame_rows_point_levels,
                     (:X, :GX, :LP, :dl, :UF, :e, :B, :DF, :cm, :cL, :effects, :shared, :form, :data, :prior_rows,
                      :pullback_rows, :feature_rows, :feature_pullback_rows), b)
end

function few_level_model_points_kernel(L, compact)
    forward, at = few_level_forward_rows(L, :Q, :pr, :p, compact)
    (; given, intercept, slopes) = few_row_terms(compact)
    b = Any[:(Q = online_unwhiten_rows(RR, cm, cL, shared)), :(pr = prior_rows(Q, data)), given..., forward...,
            :(feature_values = $(few_row_features(at, compact))),
            :(X = few_model_points_rows(Q, pr[1], pr[2], feature_values, dl, UF, $intercept, B, $slopes, effects, shared,
                                        form))]
    few_level_kernel(:few_model_points_point_levels,
                     (:RR, :dl, :UF, :e, :B, :DF, :cm, :cL, :effects, :shared, :form, :data, :prior_rows,
                      :feature_rows), b)
end

function few_level_sits_kernel(L, compact)
    forward, at = few_level_forward_rows(L, :Q, :pr2, :s, compact)
    (; given, intercept, slopes) = few_row_terms(compact)
    b = Any[:(pr = prior_rows(X, data)), given..., :(feature_values = $(few_row_features(:X, compact))),
            :(into = few_frame_positions_rows(X, pr[1], pr[2], feature_values, dl, UF, $intercept, B, $slopes, cm, cL,
                                              effects, shared, form)),
            :(R = into[1]), :(Q = online_unwhiten_rows(R, cm, cL, shared)), :(pr2 = prior_rows(Q, data)), forward...,
            :(feature_values2 = $(few_row_features(at, compact))),
            :(BACK = few_model_points_rows(Q, pr2[1], pr2[2], feature_values2, dl, UF, $intercept, B, $slopes, effects,
                                           shared, form)),
            :(sits = few_round_trip(X, R, BACK, into[2], 1e-5))]
    few_level_kernel(:few_sits_point_levels,
                     (:X, :dl, :UF, :e, :B, :DF, :cm, :cL, :effects, :shared, :form, :data, :prior_rows, :feature_rows), b)
end

# Generated once per level count and storage layout.
function few_level_kernels(L::Int, compact = false)
    get!(FEW_LEVEL_KERNELS, (L, compact)) do
        (; frame = few_level_frame_kernel(L, compact), refit = compact ? nothing : few_level_refit_kernel(L),
           refit_candidates = few_level_refit_kernel(L, true, compact),
           model_rows = few_level_model_rows_kernel(L, compact), frame_rows = few_level_frame_rows_kernel(L, compact),
           model_points = few_level_model_points_kernel(L, compact), sits = few_level_sits_kernel(L, compact))
    end
end

# The kernels' exemplars of the passes' values (`hints`), beyond the one-level kernels'.
function few_level_frame_hints(L, J, K, p, d, nf, pool)
    v, e = zeros(d), zeros(J)
    extra = Pair{Symbol,Any}[]
    for k in 1:(pool == 0 ? 0 : L)
        push!(extra, Symbol(:pool_, k) => zeros(J, pool), Symbol(:seeds_, k) => zeros(J, pool))
    end
    for k in 1:L-1
        push!(extra, Symbol(:F_, k) => few_feature_values_hint(J, nf), Symbol(:x_, k) => v,
              Symbol(:cot_, k) => (e, e, e, zeros(p), e), Symbol(:CF_, k) => zeros(J, nf), Symbol(:fp_, k) => v,
              Symbol(:gx_, k) => v)
    end
    merge(few_frame_hints(J, K, p, d, nf), (; s = e, fe = e, extra...))
end

function few_level_refit_hints(L, N, J, K, p, d, nf, levels, compact = false)
    NJ, Nd = zeros(N, J), zeros(N, d)
    Kb = div(K, L)
    ec = zeros(sum(l -> min(Kb, length(l)), levels; init = 0))
    base = few_refit_hints(N, J, K, p, d, nf, compact ? 1 : nf)
    extra = few_row_term_hints(J, compact)
    if compact && L > 1
        for (l, idx) in enumerate(levels)
            n = length(idx)
            push!(extra, Symbol(:omega_, l) => zeros(n, min(n, Kb + 8)))
        end
    end
    for l in 0:L-1
        m = sum(i -> min(Kb, length(levels[i])), 1:l; init = 0)
        push!(extra, Symbol(:acc_, l) => (zeros(J), zeros(J, K), zeros(J), zeros(J, few_predictors(J, p)), zeros(m), zeros(J, nf)))
    end
    for k in 1:L-1
        push!(extra, Symbol(:rows_, k) => base.rows, Symbol(:fpr_, k) => Nd, Symbol(:GX_, k) => Nd)
    end
    merge(base, (; lv = Tuple(collect(Int, l) for l in levels), Kb = 0,
                   fit = (zeros(J), zeros(J, K), zeros(J), zeros(J, few_predictors(J, p)), ec, zeros(J, nf)), extra...))
end

few_row_term_hints(J, compact) =
    compact ? Pair{Symbol,Any}[:no_intercept => zeros(J), :unit_slope => ones(J, 1)] : Pair{Symbol,Any}[]

# `terms` as in few_refit_hints.
function few_level_map_hints(L, kind, base, N, d, J, terms, compact)
    M = zeros(N, d)
    extra = few_row_term_hints(J, compact)
    tag = kind === :model_rows ? :m : kind === :model_points ? :p : kind === :sits ? :s : nothing
    if tag !== nothing
        for k in 1:L-1
            push!(extra, Symbol(:FV_, tag, k) => zeros(N, J * terms), Symbol(:X_, tag, k) => M)
        end
    end
    kind === :model_rows && push!(extra, :GXE => M)
    if kind === :frame_rows
        for k in 1:L-1
            push!(extra, Symbol(:parts_, k) => base.parts, Symbol(:fpr_, k) => M, Symbol(:GX_, k) => M)
        end
    end
    merge(base, (; extra...))
end
