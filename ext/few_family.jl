# The few-directions chart (few_chart.jl) as a chart family the resumable entries learn (online_family.jl
# lists what a family provides). Its control is `[flag; dl; vec(UF); e; vec(B); m; vec(Lp)]`, K = the family's
# directions (at most the number of effects). The maps on many points repeat the frame point's arithmetic per row.
#
# From a frame position with the frame density's gradient back to the model's gradient (`model_rows`, which calls the
# model nowhere) the effects' Jacobian is inverted in closed form. With the chart's pieces at the row's shared values
# (few_parts), z = a + h (q - A W A'q) on the effects, W = Lg^-T (I + Lg)^-1, so the chart's gradient there is
# gq = (I - A W' A') diag(h f) gx, and since A'A = Lg Lg' - I, Woodbury gives (I - A W' A')^-1 = I + A (I + Lg)^-1 A':
#
#     gx[effects] = (gq + A (I + Lg)^-1 A' gq) / (h f)
#
# The shared values' gradient is then the chart's less what the effects' gradient sends there (the prior's pullback and
# the part through the effects' location, few_cotangents), every other coordinate's the chart's.
#
# The refit is few_chart.jl's with the range finder's random matrix drawn from a fixed counter-based key (`few_omega`),
# the same at every refit of a run.

using PreWarmupHMC: FewChartFamily
using ReactiveKernels: random_fold, random_normal

@kernel few_empty_features(q, data) = begin
    out = zeros(0, 0)
end
@kernel few_empty_feature_rows(X, data) = begin
    out = zeros(size(X, 1), 0)
end
@kernel few_empty_feature_pullback(q, C, data) = begin
    out = zeros(length(q))
end
@kernel few_empty_feature_pullback_rows(X, C, data) = begin
    out = zeros(size(X, 1), size(X, 2))
end
@kernel few_empty_candidate_cells(X, data) = begin
    out = zeros(0)
end

function few_feature_kernels(t, model, has_data)
    roles = (:features, :feature_rows, :feature_pullback, :feature_pullback_rows, :candidate_cells)
    have = ((:q, :data), (:X, :data), (:q, :C, :data), (:X, :C, :data), (:X, :data))
    defaults = (few_empty_features, few_empty_feature_rows, few_empty_feature_pullback, few_empty_feature_pullback_rows,
                few_empty_candidate_cells)
    if PreWarmupHMC.centre_width(t) > 0
        all(r -> hasproperty(model, r), roles[1:4]) || throw(ArgumentError(
            "a model with centre features must provide their value and pullback kernels"))
    end
    isempty(PreWarmupHMC.centre_candidate_names(t)) || hasproperty(model, :candidate_cells) || throw(ArgumentError(
        "a model with centre candidates must provide `candidate_cells`, each effect's cell under its data"))
    kernels = NamedTuple{roles}(Tuple(hasproperty(model, role) ?
        adapt_data_kernel(getproperty(model, role), h, has_data, role) :
        PureKernel(k; have = h, want = :out) for (role, h, k) in zip(roles, have, defaults)))
    # a chart in levels also reads where each level's effects are (`centre_levels`, few_levels.jl)
    PreWarmupHMC.centre_level_count(t) == 1 && return kernels
    hasproperty(model, :chart_levels) || throw(ArgumentError(
        "a model whose centre features read other cells' effects must provide its `chart_levels` kernel"))
    merge(kernels, (; chart_levels = model.chart_levels))
end

# The directions of a level of the chart, and the columns of `UF` (every level's).
few_family_directions(t::Target, family::FewChartFamily) = min(Int(family.directions), length(t.effects))
few_family_width(t::Target, family::FewChartFamily) = family.levels * few_family_directions(t, family)
few_control_length(J, K, p) = few_control_length(J, K, p, 0)
@traceable few_control_length(J, K, p, F) =
    1 + 2 * J + J * K + few_slope_length(J, p) + p + few_factor_length(p) + (F == 0 ? 0 : 2 + J * F)

# ---------------------------------------------------------------- the control

# The number of directions a control holds, from its length.
@traceable few_header(control, J) = J == 0 ? 0 : (control[2] == -1.0 ? 2 : 0)
@traceable function few_width_of(control, J, p)
    width = 0
    if few_header(control, J) == 2
        v = control[3]
        limit = div(length(control) - 2 - few_control_length(J, 0, p, 0), max(1, J))
        if isfinite(v) & (v >= 1.0) & (v <= limit)
            width = Int(floor(v))
        end
    end
    width
end
@traceable few_directions_of(control, J, p) =
    div(length(control) - few_header(control, J) - few_control_length(J, 0, p, 0), max(1, J)) - few_width_of(control, J, p)

@traceable function few_control_unpack_features(control, J, K, p, F)
    dl, e, m = zeros(J), zeros(J), zeros(p)
    UF, B, Lp = zeros(J, K), zeros(few_slope_rows(J, p), few_predictors(J, p)), zeros(p, few_factor_columns(p))
    H = F == 0 ? 0 : 2
    DF = zeros(J, F)
    o_UF = 1 + H + J
    o_e = o_UF + J * K
    o_B = o_e + J
    o_D = o_B + few_slope_length(J, p)
    o_m = o_D + J * F
    o_L = o_m + p
    for j in 1:J
        dl[j] = control[1 + H + j]
        e[j] = control[o_e + j]
    end
    for k in 1:K
        for j in 1:J
            UF[j, k] = control[o_UF + (k - 1) * J + j]
        end
    end
    for k in 1:size(B, 2)
        for j in 1:size(B, 1)
            B[j, k] = control[o_B + (k - 1) * size(B, 1) + j]
        end
    end
    for k in 1:p
        m[k] = control[o_m + k]
    end
    for k in 1:size(Lp, 2)
        for l in 1:p
            Lp[l, k] = control[o_L + (k - 1) * p + l]
        end
    end
    for k in 1:F
        for j in 1:J
            DF[j, k] = control[o_D + (k - 1) * J + j]
        end
    end
    (dl, UF, e, B, m, Lp, DF)
end

@traceable function few_control_unpack(control, J, K, p)
    few_control_unpack_features(control, J, K, p, few_width_of(control, J, p))
end

# A chart's control (flag 1) of the length of `control`.
@traceable function few_control_pack_features(control, dl, UF, e, B, m, Lp, DF)
    J = length(dl)
    K = size(UF, 2)
    p = length(m)
    F = size(DF, 2)
    H = F == 0 ? 0 : 2
    out = copy(control)
    o_UF = 1 + H + J
    o_e = o_UF + J * K
    o_B = o_e + J
    o_D = o_B + few_slope_length(J, p)
    o_m = o_D + J * F
    o_L = o_m + p
    out[1] = 1.0
    if F > 0
        out[2] = -1.0
        out[3] = 1.0 * F
    end
    for j in 1:J
        out[1 + H + j] = dl[j]
        out[o_e + j] = e[j]
    end
    for k in 1:K
        for j in 1:J
            out[o_UF + (k - 1) * J + j] = UF[j, k]
        end
    end
    for k in 1:size(B, 2)
        for j in 1:size(B, 1)
            out[o_B + (k - 1) * size(B, 1) + j] = B[j, k]
        end
    end
    for k in 1:p
        out[o_m + k] = m[k]
    end
    for k in 1:size(Lp, 2)
        for l in 1:p
            out[o_L + (k - 1) * p + l] = Lp[l, k]
        end
    end
    for k in 1:F
        for j in 1:J
            out[o_D + (k - 1) * J + j] = DF[j, k]
        end
    end
    out
end

@traceable function few_control_pack(control, dl, UF, e, B, m, Lp)
    few_control_pack_features(control, dl, UF, e, B, m, Lp, zeros(length(e), 0))
end

# A usable chart: non-zero flag, every number finite, the diagonal of the curvature non-negative (so that every
# 1 + s^2 dl is positive) and a positive diagonal of `Lp`.
@traceable function few_control_valid(control, J, p)
    few_control_valid_features(control, J, p, few_width_of(control, J, p))
end

# The few chart's record: its numbers from `control` and where the effects and the shared values are, and the runtime
# data (what the frame point and the maps below take).
@traceable function few_record(control, effects, shared, form, data)
    few_record_features(control, effects, shared, form, data, 0)
end

@traceable function few_record_features(control, effects, shared, form, data, F)
    J = length(effects)
    p = length(shared)
    K = div(length(control) - few_control_length(J, 0, p, F), max(1, J))
    c = few_control_unpack_features(control, J, K, p, F)
    (; dl = c[1], UF = c[2], e = c[3], B = c[4], cm = c[5], cL = c[6], DF = c[7], effects, shared, form, data)
end

# The declared number of feature slots is model structure. Keeping it in the
# binding (rather than reading a changing control value as an array size)
# lets JAX retain fixed shapes through every chart update.
const FEW_RECORDS = Dict{Int,Any}()

function few_record_for_width(F)
    F == 0 && return few_record
    get!(FEW_RECORDS, F) do
        name = gensym(:few_record_features)
        Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $name(control, effects, shared, form, data)
            few_record_features(control, effects, shared, form, data, $F)
        end))
        getfield(@__MODULE__, name)
    end
end

# A usable chart in L levels: as `few_control_valid_features`, with up to L J columns in `UF`, a block a level.
@traceable function few_control_valid_levels(control, J, p, F, L)
    K = div(length(control) - few_control_length(J, 0, p, F), max(1, J))
    H = F == 0 ? 0 : 2
    ok = isfinite(control[1]) & (control[1] != 0.0)
    ok = ok & (K >= 0) & (K <= L * J) & (div(K, L) * L == K) &
         (length(control) == few_control_length(J, K, p, F))
    if F > 0
        ok = ok & (control[2] == -1.0) & (control[3] == F)
    end
    for i in 2:length(control)
        ok = ok & isfinite(control[i])
    end
    for j in 1:J
        ok = ok & (control[1 + H + j] >= 0.0)
    end
    o_L = length(control) - few_factor_length(p)
    for k in 1:p
        ok = ok & (control[o_L + few_scale_index(k, p)] > 0.0)
    end
    if few_wide(p)
        for l in 1:few_factor_columns(p)-2
            ok = ok & (control[o_L + few_factor_length(p) - p + l] > 0.0)
        end
    end
    ok
end

@traceable few_control_valid_features(control, J, p, F) = few_control_valid_levels(control, J, p, F, 1)

# The range finder's random matrix for J effects and n columns: standard normals from a fixed counter-based key.
@traceable function few_omega(J, n)
    key = random_fold(5, 1)
    omega = zeros(J, n)
    for l in 1:n
        for j in 1:J
            omega[j, l] = random_normal(key, (l - 1) * J + (j - 1))
        end
    end
    omega
end

# The refit's seven numbers for the trace (`online_trace_refit`): no losses (NaN), no part kept, and the smallest and
# largest direction (`ec`, the family's spread).
@traceable function few_refit_trace(ec)
    out = zeros(7)
    out[1] = online_nan(0.0)
    out[2] = online_nan(0.0)
    out[3] = online_nan(0.0)
    out[6] = online_nan(0.0)
    out[7] = online_nan(0.0)
    if length(ec) > 0               # a chart with no directions has no spread to report
        out[6] = online_minimum(ec)
        out[7] = online_maximum(ec)
    end
    out
end
# Candidate refits append the selected indices, grouped by cell in selection order.
@traceable function few_refit_trace_picks(ec, picks)
    base = few_refit_trace(ec)
    out = zeros(7 + length(picks))
    for i in 1:7
        out[i] = base[i]
    end
    for i in 1:length(picks)
        out[7 + i] = picks[i]
    end
    out
end

# ---------------------------------------------------------------- the maps, per row

# Row `b` of a matrix as a vector, and the effects' and shared values' entries of a row.
@traceable function few_row(M, b)
    v = zeros(size(M, 2))
    for i in 1:size(M, 2)
        v[i] = M[b, i]
    end
    v
end

# Per row, from frame positions `RR` (chart positions `Q`) and the chart's gradient `GQ`: the model point `X`, the
# model's gradient in the effects `GXE` (closed form, above; zero elsewhere), the prior's cotangents `CMU`, `CLS`
# (and `CL`, zero) for its pullback, the part through the effects' location `CT`, and the log volume.
@traceable function few_model_rows_parts(Q, GQ, MU, LS, F, dl, UF, e, B, DF, cL, effects, shared, form)
    N = size(Q, 1)
    d = size(Q, 2)
    J = length(effects)
    p = length(shared)
    X, GXE = zeros(N, d), zeros(N, d)
    CMU, CLS, CT, CL, LOGVOL = zeros(N, J), zeros(N, J), zeros(N, p), zeros(N), zeros(N)
    CF = zeros(N, J * size(DF, 2))
    for b in 1:N
        q = few_row(Q, b)
        mu, ls, gqe = few_row(MU, b), few_row(LS, b), zeros(J)
        for j in 1:J
            gqe[j] = GQ[b, effects[j]]
        end
        theta = online_theta(q, shared)
        sf = few_scales(ls, form)
        parts = few_parts(sf[1], theta, dl, UF, few_feature_location(e, DF, few_feature_row(F, b, J)), B)
        way = few_to_model(q, mu, sf[2], form, parts[8], parts[3], parts[4], parts[5], effects)
        back = few_mul(parts[4], online_forward(few_plus_identity(parts[5]), few_tmul(parts[4], gqe)))
        gx = zeros(d)
        for j in 1:J
            gx[effects[j]] = (gqe[j] + back[j]) / (sf[2][j] * parts[3][j])
        end
        cot = few_cotangents(gx, mu, sf[1], sf[2], form, dl, UF, B, parts[1], parts[2], parts[3], parts[4], parts[5],
                             parts[6], parts[7], parts[8], way[2], way[3], way[4], way[5], way[6], way[7], effects)
        for i in 1:d
            X[b, i] = way[1][i]
            GXE[b, i] = gx[i]
        end
        for j in 1:J
            CMU[b, j] = cot[2][j]
            CLS[b, j] = cot[3][j]
        end
        for k in 1:p
            CT[b, k] = cot[4][k]
        end
        LOGVOL[b] = few_log_volume(ls, form, parts[2], parts[5], cL)
        for k in 1:size(DF, 2)
            for j in 1:J
                CF[b, (k - 1) * J + j] = cot[5][j] * DF[j, k]
            end
        end
    end
    (X, GXE, CMU, CLS, CT, CL, LOGVOL, CF)
end

# The model's gradient per row: the effects' from `GXE`; the shared values' the chart's less the prior's pullback and
# the part through the effects' location; every other coordinate's the chart's.
@traceable function few_model_gradient_rows(GQ, GXE, PULLED, CT, effects, shared)
    GX = copy(GQ)
    for b in 1:size(GQ, 1)
        for j in 1:length(effects)
            GX[b, effects[j]] = GXE[b, effects[j]]
        end
        for k in 1:length(shared)
            i = shared[k]
            GX[b, i] = GQ[b, i] - PULLED[b, i] - CT[b, k]
        end
    end
    GX
end

# Per row, from model points `X` with the model's gradients `GX`: the frame position `R`, the chart's gradient in the
# effects (`GQ`, the model's elsewhere until the shared values are completed), the prior's cotangents and the part
# through the effects' location, and the log volume.
@traceable function few_frame_rows_parts(X, GX, MU, LS, F, dl, UF, e, B, DF, cm, cL, effects, shared, form)
    N = size(X, 1)
    d = size(X, 2)
    J = length(effects)
    p = length(shared)
    R, GQ = zeros(N, d), copy(GX)
    CMU, CLS, CT, CL, LOGVOL = zeros(N, J), zeros(N, J), zeros(N, p), zeros(N), zeros(N)
    CF = zeros(N, J * size(DF, 2))
    for b in 1:N
        x, gx = few_row(X, b), few_row(GX, b)
        mu, ls = few_row(MU, b), few_row(LS, b)
        theta = online_theta(x, shared)
        sf = few_scales(ls, form)
        parts = few_parts(sf[1], theta, dl, UF, few_feature_location(e, DF, few_feature_row(F, b, J)), B)
        q = few_from_model(x, mu, sf[2], form, parts[8], parts[2], parts[4], parts[5], effects)
        way = few_to_model(q, mu, sf[2], form, parts[8], parts[3], parts[4], parts[5], effects)
        cot = few_cotangents(gx, mu, sf[1], sf[2], form, dl, UF, B, parts[1], parts[2], parts[3], parts[4], parts[5],
                             parts[6], parts[7], parts[8], way[2], way[3], way[4], way[5], way[6], way[7], effects)
        r = few_whiten(q, cm, cL, shared)
        for i in 1:d
            R[b, i] = r[i]
        end
        for j in 1:J
            GQ[b, effects[j]] = cot[1][j]
            CMU[b, j] = cot[2][j]
            CLS[b, j] = cot[3][j]
        end
        for k in 1:p
            CT[b, k] = cot[4][k]
        end
        LOGVOL[b] = few_log_volume(ls, form, parts[2], parts[5], cL)
        for k in 1:size(DF, 2)
            for j in 1:J
                CF[b, (k - 1) * J + j] = cot[5][j] * DF[j, k]
            end
        end
    end
    (R, GQ, CMU, CLS, CT, CL, LOGVOL, CF)
end

# The frame density's gradient per row: the chart's gradient completed in the shared values (the model's, the prior's
# pullback and the part through the effects' location), then whitened (`online_frame_gradient`).
@traceable function few_frame_gradient_rows(GQ, PULLED, CT, cL, shared)
    G = copy(GQ)
    for b in 1:size(GQ, 1)
        gq = few_row(GQ, b)
        for k in 1:length(shared)
            i = shared[k]
            gq[i] = GQ[b, i] + PULLED[b, i] + CT[b, k]
        end
        g = online_frame_gradient(gq, cL, shared)
        for i in 1:length(g)
            G[b, i] = g[i]
        end
    end
    G
end

# Per row the model point of chart position `Q`.
@traceable function few_model_points_rows(Q, MU, LS, F, dl, UF, e, B, DF, effects, shared, form)
    X = copy(Q)
    for b in 1:size(Q, 1)
        q, mu, ls = few_row(Q, b), few_row(MU, b), few_row(LS, b)
        sf = few_scales(ls, form)
        ef = few_feature_location(e, DF, few_feature_row(F, b, length(effects)))
        parts = few_parts(sf[1], online_theta(q, shared), dl, UF, ef, B)
        x = few_to_model(q, mu, sf[2], form, parts[8], parts[3], parts[4], parts[5], effects)[1]
        for i in 1:length(x)
            X[b, i] = x[i]
        end
    end
    X
end

# Per row the frame position of model point `X`, and the log volume there.
@traceable function few_frame_positions_rows(X, MU, LS, F, dl, UF, e, B, DF, cm, cL, effects, shared, form)
    R = copy(X)
    LOGVOL = zeros(size(X, 1))
    for b in 1:size(X, 1)
        x, mu, ls = few_row(X, b), few_row(MU, b), few_row(LS, b)
        sf = few_scales(ls, form)
        ef = few_feature_location(e, DF, few_feature_row(F, b, length(effects)))
        parts = few_parts(sf[1], online_theta(x, shared), dl, UF, ef, B)
        r = few_whiten(few_from_model(x, mu, sf[2], form, parts[8], parts[2], parts[4], parts[5], effects), cm, cL,
                       shared)
        for i in 1:length(r)
            R[b, i] = r[i]
        end
        LOGVOL[b] = few_log_volume(ls, form, parts[2], parts[5], cL)
    end
    (R, LOGVOL)
end

# Whether every row went into the frame and back finite and within `tol (1 + max |x|)` of where it was
# (the test of a new few chart, tol 1e-5), with a finite log volume (a chart whose numbers overflow, I + A'A among
# them, can go there and back while its volume is infinite).
@traceable function few_round_trip(X, R, BACK, LOGVOL, tol)
    ok = true
    for b in 1:length(LOGVOL)
        ok = ok & isfinite(LOGVOL[b])
    end
    worst = 0.0
    largest = 0.0
    for b in 1:size(X, 1)
        for i in 1:size(X, 2)
            ok = ok & isfinite(R[b, i]) & isfinite(BACK[b, i])
            worst = max(worst, abs(BACK[b, i] - X[b, i]))
            largest = max(largest, abs(X[b, i]))
        end
    end
    ok & (worst <= tol * (1.0 + largest))
end

# ---------------------------------------------------------------- the maps as methods

@kernel few_model_rows_point(RR, GR, FR, dl, UF, e, B, DF, cm, cL, effects, shared, form, data, prior_rows,
                             pullback_rows, feature_rows, feature_pullback_rows) = begin
    Q = online_unwhiten_rows(RR, cm, cL, shared)
    pr = prior_rows(Q, data)
    GQ = online_chart_gradient_rows(GR, cL, shared)
    feature_values = feature_rows(Q, data)
    parts = few_model_rows_parts(Q, GQ, pr[1], pr[2], feature_values, dl, UF, e, B, DF, cL, effects, shared, form)
    X = parts[1]
    pulled = pullback_rows(Q, parts[3], parts[4], parts[6], data)
    feature_pulled = feature_pullback_rows(Q, parts[8], data)
    GX = few_model_gradient_rows(GQ, parts[2], pulled .+ feature_pulled, parts[5], effects, shared)
    LP = FR .- parts[7]
end

@kernel few_frame_rows_point(X, GX, LP, dl, UF, e, B, DF, cm, cL, effects, shared, form, data, prior_rows,
                             pullback_rows, feature_rows, feature_pullback_rows) = begin
    pr = prior_rows(X, data)
    feature_values = feature_rows(X, data)
    parts = few_frame_rows_parts(X, GX, pr[1], pr[2], feature_values, dl, UF, e, B, DF, cm, cL, effects, shared, form)
    R = parts[1]
    pulled = pullback_rows(X, parts[3], parts[4], parts[6], data)
    feature_pulled = feature_pullback_rows(X, parts[8], data)
    G = few_frame_gradient_rows(parts[2], pulled .+ feature_pulled, parts[5], cL, shared)
    F = LP .+ parts[7]
end

@kernel few_model_points_point(RR, dl, UF, e, B, DF, cm, cL, effects, shared, form, data, prior_rows, feature_rows) = begin
    Q = online_unwhiten_rows(RR, cm, cL, shared)
    pr = prior_rows(Q, data)
    feature_values = feature_rows(Q, data)
    X = few_model_points_rows(Q, pr[1], pr[2], feature_values, dl, UF, e, B, DF, effects, shared, form)
end

# The chart sits if every row goes into its frame and back (the prior evaluated again at the shared values coming
# back).
@kernel few_sits_point(X, dl, UF, e, B, DF, cm, cL, effects, shared, form, data, prior_rows, feature_rows) = begin
    pr = prior_rows(X, data)
    feature_values = feature_rows(X, data)
    into = few_frame_positions_rows(X, pr[1], pr[2], feature_values, dl, UF, e, B, DF, cm, cL, effects, shared, form)
    R = into[1]
    Q = online_unwhiten_rows(R, cm, cL, shared)
    pr2 = prior_rows(Q, data)
    feature_values2 = feature_rows(Q, data)
    BACK = few_model_points_rows(Q, pr2[1], pr2[2], feature_values2, dl, UF, e, B, DF, effects, shared, form)
    sits = few_round_trip(X, R, BACK, into[2], 1e-5)
end

# One map (`kind`) of the few chart with K directions compiled for `N` points.
function few_map_method(@nospecialize(t::Target), bindings, kind::Symbol, N::Int, K::Int,
                        data::NamedTuple = NamedTuple(); nf = PreWarmupHMC.control_width(t, 8))
    J, p, d = length(t.effects), length(t.shared), dimension(t)
    compact = PreWarmupHMC.compact_centres(t)
    compact && (bindings = few_stream_bindings(bindings, PreWarmupHMC.centre_width(t)))
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    chart = few_method_chart((; J, K, p, nf))
    M, NJ, Np, v = zeros(N, d), zeros(N, J), zeros(N, p), zeros(N)
    pr = (NJ, NJ, v)
    feature_values = zeros(N, J * nf)
    feature_pulled = M
    parts = (M, M, NJ, NJ, Np, v, v, feature_values)
    rowbind = (; prior_rows = bindings.prior_rows, pullback_rows = bindings.pullback_rows,
                feature_rows = bindings.feature_rows, feature_pullback_rows = bindings.feature_pullback_rows)
    priorbind = (; prior_rows = bindings.prior_rows, feature_rows = bindings.feature_rows)
    make(kernel, inputs, b, hints) = compile_state_transition(kernel, online_evaluate!, inputs; bindings = b, hints,
                                                              outputs = MAPS_OUTPUTS[kind])
    L = PreWarmupHMC.centre_level_count(t)
    if L > 1 || compact
        # the same inputs, bindings and exemplars, with the kernels of L passes (few_levels.jl)
        kernels = few_level_kernels(L, compact)
        level(inputs, b, hints) = make(getproperty(kernels, kind), inputs, b,
                                       few_level_map_hints(L, kind, hints, N, d, J, nf))
        return kind === :model_rows ? level((; RR = M, GR = M, FR = v, chart..., effects, shared, form, data),
                                            rowbind, (; Q = M, pr, GQ = M, parts, X = M, pulled = M, feature_values,
                                                        feature_pulled, GX = M, LP = v)) :
               kind === :frame_rows ? level((; X = M, GX = M, LP = v, chart..., effects, shared, form, data),
                                            rowbind, (; pr, parts, R = M, pulled = M, feature_values, feature_pulled,
                                                        G = M, F = v)) :
               kind === :sits ? level((; X = M, chart..., effects, shared, form, data), priorbind,
                                      (; pr, into = (M, v), R = M, Q = M, pr2 = pr, feature_values,
                                         feature_values2 = feature_values, BACK = M, sits = false)) :
               kind === :model_points ? level((; RR = M, chart..., effects, shared, form, data), priorbind,
                                              (; Q = M, pr, feature_values, X = M)) :
               throw(ArgumentError("no map $kind"))
    end
    kind === :model_rows ? make(few_model_rows_point, (; RR = M, GR = M, FR = v, chart..., effects, shared, form, data),
                                rowbind, (; Q = M, pr, GQ = M, parts, X = M, pulled = M, feature_values, feature_pulled,
                                            GX = M, LP = v)) :
    kind === :frame_rows ? make(few_frame_rows_point, (; X = M, GX = M, LP = v, chart..., effects, shared, form, data),
                                rowbind, (; pr, parts, R = M, pulled = M, feature_values, feature_pulled, G = M, F = v)) :
    kind === :sits ? make(few_sits_point, (; X = M, chart..., effects, shared, form, data), priorbind,
                          (; pr, into = (M, v), R = M, Q = M, pr2 = pr, feature_values, feature_values2 = feature_values,
                             BACK = M, sits = false)) :
    kind === :model_points ? make(few_model_points_point, (; RR = M, chart..., effects, shared, form, data), priorbind,
                                  (; Q = M, pr, feature_values, X = M)) :
    throw(ArgumentError("no map $kind"))
end

# ---------------------------------------------------------------- the family, natively

# Each of L levels has Kb columns in UF. Each effect uses only its own level's block.
# Fit at twice the intercept, feature and direction count, regularizing the shared slopes
# until there are also two rows per predictor.
# F is the stored width including any slot IDs. Fr counts the terms a single cell can use.
@traceable few_training_rows(J, directions, Fr) = 2 * (1 + Fr + min(directions, J))
@traceable function few_chart_level_sizes(J, p, directions, F, Fr, L)
    Kb = min(directions, J)
    K = L * Kb
    len = few_control_length(J, K, p, F)
    o = len - few_factor_length(p)
    control = zeros(len)
    for k in 1:p
        control[o + few_scale_index(k, p)] = 1.0
    end
    if few_wide(p)
        for l in 1:few_factor_columns(p)-2
            control[o + few_factor_length(p) - p + l] = 1.0
        end
    end
    if F > 0
        control[2] = -1.0
        control[3] = 1.0 * F
    end
    (control, few_training_rows(J, directions, Fr))
end
@traceable few_chart_feature_sizes(J, p, directions, F, Fr) = few_chart_level_sizes(J, p, directions, F, Fr, 1)
@traceable few_chart_sizes(J, p, directions) = few_chart_feature_sizes(J, p, directions, 0, 0)
online_chart_rule(family::FewChartFamily) = family.levels == 1 ?
    (few_chart_feature_sizes, (family.directions, family.centre_width, family.centre_read)) :
    (few_chart_level_sizes, (family.directions, family.centre_width, family.centre_read, family.levels))
online_refit_numbers(t::Target, family::FewChartFamily) =
    7 + length(PreWarmupHMC.centre_sites(t)) * min(family.centre_slots, length(PreWarmupHMC.centre_candidate_names(t)))

function PreWarmupHMC.centre_picks(t, report::NamedTuple)
    trace = report.trace
    sites = PreWarmupHMC.centre_sites(t)
    names = PreWarmupHMC.centre_candidate_names(t)
    fixed = length(ONLINE_TRACE_FIELDS)
    length(trace) == fixed && return (;)
    n = length(sites)
    n > 0 && length(trace) > fixed && (length(trace) - fixed) % n == 0 ||
        throw(DimensionMismatch("trace does not match the target's centre candidates"))
    isnan(trace[fixed + 1]) && return nothing
    cap = div(length(trace) - fixed, n)
    offered = Set(PreWarmupHMC.centre_cells(t))
    function selected(c)
        idx = view(trace, fixed + (c - 1) * cap + 1:fixed + c * cap)
        Tuple(names[Int(k)] for k in idx if k != 0)
    end
    (; (sites[c] => selected(c) for c in eachindex(sites) if c in offered)...)
end

few_chart_of(control, J, K, p) = FewChart(few_control_unpack(control, J, K, p)...)

PreWarmupHMC.centre_picks(model::NamedTuple, control::AbstractVector) =
    PreWarmupHMC.centre_picks(layout_only_target(model), control)
function PreWarmupHMC.centre_picks(t::Target, control::AbstractVector)
    J, p = length(t.effects), length(t.shared)
    names = PreWarmupHMC.centre_candidate_names(t)
    declared = PreWarmupHMC.centre_declared(t)
    cells = PreWarmupHMC.centre_cells(t)
    sites = PreWarmupHMC.centre_sites(t)
    compact = PreWarmupHMC.compact_centres(t)
    nf = few_width_of(control, J, p)
    width = PreWarmupHMC.centre_width(t)
    ok = compact ? iseven(nf) && 2declared <= nf <= 2width : nf == width
    ok && length(control) == few_control_length(J, few_directions_of(control, J, p), p, nf) ||
        throw(ArgumentError("the control does not hold a few-directions chart of this target's feature layout"))
    DF = few_control_unpack(control, J, few_directions_of(control, J, p), p)[7]
    picked = [BitSet() for _ in sites]
    offered = BitSet()
    for j in 1:J
        c = Int(cells[j])
        c == 0 && continue
        push!(offered, c)
        if compact
            h = div(nf, 2)
            for k in 1:h
                v = DF[j, h + k]
                isinteger(v) && 0 <= v <= width || throw(ArgumentError("invalid centre slot in chart control"))
                v > declared && !iszero(DF[j, k]) && push!(picked[c], Int(v) - declared)
            end
        else
            for k in eachindex(names)
                iszero(DF[j, declared + k]) || push!(picked[c], k)
            end
        end
    end
    (; (sites[c] => Tuple(names[k] for k in picked[c]) for c in offered)...)
end

# The chart a frame state last evaluated in: `chart` unpacked from the numbers in `control` (empty before the first).
# `control` is the state's own vector: only `few_frame_chart!` writes it, together with `chart`, and it is handed out only
# as the control of a call that returns before the state's next (`bound_control`). `version` counts the charts unpacked:
# the same version is the same numbers.
mutable struct FewChartCache
    control::Vector{Float64}
    chart::FewChart
    version::Int
end

# The few chart's frame density for one target, prepared on first use. Its calls come one at a time, as its prepared
# method's do (each worker, chain group or coordinator builds its own: `segment_online_nuts`, `group_worker`), so the
# chart it keeps unpacked (`few_frame_chart!`) and the value it hands back (`value`) need no lock.
struct FewFrameState
    target::Any
    J::Int
    p::Int
    d::Int
    Kb::Int
    slots::Int
    K::Int
    prepared::Base.RefValue{Any}
    guard::ReentrantLock
    cache::FewChartCache
    value::Base.RefValue{Float64}
end

# Prepared once; later calls read it without the lock. Preparing is a function of its own: a variable the `do` block
# reassigns would be boxed at every call.
function _few_frame_prepared(s::FewFrameState)
    p = s.prepared[]
    p === nothing ? _few_frame_prepare!(s) : p
end
function _few_frame_prepare!(s::FewFrameState)
    lock(s.guard) do
        p = s.prepared[]
        if p === nothing
            p = prepare_with_data(few_frame_method(few_method_inputs(s.target, s.Kb; slots = s.slots), (;)))
            s.prepared[] = p
        end
        p
    end
end

# The same numbers, bit for bit: a control changed in place keeps its identity, so only its values tell.
function _same_numbers(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) || return false
    @inbounds for (i, j) in zip(eachindex(a), eachindex(b))
        reinterpret(UInt64, Float64(a[i])) == reinterpret(UInt64, Float64(b[j])) || return false
    end
    true
end

# The chart of `control`, unpacked once for its numbers: a new chart, or new numbers in the same vector, unpack again. Only
# the state's own vector is taken without reading it; a caller's is compared to its last number at every call.
function few_frame_chart!(s::FewFrameState, control::AbstractVector)
    c = s.cache
    if control !== c.control && !_same_numbers(c.control, control)
        c.version += 1
        c.chart = few_chart_of(control, s.J, s.K, s.p)
        resize!(c.control, length(control))
        copyto!(c.control, control)
    end
    c.chart
end

# `bound_control` (online_nuts.jl): the numbers of `control` checked here, once, and the state's own vector of them.
function bound_control(s::FewFrameState, control::AbstractVector, scratch::Vector{Float64})
    sized_control(control, scratch)
    control[1] == 0 && return copyto!(scratch, control)
    few_frame_chart!(s, control)
    s.cache.control
end
chart_cache(s::FewFrameState) = s.cache

# The frame density and its gradient at `r`, the gradient written into `gradient` and nothing else kept: what a NUTS
# leaf and the step-size search ask for (`NativeFrameOracle`). No output leaves the prepared method's own buffers but the
# gradient, which `gradient` receives as a copy.
function few_frame_gradient!(s::FewFrameState, gradient::AbstractVector, r::AbstractVector, control::AbstractVector)
    if control[1] == 0
        fill!(gradient, 0.0)
        _model_density!(s.value, s.target, gradient, r)
    else
        few_frame_chart!(s, control)
        _few_frame_gradient!(s.value, _few_frame_prepared(s), s.cache, gradient, r)
    end
    s.value[]
end
# Function barriers below a model's or a preparation's erased type. Each returns `nothing`, its value in `box`: a scalar
# returned through a call Julia dispatches at run time is boxed.
@noinline function _model_density!(box::Base.RefValue{Float64}, t::T, g, r) where {T}
    box[] = Float64(t.density(g, r))
    nothing
end
@noinline function _few_frame_gradient!(box::Base.RefValue{Float64}, prepared::P, cache::FewChartCache, gradient,
                                        r) where {P}
    c = cache.chart
    out = transition!(prepared; r, dl = c.dl, UF = c.UF, e = c.e, B = c.B, DF = c.DF, cm = c.m, cL = c.Lp, data = (;))
    copyto!(gradient, out.g)
    box[] = Float64(out.f)
    nothing
end

# Every output, each array the caller's own.
function (s::FewFrameState)(control, r)
    if control[1] == 0
        g = zeros(s.d)
        lp = Float64(s.target.density(g, r))
        return lp, g, collect(Float64, r), lp, copy(g)
    end
    out = few_frame_values(_few_frame_prepared(s), few_frame_chart!(s, control), r, (;))
    out.f, out.g, out.x, out.lp, out.gx
end

function online_frame_function(@nospecialize(t::Target), family::FewChartFamily)
    J, p, d, Kb = length(t.effects), length(t.shared), dimension(t), few_family_directions(t, family)
    K = few_family_width(t, family)
    empty = FewChart(zeros(0), zeros(0, 0), zeros(0), zeros(0, 0), zeros(0), zeros(0, 0), zeros(0, 0))
    NativeFrameFunction(FewFrameState(t, J, p, d, Kb, family.centre_slots, K, Ref{Any}(nothing), ReentrantLock(),
                                      FewChartCache(Float64[], empty, 0), Ref(0.0)))
end

struct FewChartMaps
    target::Any
    bindings::Any
    J::Int
    p::Int
    K::Int
    L::Int
    nf::Int
    data::Any
    prepared::Dict{Tuple{Symbol,Int},Any}
    guard::ReentrantLock
end

function _few_map_prepared(maps::FewChartMaps, kind::Symbol, N::Int)
    lock(maps.guard) do
        get!(maps.prepared, (kind, N)) do
            prepare_with_data(few_map_method(maps.target, maps.bindings, kind, N, maps.K, maps.data; nf = maps.nf))
        end
    end
end

function _few_map_chart(maps::FewChartMaps, fc)
    c = few_control_unpack(fc.control, maps.J, maps.K, maps.p)
    (; dl = c[1], UF = c[2], e = c[3], B = c[4], cm = c[5], cL = c[6], DF = c[7], data = fc.data)
end

function _native_model_rows(maps::FewChartMaps, RR, GR, FR, fc)
    tuple_of(transition!(_few_map_prepared(maps, :model_rows, size(RR, 1)); RR, GR, FR, _few_map_chart(maps, fc)...),
             MAPS_OUTPUTS.model_rows)
end
function _native_frame_rows(maps::FewChartMaps, X, GX, LP, fc)
    tuple_of(transition!(_few_map_prepared(maps, :frame_rows, size(X, 1)); X, GX, LP, _few_map_chart(maps, fc)...),
             MAPS_OUTPUTS.frame_rows)
end
function _native_sits(maps::FewChartMaps, X, fc)
    valid = PreWarmupHMC.compact_centres(maps.target) ?
        few_stream_valid(fc.control, maps.J, maps.p, maps.nf, maps.L, PreWarmupHMC.centre_width(maps.target)) :
        few_control_valid_levels(fc.control, maps.J, maps.p, maps.nf, maps.L)
    valid && outputs_of(transition!(_few_map_prepared(maps, :sits, size(X, 1)); X, _few_map_chart(maps, fc)...),
                        MAPS_OUTPUTS.sits)
end
function _native_model_points(maps::FewChartMaps, RR, fc)
    outputs_of(transition!(_few_map_prepared(maps, :model_points, size(RR, 1)); RR, _few_map_chart(maps, fc)...),
               MAPS_OUTPUTS.model_points)
end

function online_chart_maps(@nospecialize(t::Target), family::FewChartFamily; data::NamedTuple,
                           bindings = online_bindings(t))
    J, p = length(t.effects), length(t.shared)
    K, L = few_family_width(t, family), family.levels
    nf = PreWarmupHMC.control_width(t, family.centre_slots)
    maps = FewChartMaps(t, bindings, J, p, K, L, nf, data, Dict{Tuple{Symbol,Int},Any}(), ReentrantLock())
    (; model_rows = NativeModelRows(maps),
       frame_rows = NativeFrameRows(maps),
       sits = NativeSits(maps),
       model_points = NativeModelPoints(maps))
end

struct FewChartRefit
    target::Any
    slots::Int
    q::Any
    rows::Int
    data::Any
    L::Int
    omega::Any
    prepared::Dict{Int,Any}
    guard::ReentrantLock
end

# A method per row count, prepared on first use: the refit reads only the window's rows of weight
# (`online_weighted_rows`), so a window of `rows` rows needs at most a few sizes.
function _few_refit_prepared(state::FewChartRefit, n::Int)
    lock(state.guard) do
        get!(state.prepared, n) do
            prepare_with_data(few_refit_method(state.target, state.q, n, state.data, state.slots))
        end
    end
end

# `levels` is the effects chart's setting: the few chart's refit has no zoom search to read it
function _native_refit(state::FewChartRefit, X, GX, w, chains, levels, fc)
    read = online_weighted_rows(w)
    prepared = _few_refit_prepared(state, length(read.rows))
    candidates = state.q.candidates
    out = few_refit_result(prepared, state.L, candidates, X[read.rows, :], GX[read.rows, :], read.w,
                           chains[read.rows], state.omega, fc.data)
    numbers = candidates ? few_refit_trace_picks(out.ec, out.picks) : few_refit_trace(out.ec)
    (few_control_pack_features(fc.control, out.dl, out.UF, out.e, out.B, out.m, out.Lp, out.DF), numbers)
end

function online_chart_refit(@nospecialize(t::Target), family::FewChartFamily; rows::Integer, settings::OnlineSettings,
                            data::NamedTuple, tasks::Integer = 1)
    tasks >= 1 || throw(ArgumentError("tasks must be at least 1, got $tasks"))
    q = few_method_inputs(t, few_family_directions(t, family); slots = family.centre_slots)
    L = q.L
    omega = L == 1 ? few_omega(q.J, min(q.K + 8, q.J)) : nothing
    NativeRefit(FewChartRefit(t, family.centre_slots, q, Int(rows), data, L, omega,
                               Dict{Int,Any}(), ReentrantLock()))
end

# ---------------------------------------------------------------- the family as kernels

# The few chart's bindings as kernels, for a model written as graphs (`online_closed_bindings`): `model` holds its
# kernels as they take `data`. The record is `few_record`'s; the refit draws the range finder's matrix inside the kernel
# (`few_omega`, the same numbers as natively).
function online_closed_chart_bindings(@nospecialize(t::Target), family::FewChartFamily, model; rows::Integer,
                                      settings::OnlineSettings, data::NamedTuple = NamedTuple())
    J, Kb = length(t.effects), few_family_directions(t, family)
    K, L = few_family_width(t, family), family.levels
    nf = PreWarmupHMC.control_width(t, family.centre_slots)
    compact = PreWarmupHMC.compact_centres(t)
    compact && (model = few_closed_stream(model, PreWarmupHMC.centre_width(t)))
    record = few_record_for_width(nf)
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    native = online_bindings(t)
    methods = few_methods(t; directions = Kb, rows, data, prepare = false, slots = family.centre_slots)
    frame_bindings = (; prior = model.prior, density = model.density, pullback = model.pullback,
                       features = model.features, feature_pullback = model.feature_pullback)
    row_bindings = (; prior_rows = model.prior_rows, pullback_rows = model.pullback_rows,
                     feature_rows = model.feature_rows, feature_pullback_rows = model.feature_pullback_rows)
    prior_binding = (; prior_rows = model.prior_rows, feature_rows = model.feature_rows)
    method(kind) = few_map_method(t, native, kind, Int(rows), K, data; nf)
    n = min(K + 8, J)
    refit_bindings = L == 1 ? row_bindings : merge(row_bindings, (; chart_levels = model.chart_levels))
    lets = L == 1 ? (:omega => :(few_omega(length(fc.effects), $n)),) : ()
    if compact
        refit_bindings = merge(refit_bindings, (; candidate_fit = model.candidate_fit))
        lets = (lets..., :pool_width => PreWarmupHMC.centre_width(t))
    end
    if methods.candidates
        refit_bindings = merge(refit_bindings, (; candidate_cells = model.candidate_cells))
        lets = (lets..., :declared => PreWarmupHMC.centre_declared(t), :slots => Int(family.centre_slots),
                :readable => PreWarmupHMC.centre_read(t, family.centre_slots))
    end
    outputs = methods.candidates ? FEW_CANDIDATE_OUTPUTS : FEW_REFIT_OUTPUTS
    refit = chart_closed(methods.refit, refit_bindings, (:X, :GX, :w, :chains, :levels), outputs; record, bounded = rows,
                         ignore = methods.candidates ? (:levels,) : (:levels, :chains), rename = (; oUF = :UF), lets,
                         finish = (:out_control => :(few_control_pack_features(fc.control, res.dl, res.UF, res.e, res.B, res.m,
                                                                      res.Lp, res.DF)),
                                   :out_numbers => (methods.candidates ?
                                       :(few_refit_trace_picks(res.ec, res.picks)) :
                                       :(few_refit_trace(res.ec)))))
    (; record = Base.invokelatest(record, online_default_control(t, family), effects, shared, form, data),
       unpack = record,
       vg_frame = closed_frame_target(methods.frame, frame_bindings),
       model_rows = chart_closed(method(:model_rows), row_bindings, (:RR, :GR, :FR), MAPS_OUTPUTS.model_rows;
                                 record),
       frame_rows = chart_closed(method(:frame_rows), row_bindings, (:X, :GX, :LP), MAPS_OUTPUTS.frame_rows;
                                 record),
       sits = chart_closed(method(:sits), prior_binding, (:X,), MAPS_OUTPUTS.sits; record,
                           valid = compact ?
                               :(few_stream_valid(fc.control, length(fc.effects), length(fc.shared), $nf, $L,
                                                 $(PreWarmupHMC.centre_width(t)))) :
                               :(few_control_valid_levels(fc.control, length(fc.effects), length(fc.shared), $nf, $L))),
       model_points = chart_closed(method(:model_points), prior_binding, (:RR,), MAPS_OUTPUTS.model_points;
                                   record),
       refit)
end
