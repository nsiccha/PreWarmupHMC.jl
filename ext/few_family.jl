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

few_family_directions(t::Target, family::FewChartFamily) = min(Int(family.directions), length(t.effects))
few_control_length(J, K, p) = 1 + 2 * J + J * K + J * p + p + p * p

# ---------------------------------------------------------------- the control

# The number of directions a control holds, from its length.
@traceable few_directions_of(control, J, p) = div(length(control) - 1 - 2 * J - J * p - p - p * p, J)

@traceable function few_control_unpack(control, J, K, p)
    dl, e, m = zeros(J), zeros(J), zeros(p)
    UF, B, Lp = zeros(J, K), zeros(J, p), zeros(p, p)
    o_UF = 1 + J
    o_e = o_UF + J * K
    o_B = o_e + J
    o_m = o_B + J * p
    o_L = o_m + p
    for j in 1:J
        dl[j] = control[1 + j]
        e[j] = control[o_e + j]
    end
    for k in 1:K
        for j in 1:J
            UF[j, k] = control[o_UF + (k - 1) * J + j]
        end
    end
    for k in 1:p
        for j in 1:J
            B[j, k] = control[o_B + (k - 1) * J + j]
        end
        m[k] = control[o_m + k]
        for l in 1:p
            Lp[l, k] = control[o_L + (k - 1) * p + l]
        end
    end
    (dl, UF, e, B, m, Lp)
end

# A chart's control (flag 1) of the length of `control`.
@traceable function few_control_pack(control, dl, UF, e, B, m, Lp)
    J = length(dl)
    K = size(UF, 2)
    p = length(m)
    out = copy(control)
    o_UF = 1 + J
    o_e = o_UF + J * K
    o_B = o_e + J
    o_m = o_B + J * p
    o_L = o_m + p
    out[1] = 1.0
    for j in 1:J
        out[1 + j] = dl[j]
        out[o_e + j] = e[j]
    end
    for k in 1:K
        for j in 1:J
            out[o_UF + (k - 1) * J + j] = UF[j, k]
        end
    end
    for k in 1:p
        for j in 1:J
            out[o_B + (k - 1) * J + j] = B[j, k]
        end
        out[o_m + k] = m[k]
        for l in 1:p
            out[o_L + (k - 1) * p + l] = Lp[l, k]
        end
    end
    out
end

# A usable chart: non-zero flag, every number finite, the diagonal of the curvature non-negative (so that every
# 1 + s^2 dl is positive) and a positive diagonal of `Lp`.
@traceable function few_control_valid(control, J, p)
    K = few_directions_of(control, J, p)
    ok = isfinite(control[1]) & (control[1] != 0.0)
    for i in 2:length(control)
        ok = ok & isfinite(control[i])
    end
    for j in 1:J
        ok = ok & (control[1 + j] >= 0.0)
    end
    o_L = 1 + 2 * J + J * K + J * p + p
    for k in 1:p
        ok = ok & (control[o_L + (k - 1) * p + k] > 0.0)
    end
    ok
end

# The few chart's record: its numbers from `control` and where the effects and the shared values are, and the runtime
# data (what the frame point and the maps below take).
@traceable function few_record(control, effects, shared, form, data)
    J = length(effects)
    p = length(shared)
    c = few_control_unpack(control, J, few_directions_of(control, J, p), p)
    (; dl = c[1], UF = c[2], e = c[3], B = c[4], cm = c[5], cL = c[6], effects, shared, form, data)
end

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
    out[6] = online_minimum(ec)
    out[7] = online_maximum(ec)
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
@traceable function few_model_rows_parts(Q, GQ, MU, LS, dl, UF, e, B, cL, effects, shared, form)
    N = size(Q, 1)
    d = size(Q, 2)
    J = length(effects)
    p = length(shared)
    X, GXE = zeros(N, d), zeros(N, d)
    CMU, CLS, CT, CL, LOGVOL = zeros(N, J), zeros(N, J), zeros(N, p), zeros(N), zeros(N)
    for b in 1:N
        q = few_row(Q, b)
        mu, ls, gqe = few_row(MU, b), few_row(LS, b), zeros(J)
        for j in 1:J
            gqe[j] = GQ[b, effects[j]]
        end
        theta = online_theta(q, shared)
        sf = few_scales(ls, form)
        parts = few_parts(sf[1], theta, dl, UF, e, B)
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
    end
    (X, GXE, CMU, CLS, CT, CL, LOGVOL)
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
@traceable function few_frame_rows_parts(X, GX, MU, LS, dl, UF, e, B, cm, cL, effects, shared, form)
    N = size(X, 1)
    d = size(X, 2)
    J = length(effects)
    p = length(shared)
    R, GQ = zeros(N, d), copy(GX)
    CMU, CLS, CT, CL, LOGVOL = zeros(N, J), zeros(N, J), zeros(N, p), zeros(N), zeros(N)
    for b in 1:N
        x, gx = few_row(X, b), few_row(GX, b)
        mu, ls = few_row(MU, b), few_row(LS, b)
        theta = online_theta(x, shared)
        sf = few_scales(ls, form)
        parts = few_parts(sf[1], theta, dl, UF, e, B)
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
    end
    (R, GQ, CMU, CLS, CT, CL, LOGVOL)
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
@traceable function few_model_points_rows(Q, MU, LS, dl, UF, e, B, effects, shared, form)
    X = copy(Q)
    for b in 1:size(Q, 1)
        q, mu, ls = few_row(Q, b), few_row(MU, b), few_row(LS, b)
        sf = few_scales(ls, form)
        parts = few_parts(sf[1], online_theta(q, shared), dl, UF, e, B)
        x = few_to_model(q, mu, sf[2], form, parts[8], parts[3], parts[4], parts[5], effects)[1]
        for i in 1:length(x)
            X[b, i] = x[i]
        end
    end
    X
end

# Per row the frame position of model point `X`, and the log volume there.
@traceable function few_frame_positions_rows(X, MU, LS, dl, UF, e, B, cm, cL, effects, shared, form)
    R = copy(X)
    LOGVOL = zeros(size(X, 1))
    for b in 1:size(X, 1)
        x, mu, ls = few_row(X, b), few_row(MU, b), few_row(LS, b)
        sf = few_scales(ls, form)
        parts = few_parts(sf[1], online_theta(x, shared), dl, UF, e, B)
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

@kernel few_model_rows_point(RR, GR, FR, dl, UF, e, B, cm, cL, effects, shared, form, data, prior_rows,
                             pullback_rows) = begin
    Q = online_unwhiten_rows(RR, cm, cL, shared)
    pr = prior_rows(Q, data)
    GQ = online_chart_gradient_rows(GR, cL, shared)
    parts = few_model_rows_parts(Q, GQ, pr[1], pr[2], dl, UF, e, B, cL, effects, shared, form)
    X = parts[1]
    pulled = pullback_rows(Q, parts[3], parts[4], parts[6], data)
    GX = few_model_gradient_rows(GQ, parts[2], pulled, parts[5], effects, shared)
    LP = FR .- parts[7]
end

@kernel few_frame_rows_point(X, GX, LP, dl, UF, e, B, cm, cL, effects, shared, form, data, prior_rows,
                             pullback_rows) = begin
    pr = prior_rows(X, data)
    parts = few_frame_rows_parts(X, GX, pr[1], pr[2], dl, UF, e, B, cm, cL, effects, shared, form)
    R = parts[1]
    pulled = pullback_rows(X, parts[3], parts[4], parts[6], data)
    G = few_frame_gradient_rows(parts[2], pulled, parts[5], cL, shared)
    F = LP .+ parts[7]
end

@kernel few_model_points_point(RR, dl, UF, e, B, cm, cL, effects, shared, form, data, prior_rows) = begin
    Q = online_unwhiten_rows(RR, cm, cL, shared)
    pr = prior_rows(Q, data)
    X = few_model_points_rows(Q, pr[1], pr[2], dl, UF, e, B, effects, shared, form)
end

# The chart sits if every row goes into its frame and back (the prior evaluated again at the shared values coming
# back).
@kernel few_sits_point(X, dl, UF, e, B, cm, cL, effects, shared, form, data, prior_rows) = begin
    pr = prior_rows(X, data)
    into = few_frame_positions_rows(X, pr[1], pr[2], dl, UF, e, B, cm, cL, effects, shared, form)
    R = into[1]
    Q = online_unwhiten_rows(R, cm, cL, shared)
    pr2 = prior_rows(Q, data)
    BACK = few_model_points_rows(Q, pr2[1], pr2[2], dl, UF, e, B, effects, shared, form)
    sits = few_round_trip(X, R, BACK, into[2], 1e-5)
end

# One map (`kind`) of the few chart with K directions compiled for `N` points.
function few_map_method(t::Target, bindings, kind::Symbol, N::Int, K::Int, data::NamedTuple = NamedTuple())
    J, p, d = length(t.effects), length(t.shared), dimension(t)
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    chart = (; dl = zeros(J), UF = zeros(J, K), e = zeros(J), B = zeros(J, p), cm = zeros(p),
               cL = Matrix{Float64}(I, p, p))
    M, NJ, Np, v = zeros(N, d), zeros(N, J), zeros(N, p), zeros(N)
    pr = (NJ, NJ, v)
    parts = (M, M, NJ, NJ, Np, v, v)
    rowbind = (; prior_rows = bindings.prior_rows, pullback_rows = bindings.pullback_rows)
    priorbind = (; prior_rows = bindings.prior_rows)
    make(kernel, inputs, b, hints) = compile_state_transition(kernel, online_evaluate!, inputs; bindings = b, hints,
                                                              outputs = MAPS_OUTPUTS[kind])
    kind === :model_rows ? make(few_model_rows_point, (; RR = M, GR = M, FR = v, chart..., effects, shared, form, data),
                                rowbind, (; Q = M, pr, GQ = M, parts, X = M, pulled = M, GX = M, LP = v)) :
    kind === :frame_rows ? make(few_frame_rows_point, (; X = M, GX = M, LP = v, chart..., effects, shared, form, data),
                                rowbind, (; pr, parts, R = M, pulled = M, G = M, F = v)) :
    kind === :sits ? make(few_sits_point, (; X = M, chart..., effects, shared, form, data), priorbind,
                          (; pr, into = (M, v), R = M, Q = M, pr2 = pr, BACK = M, sits = false)) :
    kind === :model_points ? make(few_model_points_point, (; RR = M, chart..., effects, shared, form, data), priorbind,
                                  (; Q = M, pr, X = M)) :
    throw(ArgumentError("no map $kind"))
end

# ---------------------------------------------------------------- the family, natively

# The few chart's rule (online_family.jl), with K = min(directions, J): its control all zero but `Lp = I`, and a refit
# once the draws held are at least twice the regressors, 1 + p + K.
@traceable function few_chart_sizes(J, p, directions)
    K = min(directions, J)
    (online_identity_control(1 + 2 * J + J * K + J * p + p, p), 2 * (1 + p + K))
end
online_chart_rule(family::FewChartFamily) = (few_chart_sizes, (Int(family.directions),))

few_chart_of(control, J, K, p) = FewChart(few_control_unpack(control, J, K, p)...)

function online_frame_function(t::Target, family::FewChartFamily)
    J, p, d, K = length(t.effects), length(t.shared), dimension(t), few_family_directions(t, family)
    m = few_methods(t; directions = K, rows = 2 * (1 + p + K))
    function frame(control, r)
        if control[1] == 0
            g = zeros(d)
            lp = Float64(t.density(g, r))
            return lp, g, collect(Float64, r), lp, copy(g)
        end
        out = few_frame(m, few_chart_of(control, J, K, p), r)
        out.f, out.g, out.x, out.lp, out.gx
    end
end

function online_chart_bindings(t::Target, family::FewChartFamily; rows::Integer, settings::OnlineSettings,
                               data::NamedTuple = NamedTuple(), bindings = online_bindings(t))
    J, p, K = length(t.effects), length(t.shared), few_family_directions(t, family)
    methods = few_methods(t; directions = K, rows, data)
    omega = few_omega(J, min(K + 8, J))
    prepared = Dict{Tuple{Symbol,Int},Any}()
    map_of(kind, N) = get!(() -> prepare_with_data(few_map_method(t, bindings, kind, Int(N), K, data)), prepared,
                           (kind, Int(N)))
    chart(fc) = (c = few_control_unpack(fc.control, J, K, p); (; dl = c[1], UF = c[2], e = c[3], B = c[4], cm = c[5],
                                                                  cL = c[6], data = fc.data))
    model_rows(RR, GR, FR, fc) = tuple_of(transition!(map_of(:model_rows, size(RR, 1)); RR, GR, FR, chart(fc)...),
                                          MAPS_OUTPUTS.model_rows)
    frame_rows(X, GX, LP, fc) = tuple_of(transition!(map_of(:frame_rows, size(X, 1)); X, GX, LP, chart(fc)...),
                                         MAPS_OUTPUTS.frame_rows)
    sits(X, fc) = few_control_valid(fc.control, J, p) &&
                  outputs_of(transition!(map_of(:sits, size(X, 1)); X, chart(fc)...), MAPS_OUTPUTS.sits)
    model_points(RR, fc) = outputs_of(transition!(map_of(:model_points, size(RR, 1)); RR, chart(fc)...),
                                      MAPS_OUTPUTS.model_points)
    # `levels` is the effects chart's setting: the few chart's refit has no zoom search to read it
    function refit(X, GX, w, levels, fc)
        out = transition!(methods.refit_prepared; X, GX, w, omega, data = fc.data)
        (few_control_pack(fc.control, out.dl, out.UF, out.e, out.B, out.m, out.Lp), few_refit_trace(out.ec))
    end
    (; model_rows, frame_rows, sits, model_points, refit)
end

# ---------------------------------------------------------------- the family as kernels

# The few chart's bindings as kernels, for a model written as graphs (`online_closed_bindings`): `model` holds its
# kernels as they take `data`. The record is `few_record`'s; the refit draws the range finder's matrix inside the kernel
# (`few_omega`, the same numbers as natively).
function online_closed_chart_bindings(t::Target, family::FewChartFamily, model; rows::Integer, settings::OnlineSettings,
                                      data::NamedTuple = NamedTuple())
    J, K = length(t.effects), few_family_directions(t, family)
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    native = online_bindings(t)
    methods = few_methods(t; directions = K, rows, data, prepare = false)
    frame_bindings = (; prior = model.prior, density = model.density, pullback = model.pullback)
    row_bindings = (; prior_rows = model.prior_rows, pullback_rows = model.pullback_rows)
    prior_binding = (; prior_rows = model.prior_rows)
    method(kind) = few_map_method(t, native, kind, Int(rows), K, data)
    n = min(K + 8, J)
    refit = chart_closed(methods.refit, row_bindings, (:X, :GX, :w, :levels), FEW_REFIT_OUTPUTS; record = few_record,
                         ignore = (:levels,), rename = (; oUF = :UF),
                         lets = (:omega => :(few_omega(length(fc.effects), $n)),),
                         finish = (:out_control => :(few_control_pack(fc.control, res.dl, res.UF, res.e, res.B, res.m,
                                                                      res.Lp)),
                                   :out_numbers => :(few_refit_trace(res.ec))))
    (; record = few_record(online_default_control(t, family), effects, shared, form, data),
       unpack = few_record,
       vg_frame = closed_frame_target(methods.frame, frame_bindings),
       model_rows = chart_closed(method(:model_rows), row_bindings, (:RR, :GR, :FR), MAPS_OUTPUTS.model_rows;
                                 record = few_record),
       frame_rows = chart_closed(method(:frame_rows), row_bindings, (:X, :GX, :LP), MAPS_OUTPUTS.frame_rows;
                                 record = few_record),
       sits = chart_closed(method(:sits), prior_binding, (:X,), MAPS_OUTPUTS.sits; record = few_record,
                           valid = :(few_control_valid(fc.control, length(fc.effects), length(fc.shared)))),
       model_points = chart_closed(method(:model_points), prior_binding, (:RR,), MAPS_OUTPUTS.model_points;
                                   record = few_record),
       refit)
end
