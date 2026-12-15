# The chart refitted on weighted draws: the effects' pseudo-observations, then the shared values' Gaussian.
#
# Per effect, for a candidate log scale `rho` of the pseudo-observation, the location `d + beta ⋅ theta` that fits the
# draws best is a weighted least squares whose inputs are sums over the draws; `rho` is found by a search in one
# dimension (`levels` zooms of a 33-point grid). One system of size p + 1 per effect and candidate. Then the shared
# values' Gaussian by Batch-and-Match's full step on the draws' shared values and their gradients in the new chart,
# which follow from the stored model gradients by the chain rule: no evaluation of the model.

const ONLINE_GRID = range(0.0, 1.0; length = 33)      # the points of the search for `rho`, as fractions of its bracket
const FULL_STEP = 1e9                                  # the limit of a large Batch-and-Match learning rate

"""
    EffectInputs

Per draw (rows) what the effects' fit reads: each effect in centered form `xc`, the likelihood's slope in it `glik`
(the model's slope with the prior's part taken out), its prior log scale `ls`, the log noise scale `lambda`, and the
shared values `theta`.
"""
struct EffectInputs
    xc::Matrix{Float64}
    glik::Matrix{Float64}
    ls::Matrix{Float64}
    lambda::Vector{Float64}
    theta::Matrix{Float64}
end

function effect_inputs(t::Target, X::AbstractMatrix, GX::AbstractMatrix)
    N = size(X, 1)
    J, p = length(t.effects), length(t.shared)
    xc, glik, ls, lambda, theta = zeros(N, J), zeros(N, J), zeros(N, J), zeros(N), zeros(N, p)
    mu, l = zeros(J), zeros(J)
    for b in 1:N
        x = view(X, b, :)
        lambda[b] = Float64(t.prior(mu, l, x))
        for (j, i) in enumerate(t.effects)
            form = t.form[j]
            xc[b, j] = mu[j] + (x[i] - form * mu[j]) * exp((1 - form) * l[j])
            glik[b, j] = GX[b, i] * exp((form - 1) * l[j]) + (xc[b, j] - mu[j]) * exp(-2 * l[j])
            ls[b, j] = l[j]
        end
        theta[b, :] .= view(x, t.shared)
    end
    EffectInputs(xc, glik, ls, lambda, theta)
end

# A small linear solve that gives NaN where the system is singular, as jnp.linalg.solve does, instead of throwing.
function solve_or_nan(A::AbstractMatrix, c::AbstractVector)
    F = lu(A; check = false)
    issuccess(F) ? F \ c : fill(NaN, length(c))
end

"""
    EffectSums

The sums a candidate `rho` is scored on, per (draw, effect), weights included: `Sg = w glik`, `Sx = w xc`,
`Sgg = w glik^2`, `Sgx = w glik xc`, `Sxx = w xc^2`, `n = w` (`sums` of `q_fit`); with `prec = exp(-2 ls)`, which no
candidate changes, the regressors `X = [1, (theta - centre) / scale]` per draw and the total weight `W`.
"""
struct EffectSums
    Sg::Matrix{Float64}
    Sx::Matrix{Float64}
    Sgg::Matrix{Float64}
    Sgx::Matrix{Float64}
    Sxx::Matrix{Float64}
    n::Vector{Float64}
    prec::Matrix{Float64}
    X::Matrix{Float64}
    W::Float64
    centre::Vector{Float64}
    scale::Vector{Float64}
end

function effect_sums(E::EffectInputs, w::AbstractVector)
    W = sum(w)
    centre = vec(transpose(w) * E.theta) ./ W
    scale = sqrt.(vec(transpose(w) * (E.theta .- transpose(centre)) .^ 2) ./ W)
    scale = [s > 0 ? s : 1.0 for s in scale]
    X = hcat(ones(size(E.theta, 1)), (E.theta .- transpose(centre)) ./ transpose(scale))
    EffectSums(w .* E.glik, w .* E.xc, w .* E.glik .^ 2, w .* E.glik .* E.xc, w .* E.xc .^ 2, collect(Float64, w),
               exp.(-2 .* E.ls), X, W, centre, scale)
end

"""
    effect_profile(rho, S, E, j) -> coef, loss

For effect `j` and candidate `rho`: the weighted least-squares coefficients on `S.X` and the loss left
(`q_profile`):

    r = exp(-2 (rho + lambda)),  v = 1 / (exp(-2 ls) + r),  weight = v r^2
    A = sum weight n X X',   c = sum weight (Sg / r + Sx) X
    loss = (sum weight (Sgg / r^2 + 2 Sgx / r + Sxx) - c ⋅ coef) / W

Only draws with weight are summed, so the cost follows the draws that carry weight; `A` is symmetric, so its upper
triangle is summed and then mirrored. The method's `online_profile` takes the same terms for each draw but sums
them as array reductions, all candidates of a zoom level at once, so its sums round in another order.
"""
function effect_profile(rho::Real, S::EffectSums, E::EffectInputs, j::Integer)
    N, m = size(S.X)
    ww = zeros(N)
    cy = zeros(N)
    total = 0.0
    @inbounds for b in 1:N
        nb = S.n[b]
        nb > 0 || continue
        r = exp(-2.0 * (rho + E.lambda[b]))
        weight = (r / (S.prec[b, j] + r)) * r
        invr = 1.0 / r
        Sy = S.Sg[b, j] * invr + S.Sx[b, j]
        Syy = S.Sgg[b, j] * invr * invr + 2.0 * S.Sgx[b, j] * invr + S.Sxx[b, j]
        total += weight * Syy
        ww[b] = weight * nb
        cy[b] = weight * Sy
    end
    c = transpose(S.X) * cy
    A = transpose(S.X .* ww) * S.X
    F = cholesky(Symmetric(A, :L); check = false)
    coef = issuccess(F) ? (F \ c) : solve_or_nan(A, c)
    coef, (total - dot(c, coef)) / S.W
end

# Packed lower-triangle design operator `Pt` (`nr x M`, `M = m*(m+1)/2`) for live rows.
function _refit_build_pt(Xv::Matrix{Float64}, wv::Vector{Float64})
    nr, m = size(Xv)
    M = div(m * (m + 1), 2)
    Pt = Matrix{Float64}(undef, nr, M)
    idx = 0
    @inbounds for j in 1:m, i in j:m
        idx += 1
        for b in 1:nr
            Pt[b, idx] = wv[b] * Xv[b, j] * Xv[b, i]
        end
    end
    Pt
end

# Direct packed normal matrices when `Pt` is not materialized (huge `p * nr`).
function _refit_apply_pt_direct(Xv::Matrix{Float64}, wv::Vector{Float64}, Wmat::Matrix{Float64})
    nr, m = size(Xv)
    M = div(m * (m + 1), 2)
    nc = size(Wmat, 2)
    AP = Matrix{Float64}(undef, M, nc)
    Xw = Matrix{Float64}(undef, nr, m)
    Aq = Matrix{Float64}(undef, m, m)
    @inbounds for c in 1:nc
        for j in 1:m, b in 1:nr
            Xw[b, j] = Xv[b, j] * (wv[b] * Wmat[b, c])
        end
        mul!(Aq, transpose(Xw), Xv)
        idx = 0
        for j in 1:m, i in j:m
            idx += 1
            AP[idx, c] = Aq[i, j]
        end
    end
    AP
end

# Unpack column `c` of packed `AP` into lower triangle of `L` and factor with LAPACK `potrf!`.
function _refit_chol_packed!(L::Matrix{Float64}, AP::Matrix{Float64}, c::Int, m::Int)
    idx = 0
    @inbounds for j in 1:m
        for i in 1:j-1
            L[i, j] = 0.0
        end
        for i in j:m
            idx += 1
            v = AP[idx, c]
            isfinite(v) || return false
            L[i, j] = v
        end
    end
    _, info = LAPACK.potrf!('L', L)
    info == 0
end

# Forward substitution `‖L \ CC[:, c]‖²` without allocating or backward solving.
function _refit_fwd_norm2!(y::Vector{Float64}, L::AbstractMatrix{Float64}, CC::Matrix{Float64}, c::Int, m::Int)
    @inbounds for i in 1:m
        y[i] = CC[i, c]
    end
    total = 0.0
    @inbounds for j in 1:m
        yj = y[j] / L[j, j]
        y[j] = yj
        total += yj * yj
        for i in j+1:m
            y[i] -= L[i, j] * yj
        end
    end
    total
end

# Adaptive orthonormal basis projection `AP ≈ Pt' * Wmat` (single-pass on hits, exact fallback on residual > `tol`).
function _refit_apply_pt!(Qt::Matrix{Float64}, PQt::Matrix{Float64}, r_used::Int,
                          Pt::Matrix{Float64}, use_pt::Bool, Xv::Matrix{Float64}, wv::Vector{Float64},
                          Wmat::Matrix{Float64}, tol::Float64 = 1e-13)
    nr, nc = size(Wmat)
    m = size(Xv, 2)
    M = size(PQt, 2)
    max_r = size(Qt, 1)
    R = copy(Wmat)
    col_scale = zeros(nc)
    col_n2 = zeros(nc)
    col_fin = trues(nc)
    @inbounds for c in 1:nc
        sc = 0.0
        fin = true
        for b in 1:nr
            v = R[b, c]
            fin &= isfinite(v)
            av = abs(v)
            if av > sc
                sc = av
            end
        end
        col_fin[c] = fin
        col_scale[c] = sc
        if fin && sc > 0.0
            invs = 1.0 / sc
            s2 = 0.0
            for b in 1:nr
                v = R[b, c] * invs
                s2 += v * v
            end
            col_n2[c] = s2
        end
    end

    tol2 = tol * tol
    C_full = zeros(max_r, nc)
    if r_used > 0
        Qtu = view(Qt, 1:r_used, :)
        C0 = Qtu * R
        mul!(R, transpose(Qtu), C0, -1.0, 1.0)
        need_add = false
        @inbounds for c in 1:nc
            if col_fin[c] && col_scale[c] > 0.0
                invs = 1.0 / col_scale[c]
                s2 = 0.0
                for b in 1:nr
                    v = R[b, c] * invs
                    s2 += v * v
                end
                if s2 > tol2 * col_n2[c]
                    need_add = true
                    break
                end
            end
        end
        if !need_add
            return (transpose(view(PQt, 1:r_used, :)) * C0, r_used)
        end
        dC = Qtu * R
        mul!(R, transpose(Qtu), dC, -1.0, 1.0)
        @inbounds for c in 1:nc, k in 1:r_used
            C_full[k, c] = C0[k, c] + dC[k, c]
        end
    end

    res_n2 = zeros(nc)
    need_add2 = false
    @inbounds for c in 1:nc
        if col_fin[c] && col_scale[c] > 0.0
            invs = 1.0 / col_scale[c]
            s2 = 0.0
            for b in 1:nr
                v = R[b, c] * invs
                s2 += v * v
            end
            res_n2[c] = s2
            if s2 > tol2 * col_n2[c]
                need_add2 = true
            end
        end
    end
    if !need_add2
        AP = r_used > 0 ? (transpose(view(PQt, 1:r_used, :)) * view(C_full, 1:r_used, :)) : zeros(M, nc)
        return (AP, r_used)
    end

    r_start = r_used
    qcol = Vector{Float64}(undef, nr)
    @inbounds for _ in 1:nc
        r_used < max_r || break
        piv = 0
        max_rel2 = tol2
        for c in 1:nc
            if col_fin[c] && col_n2[c] > 0.0
                rel2 = res_n2[c] / col_n2[c]
                if rel2 > max_rel2
                    max_rel2 = rel2
                    piv = c
                end
            end
        end
        piv == 0 && break
        rn2 = res_n2[piv]
        (rn2 > 0.0 && isfinite(rn2)) || break
        invs_p = 1.0 / col_scale[piv]
        invn = 1.0 / sqrt(rn2)
        for b in 1:nr
            qcol[b] = (R[b, piv] * invs_p) * invn
        end
        for prev in 1:r_used
            dp = 0.0
            for b in 1:nr
                dp += Qt[prev, b] * qcol[b]
            end
            for b in 1:nr
                qcol[b] -= dp * Qt[prev, b]
            end
        end
        n2 = 0.0
        for b in 1:nr
            n2 += qcol[b] * qcol[b]
        end
        (n2 > 0.0 && isfinite(n2)) || break
        invn2 = 1.0 / sqrt(n2)
        r_used += 1
        for b in 1:nr
            Qt[r_used, b] = qcol[b] * invn2
        end
        for c in 1:nc
            proj = 0.0
            for b in 1:nr
                proj += Qt[r_used, b] * R[b, c]
            end
            C_full[r_used, c] = proj
            if col_fin[c] && col_scale[c] > 0.0
                invs_c = 1.0 / col_scale[c]
                sn2 = 0.0
                for b in 1:nr
                    v = R[b, c] - proj * Qt[r_used, b]
                    R[b, c] = v
                    vs = v * invs_c
                    sn2 += vs * vs
                end
                res_n2[c] = sn2
            else
                for b in 1:nr
                    R[b, c] -= proj * Qt[r_used, b]
                end
            end
        end
    end

    if r_used > r_start
        if use_pt
            mul!(view(PQt, (r_start + 1):r_used, :), view(Qt, (r_start + 1):r_used, :), Pt)
        else
            Xw = Matrix{Float64}(undef, nr, m)
            Aq = Matrix{Float64}(undef, m, m)
            @inbounds for rk in (r_start + 1):r_used
                for j in 1:m, b in 1:nr
                    Xw[b, j] = Xv[b, j] * (wv[b] * Qt[rk, b])
                end
                mul!(Aq, transpose(Xw), Xv)
                idx = 0
                for j in 1:m, i in j:m
                    idx += 1
                    PQt[rk, idx] = Aq[i, j]
                end
            end
        end
    end

    still_bad = false
    @inbounds for c in 1:nc
        if col_fin[c] && col_n2[c] > 0.0 && res_n2[c] > tol2 * col_n2[c]
            still_bad = true
            break
        end
    end
    AP = if still_bad
        use_pt ? (transpose(Pt) * Wmat) : _refit_apply_pt_direct(Xv, wv, Wmat)
    elseif r_used > 0
        transpose(view(PQt, 1:r_used, :)) * view(C_full, 1:r_used, :)
    else
        zeros(M, nc)
    end
    (AP, r_used)
end

# Group varying effect indices by identical `ls` columns (up to `G_max = 64`).
function _refit_group_varying(ls::Matrix{Float64}, is_const::BitVector)
    nr, J = size(ls)
    mid = max(1, div(1 + nr, 2))
    G_max = 64
    grp_rep = zeros(Int, G_max)
    grp_k1 = zeros(G_max)
    grp_k2 = zeros(G_max)
    grp_k3 = zeros(G_max)
    grp_cnt = zeros(Int, G_max)
    n_grp = 0
    eff_grp = zeros(Int, J)
    n_var = 0
    @inbounds for j in 1:J
        is_const[j] && continue
        n_var += 1
        k1 = nr >= 1 ? ls[1, j] : 0.0
        k2 = nr >= 1 ? ls[nr, j] : 0.0
        k3 = nr >= 1 ? ls[mid, j] : 0.0
        found = 0
        for g in 1:n_grp
            if grp_k1[g] == k1 && grp_k2[g] == k2 && grp_k3[g] == k3
                rep = grp_rep[g]
                eq = true
                for b in 1:nr
                    if ls[b, j] != ls[b, rep]
                        eq = false
                        break
                    end
                end
                if eq
                    found = g
                    break
                end
            end
        end
        if found > 0
            eff_grp[j] = found
            grp_cnt[found] += 1
        elseif n_grp < G_max
            n_grp += 1
            grp_rep[n_grp] = j
            grp_k1[n_grp] = k1
            grp_k2[n_grp] = k2
            grp_k3[n_grp] = k3
            grp_cnt[n_grp] = 1
            eff_grp[j] = n_grp
        else
            eff_grp[j] = G_max + 1
        end
    end
    grp_off = zeros(Int, G_max + 2)
    acc = 0
    for g in 1:n_grp
        grp_off[g] = acc
        acc += grp_cnt[g]
    end
    grp_off[G_max + 1] = acc
    order = Vector{Int}(undef, n_var)
    grp_cur = copy(grp_off)
    @inbounds for j in 1:J
        g = eff_grp[j]
        if g > 0
            pos = grp_cur[g] + 1
            grp_cur[g] = pos
            order[pos] = j
        end
    end
    order, eff_grp, grp_cnt, n_grp
end

function _refit_varying_block!(d::Vector{Float64}, beta::Matrix{Float64}, rho::Vector{Float64}, loss::Vector{Float64},
                               blk::AbstractVector{Int}, eff_grp::Vector{Int}, grp_cnt::Vector{Int}, n_grp::Int,
                               e_lo::Vector{Float64}, e_hi::Vector{Float64},
                               Sg::Matrix{Float64}, Sx::Matrix{Float64}, Sgg::Matrix{Float64}, Sgx::Matrix{Float64},
                               Sxx::Matrix{Float64}, ls::Matrix{Float64}, prec_all::Matrix{Float64},
                               Xv::Matrix{Float64}, wv::Vector{Float64}, exp_lv::Vector{Float64},
                               W::Float64, centre::Vector{Float64}, scale::Vector{Float64},
                               Pt::Matrix{Float64}, use_pt::Bool, levels::Int, margin::Float64)
    nr, m = size(Xv)
    p = m - 1
    M = div(m * (m + 1), 2)
    n = length(ONLINE_GRID)
    grid = collect(ONLINE_GRID)
    max_r = min(nr, 36)
    K_l2 = m <= 128 ? 8 : (m <= 256 ? 2 : 0)

    # Count occurrences of each group inside this block so multi-effect caching triggers only when reused in-block.
    blk_cnt = zeros(Int, n_grp)
    @inbounds for j in blk
        g = eff_grp[j]
        if 1 <= g <= n_grp
            blk_cnt[g] += 1
        end
    end

    Qt = zeros(max_r, nr)
    PQt = zeros(max_r, M)
    r_used = 0
    prev_grp = 0
    L1 = Array{Float64}(undef, m, m, n)
    ok1 = falses(n)
    cands1 = Vector{Float64}(undef, n)
    L2 = Array{Float64}(undef, m, m, n, max(K_l2, 1))
    ok2 = falses(n, max(K_l2, 1))
    l2_slot = zeros(Int, n)
    l2_used = 0

    Wmat = Matrix{Float64}(undef, nr, n)
    CY = Matrix{Float64}(undef, nr, n)
    CC = Matrix{Float64}(undef, m, n)
    totals = Vector{Float64}(undef, n)
    Lbuf = Matrix{Float64}(undef, m, m)
    ybuf = Vector{Float64}(undef, m)
    W1f = Matrix{Float64}(undef, nr, 1)
    CYf = Matrix{Float64}(undef, nr, 1)
    CCf = Matrix{Float64}(undef, m, 1)

    for j in blk
        g = eff_grp[j]
        same_grp = (1 <= g <= n_grp) && (g == prev_grp)
        is_multi = (1 <= g <= n_grp) && (blk_cnt[g] > 1)
        if !same_grp
            prev_grp = g
            r_used = 0
            l2_used = 0
            fill!(l2_slot, 0)
            if is_multi && levels >= 1
                lo0 = e_lo[j] - margin
                hi0 = e_hi[j] + margin
                @inbounds for c in 1:n
                    cand = lo0 + (hi0 - lo0) * grid[c]
                    cands1[c] = cand
                    rc = exp(-2.0 * cand)
                    for b in 1:nr
                        rv = rc * exp_lv[b]
                        Wmat[b, c] = (rv / (prec_all[b, j] + rv)) * rv
                    end
                end
                AP1, r_used = _refit_apply_pt!(Qt, PQt, r_used, Pt, use_pt, Xv, wv, Wmat)
                for c in 1:n
                    ok1[c] = _refit_chol_packed!(Lbuf, AP1, c, m)
                    if ok1[c]
                        @inbounds L1[:, :, c] .= Lbuf
                    end
                end
            end
        end

        lo = e_lo[j] - margin
        hi = e_hi[j] + margin
        best = 0.5 * (lo + hi)
        at1 = 1

        if levels >= 1
            if is_multi
                @inbounds for c in 1:n
                    rc = exp(-2.0 * cands1[c])
                    tot = 0.0
                    for b in 1:nr
                        rv = rc * exp_lv[b]
                        wt = (rv / (prec_all[b, j] + rv)) * rv
                        invr = 1.0 / rv
                        CY[b, c] = wt * (Sg[b, j] * invr + Sx[b, j])
                        tot += wt * (Sgg[b, j] * invr * invr + 2.0 * Sgx[b, j] * invr + Sxx[b, j])
                    end
                    totals[c] = tot
                end
                mul!(CC, transpose(Xv), CY)
                low = Inf
                for c in 1:n
                    lc = ok1[c] ? (totals[c] - _refit_fwd_norm2!(ybuf, view(L1, :, :, c), CC, c, m)) / W : NaN
                    lc = isfinite(lc) ? lc : Inf
                    if lc < low
                        low = lc
                        at1 = c
                    end
                end
                best = cands1[at1]
                lo = cands1[max(at1 - 1, 1)]
                hi = cands1[min(at1 + 1, n)]
            else
                @inbounds for c in 1:n
                    cand = lo + (hi - lo) * grid[c]
                    rc = exp(-2.0 * cand)
                    tot = 0.0
                    for b in 1:nr
                        rv = rc * exp_lv[b]
                        wt = (rv / (prec_all[b, j] + rv)) * rv
                        invr = 1.0 / rv
                        Wmat[b, c] = wt
                        CY[b, c] = wt * (Sg[b, j] * invr + Sx[b, j])
                        tot += wt * (Sgg[b, j] * invr * invr + 2.0 * Sgx[b, j] * invr + Sxx[b, j])
                    end
                    totals[c] = tot
                end
                mul!(CC, transpose(Xv), CY)
                AP1, r_used = _refit_apply_pt!(Qt, PQt, r_used, Pt, use_pt, Xv, wv, Wmat)
                low = Inf
                for c in 1:n
                    okc = _refit_chol_packed!(Lbuf, AP1, c, m)
                    lc = okc ? (totals[c] - _refit_fwd_norm2!(ybuf, Lbuf, CC, c, m)) / W : NaN
                    lc = isfinite(lc) ? lc : Inf
                    if lc < low
                        low = lc
                        at1 = c
                    end
                end
                best = lo + (hi - lo) * grid[at1]
                lo, hi = lo + (hi - lo) * grid[max(at1 - 1, 1)], lo + (hi - lo) * grid[min(at1 + 1, n)]
            end
        end

        for level in 2:levels
            if level == 2 && is_multi && K_l2 > 0 && l2_slot[at1] > 0
                slot = l2_slot[at1]
                @inbounds for c in 1:n
                    cand = lo + (hi - lo) * grid[c]
                    rc = exp(-2.0 * cand)
                    tot = 0.0
                    for b in 1:nr
                        rv = rc * exp_lv[b]
                        wt = (rv / (prec_all[b, j] + rv)) * rv
                        invr = 1.0 / rv
                        CY[b, c] = wt * (Sg[b, j] * invr + Sx[b, j])
                        tot += wt * (Sgg[b, j] * invr * invr + 2.0 * Sgx[b, j] * invr + Sxx[b, j])
                    end
                    totals[c] = tot
                end
                mul!(CC, transpose(Xv), CY)
                low_l = Inf
                at_l = 1
                for c in 1:n
                    lc = ok2[c, slot] ? (totals[c] - _refit_fwd_norm2!(ybuf, view(L2, :, :, c, slot), CC, c, m)) / W : NaN
                    lc = isfinite(lc) ? lc : Inf
                    if lc < low_l
                        low_l = lc
                        at_l = c
                    end
                end
                best = lo + (hi - lo) * grid[at_l]
                lo, hi = lo + (hi - lo) * grid[max(at_l - 1, 1)], lo + (hi - lo) * grid[min(at_l + 1, n)]
            else
                @inbounds for c in 1:n
                    cand = lo + (hi - lo) * grid[c]
                    rc = exp(-2.0 * cand)
                    tot = 0.0
                    for b in 1:nr
                        rv = rc * exp_lv[b]
                        wt = (rv / (prec_all[b, j] + rv)) * rv
                        invr = 1.0 / rv
                        Wmat[b, c] = wt
                        CY[b, c] = wt * (Sg[b, j] * invr + Sx[b, j])
                        tot += wt * (Sgg[b, j] * invr * invr + 2.0 * Sgx[b, j] * invr + Sxx[b, j])
                    end
                    totals[c] = tot
                end
                mul!(CC, transpose(Xv), CY)
                AP, r_used = _refit_apply_pt!(Qt, PQt, r_used, Pt, use_pt, Xv, wv, Wmat)
                store_l2 = (level == 2) && is_multi && (K_l2 > 0) && (l2_used < K_l2)
                slot = 0
                if store_l2
                    l2_used += 1
                    slot = l2_used
                    l2_slot[at1] = slot
                end
                low_l = Inf
                at_l = 1
                for c in 1:n
                    okc = _refit_chol_packed!(Lbuf, AP, c, m)
                    if store_l2
                        ok2[c, slot] = okc
                        if okc
                            @inbounds L2[:, :, c, slot] .= Lbuf
                        end
                    end
                    lc = okc ? (totals[c] - _refit_fwd_norm2!(ybuf, Lbuf, CC, c, m)) / W : NaN
                    lc = isfinite(lc) ? lc : Inf
                    if lc < low_l
                        low_l = lc
                        at_l = c
                    end
                end
                best = lo + (hi - lo) * grid[at_l]
                lo, hi = lo + (hi - lo) * grid[max(at_l - 1, 1)], lo + (hi - lo) * grid[min(at_l + 1, n)]
            end
        end

        rc = exp(-2.0 * best)
        tot_f = 0.0
        @inbounds for b in 1:nr
            rv = rc * exp_lv[b]
            wt = (rv / (prec_all[b, j] + rv)) * rv
            invr = 1.0 / rv
            W1f[b, 1] = wt
            CYf[b, 1] = wt * (Sg[b, j] * invr + Sx[b, j])
            tot_f += wt * (Sgg[b, j] * invr * invr + 2.0 * Sgx[b, j] * invr + Sxx[b, j])
        end
        mul!(CCf, transpose(Xv), CYf)
        APf, r_used = _refit_apply_pt!(Qt, PQt, r_used, Pt, use_pt, Xv, wv, W1f)
        if _refit_chol_packed!(Lbuf, APf, 1, m)
            ccv = vec(CCf)
            coef = Cholesky(Lbuf, 'L', 0) \ ccv
            loss[j] = (tot_f - dot(ccv, coef)) / W
        else
            coef = fill(NaN, m)
            loss[j] = NaN
        end
        s = coef[1]
        @inbounds for k in 1:p
            bk = coef[k + 1] / scale[k]
            beta[j, k] = bk
            s -= bk * centre[k]
        end
        d[j] = s
        rho[j] = best
    end
end

"""
    refit_effects(E, w; levels = 4, margin = 6.0, tasks = 1) -> d, beta, rho, loss

The effects' part of the chart on draws `E` with weights `w`. Per effect `rho` is searched
from `margin` below the lowest to `margin` above the highest `ls - lambda` among the draws with weight, on 33 points;
each of `levels` levels narrows the bracket to the neighbours of the best point (a sixteenth of it). Pass `tasks > 1`
to spread varying-scale effects over `tasks` Julia threads (`tasks = 1` by default).
"""
function refit_effects(E::EffectInputs, w::AbstractVector; levels::Integer = 4, margin::Real = 6.0, tasks::Integer = 1)
    tasks >= 1 || throw(ArgumentError("tasks must be at least 1, got $tasks"))
    S = effect_sums(E, w)
    N, J = size(E.xc)
    p = size(E.theta, 2)
    m = p + 1
    n = length(ONLINE_GRID)
    grid = collect(ONLINE_GRID)
    margin_f = Float64(margin)
    levels_i = Int(levels)
    d, beta, rho, loss = zeros(J), zeros(J, p), zeros(J), zeros(J)
    J == 0 && return d, beta, rho, loss

    live_rows = findall(>(0), w)
    nr = length(live_rows)
    Xv = S.X[live_rows, :]
    wv = S.n[live_rows]
    lv = Float64.(E.lambda[live_rows])
    exp_lv = exp.(-2.0 .* lv)
    ls = Float64.(E.ls[live_rows, :])
    prec_all = S.prec[live_rows, :]
    Sg = S.Sg[live_rows, :]
    Sx = S.Sx[live_rows, :]
    Sgg = S.Sgg[live_rows, :]
    Sgx = S.Sgx[live_rows, :]
    Sxx = S.Sxx[live_rows, :]
    glik_v = Float64.(E.glik[live_rows, :])
    xc_v = Float64.(E.xc[live_rows, :])

    lv_lo, lv_hi = Inf, -Inf
    lv_fin = true
    @inbounds for b in 1:nr
        v = lv[b]
        lv_fin &= isfinite(v)
        lv_lo = min(lv_lo, v)
        lv_hi = max(lv_hi, v)
    end
    lambda_const = lv_fin && (lv_lo == lv_hi) && isfinite(lv_lo)

    e_lo = Vector{Float64}(undef, J)
    e_hi = Vector{Float64}(undef, J)
    is_const = falses(J)
    any_const = false
    any_var = false
    @inbounds for j in 1:J
        lo_j, hi_j = Inf, -Inf
        fin_j = true
        for b in 1:nr
            eb = ls[b, j] - lv[b]
            fin_j &= isfinite(eb)
            lo_j = min(lo_j, eb)
            hi_j = max(hi_j, eb)
        end
        e_lo[j] = lo_j
        e_hi[j] = hi_j
        cj = lambda_const && fin_j && (lo_j == hi_j) && isfinite(lo_j)
        is_const[j] = cj
        any_const |= cj
        any_var |= !cj
    end

    if any_const
        A_base = transpose(Xv .* wv) * Xv
        F_base = cholesky(Symmetric(A_base, :L); check = false)
        ok_base = issuccess(F_base)
        CG_all = transpose(Xv) * Sg
        CX_all = transpose(Xv) * Sx
        @inbounds for j in 1:J
            is_const[j] || continue
            e0 = e_lo[j]
            p0 = exp(-2.0 * (e0 + lv_lo))
            lo = e0 - margin_f
            hi = e0 + margin_f
            cg = view(CG_all, :, j)
            cx = view(CX_all, :, j)
            u = ok_base ? (F_base \ cg) : fill(NaN, m)
            v = ok_base ? (F_base \ cx) : fill(NaN, m)
            sum_gg = 0.0
            sum_gx = 0.0
            sum_xx = 0.0
            for b in 1:nr
                wb = wv[b]
                gb = glik_v[b, j]
                xb = xc_v[b, j]
                sum_gg += wb * gb * gb
                sum_gx += wb * gb * xb
                sum_xx += wb * xb * xb
            end
            r_gg = sum_gg - dot(cg, u)
            r_gx = 2.0 * sum_gx - (dot(cg, v) + dot(cx, u))
            r_xx = sum_xx - dot(cx, v)
            best = 0.5 * (lo + hi)
            for _ in 1:levels_i
                low = Inf
                at = 1
                for i in 1:n
                    cand = lo + (hi - lo) * grid[i]
                    rv = exp(-2.0 * (cand + lv_lo))
                    wt = (rv / (p0 + rv)) * rv
                    invr = 1.0 / rv
                    ok_c = isfinite(wt) && wt > 0.0 && isfinite(invr)
                    lv_c = ok_c ? (wt * (r_gg * invr * invr + r_gx * invr + r_xx) / S.W) : NaN
                    lv_c = isfinite(lv_c) ? lv_c : Inf
                    if lv_c < low
                        low = lv_c
                        at = i
                    end
                end
                best = lo + (hi - lo) * grid[at]
                lo, hi = lo + (hi - lo) * grid[max(at - 1, 1)], lo + (hi - lo) * grid[min(at + 1, n)]
            end
            rv = exp(-2.0 * (best + lv_lo))
            wt = (rv / (p0 + rv)) * rv
            invr = 1.0 / rv
            ok_c = isfinite(wt) && wt > 0.0 && isfinite(invr)
            loss[j] = ok_c ? (wt * (r_gg * invr * invr + r_gx * invr + r_xx) / S.W) : NaN
            s = u[1] * invr + v[1]
            for k in 1:p
                bk = (u[k + 1] * invr + v[k + 1]) / S.scale[k]
                beta[j, k] = bk
                s -= bk * S.centre[k]
            end
            d[j] = s
            rho[j] = best
        end
    end

    if any_var
        M = div(m * (m + 1), 2)
        use_pt = M * nr <= 20000000
        Pt = use_pt ? _refit_build_pt(Xv, wv) : zeros(1, 1)
        order, eff_grp, grp_cnt, n_grp = _refit_group_varying(ls, is_const)
        nv = length(order)
        nb = min(Int(tasks), nv)
        if nb <= 1
            _refit_varying_block!(d, beta, rho, loss, order, eff_grp, grp_cnt, n_grp, e_lo, e_hi,
                                  Sg, Sx, Sgg, Sgx, Sxx, ls, prec_all, Xv, wv, exp_lv,
                                  S.W, S.centre, S.scale, Pt, use_pt, levels_i, margin_f)
        else
            jobs = map(1:nb) do t_idx
                i1 = div((t_idx - 1) * nv, nb) + 1
                i2 = div(t_idx * nv, nb)
                blk = view(order, i1:i2)
                Threads.@spawn _refit_varying_block!(d, beta, rho, loss, blk, eff_grp, grp_cnt, n_grp, e_lo, e_hi,
                                                     Sg, Sx, Sgg, Sgx, Sxx, ls, prec_all, Xv, wv, exp_lv,
                                                     S.W, S.centre, S.scale, Pt, use_pt, levels_i, margin_f)
            end
            foreach(wait, jobs)
        end
    end

    d, beta, rho, loss
end

"""
    bam_full_step(m0, S0, z, g, w; lambda = FULL_STEP) -> m, S

Batch-and-Match's update of a Gaussian `N(m0, S0)` on draws `z` (rows) with gradients `g` and weights `w`
(Cai et al. 2024), in its symmetric form, through two symmetric eigendecompositions of size p.
"""
function bam_full_step(m0::AbstractVector, S0::AbstractMatrix, z::AbstractMatrix, g::AbstractMatrix,
                       w::AbstractVector; lambda::Real = FULL_STEP)
    wn = w ./ sum(w)
    zbar, gbar = vec(transpose(wn) * z), vec(transpose(wn) * g)
    dz, dg = z .- transpose(zbar), g .- transpose(gbar)
    C, Gam = transpose(dz .* wn) * dz, transpose(dg .* wn) * dg
    U = lambda .* Gam .+ (lambda / (1 + lambda)) .* (gbar * transpose(gbar))
    V = S0 .+ lambda .* C .+ (lambda / (1 + lambda)) .* ((m0 .- zbar) * transpose(m0 .- zbar))
    ev, Q = eigen(Symmetric(0.5 .* (V .+ transpose(V))))
    Vh = (Q .* transpose(sqrt.(max.(ev, 0.0)))) * transpose(Q)
    M = Vh * U * Vh
    ea, R = eigen(Symmetric(0.5 .* (M .+ transpose(M))))   # jnp.linalg.eigh symmetrizes its input
    mid = (R ./ transpose(1.0 .+ sqrt.(1.0 .+ 4.0 .* max.(ea, 0.0)))) * transpose(R)
    S = 2.0 .* Vh * mid * Vh
    S = 0.5 .* (S .+ transpose(S))
    m = m0 ./ (1 + lambda) .+ (lambda / (1 + lambda)) .* (S * gbar .+ zbar)
    m, S
end

# Lower Cholesky factor, NaN where the matrix is not positive definite (as jnp.linalg.cholesky).
function cholesky_or_nan(S::AbstractMatrix)
    F = cholesky(Symmetric(S, :L); check = false)
    issuccess(F) ? Matrix(F.L) : fill(NaN, size(S))
end

"""
    RefitInfo

What a refit reports: the chart's loss per effect and per whitened shared value on the weighted draws, how many
effects kept their old numbers because their fit was not finite, and whether the Gaussian did.
"""
struct RefitInfo
    effect_loss::Vector{Float64}
    pop_loss::Vector{Float64}
    effects_kept::Int
    gaussian_kept::Bool
end

"""
    refit_chart(t, X, GX, w, old; levels = 4, tasks = 1) -> Chart, RefitInfo

The chart of the weighted draws `X` (model points, rows) with the model's gradients `GX`:
the effects first, then the shared values' Gaussian in the new chart. An effect whose fit is not finite keeps its
numbers in `old`; a Gaussian that is not finite stays as it was. Rows with weight 0 do not enter. Pass `tasks > 1`
to spread varying-scale effects over `tasks` Julia threads (`tasks = 1` by default).
"""
function refit_chart(t::Target, X::AbstractMatrix, GX::AbstractMatrix, w::AbstractVector, old::Chart;
                     levels::Integer = 4, tasks::Integer = 1)
    tasks >= 1 || throw(ArgumentError("tasks must be at least 1, got $tasks"))
    used = findall(>(0), w)
    Xu, Gu, wu = X[used, :], GX[used, :], w[used]
    E = effect_inputs(t, Xu, Gu)
    d, beta, rho, loss = refit_effects(E, wu; levels, tasks)
    kept = 0
    for j in eachindex(d)
        if !(isfinite(loss[j]) && isfinite(d[j]) && isfinite(rho[j]) && all(isfinite, view(beta, j, :)))
            d[j], rho[j] = old.d[j], old.rho[j]
            beta[j, :] .= view(old.beta, j, :)
            kept += 1
        end
    end
    effects = Chart(d, beta, rho, old.m, old.L)
    N, dim = size(Xu)
    q, g = zeros(N, dim), zeros(N, dim)
    for b in 1:N
        qb, gb = chart_point(t, effects, view(Xu, b, :), view(Gu, b, :))
        q[b, :] .= qb
        g[b, :] .= gb
    end
    wn = wu ./ sum(wu)
    effect_loss = vec(transpose(wn) * (g[:, t.effects] .+ q[:, t.effects]) .^ 2)
    z, gz = q[:, t.shared], g[:, t.shared]
    zbar = vec(transpose(wn) * z)
    cov = transpose((z .- transpose(zbar)) .* wn) * (z .- transpose(zbar))
    m, S = bam_full_step(zbar, cov, z, gz, wu)
    L = cholesky_or_nan(S)
    fine = all(isfinite, L) && all(isfinite, m)
    fine || ((m, L) = (copy(old.m), copy(old.L)))
    zeta = transpose(LowerTriangular(L) \ transpose(z .- transpose(m)))
    pop_loss = vec(transpose(wn) * (gz * L .+ zeta) .^ 2)
    Chart(d, beta, rho, m, L), RefitInfo(effect_loss, pop_loss, kept, !fine)
end
