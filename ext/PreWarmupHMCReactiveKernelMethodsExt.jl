module PreWarmupHMCReactiveKernelMethodsExt

# The recipe's lane step as a ReactiveKernelMethods method: the state of one lane as equations, the step as ordered
# updates of that state. The plain Julia step (`PreWarmupHMC.step!`) is what this is checked against: from the same
# state both take the same step, with the same number of gradients.
#
# There are two states with the same step. `plain_point` works in the coordinates of the function it is handed, and
# everything in it is written so that it can be emitted. `lane_point` works in the lane coordinates of the recipe's
# stand-ins, which are still Julia functions handed to it.

using PreWarmupHMC
using PreWarmupHMC: Target, StandIns, MEMORY, GRADIENT_TOLERANCE, GAIN_TOLERANCE, dimension
using PreWarmupHMC: online_training_weights, online_select_chart,
                    online_learning_moments, online_learning_shift, online_refit_due,
                    online_carried_metric, online_metric_column_loss
import ReactiveKernels
using ReactiveKernels: @traceable, rk_try_qr, rk_try_symmetric_eigen, rk_try_triangular_solve
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel, normal_quantile, normalized_log_weights, chain_halves, values_change
using LinearAlgebra: UpperTriangular, dot, norm
using Statistics: median

# How many step lengths one direction can be tried at: 17 while the bracket doubles, 10 while it shrinks, 60 halvings.
const TRIED = 87

# What a lane's status says, as the numbers the method carries. 5 is not a status of a lane: see `lane_step!`.
const STATUS = (:moving, :gain_below_tolerance, :gradient_below_tolerance, :no_step_gains, :nonfinite_coordinates)

"""
    fixed_direction(Q, G, usable, blocks, shared_index, by_blocks) -> step, pairs

`PreWarmupHMC.direction` on fixed shapes: the stored points and their gradients are the columns of `Q` and `G`,
newest last, and only the last `usable` columns count. A pair of neighbouring columns that is left out (it lies
before the usable columns, or shows no positive curvature) is skipped where `direction` drops it from its lists.
The arithmetic is `direction`'s, operation for operation.

`by_blocks` chooses the first metric: `false` is one number for all coordinates; `true` is 1 for every effect's
coordinate and one number for the shared parameters, which `blocks` marks and `shared_index` lists.
"""
@traceable function fixed_direction(Q, G, usable, blocks, shared_index, by_blocks)
    M = size(Q, 2)
    g = G[:, M]
    sy = zeros(M - 1)                       # per pair the curvature it shows; 0 for a pair that is left out
    pairs = 0
    newest = 0
    for i in 1:M-1
        s = Q[:, i+1] - Q[:, i]
        y = -(G[:, i+1] - G[:, i])          # the minimized function is minus the log density
        c = dot(s, y)
        if (i >= M - usable + 1) & isfinite(c) & (c > 1e-12 * sqrt(dot(s, s) * dot(y, y)))
            sy[i] = c
            pairs += 1
            newest = i
        end
    end
    r = -g
    alpha = zeros(M - 1)
    for k in 1:M-1
        i = M - k
        if sy[i] > 0
            s = Q[:, i+1] - Q[:, i]
            y = -(G[:, i+1] - G[:, i])
            a = dot(s, r) / sy[i]
            alpha[i] = a
            r = r .- a .* y
        end
    end
    if pairs > 0
        s = Q[:, newest+1] - Q[:, newest]
        y = -(G[:, newest+1] - G[:, newest])
        whole = sy[newest] / dot(y, y)
        if by_blocks
            sp = s[shared_index]
            yp = y[shared_index]
            gamma = (dot(yp, yp) > 0) & (dot(sp, yp) > 0) ? dot(sp, yp) / dot(yp, yp) : whole
            r = ifelse.(blocks, r .* gamma, r)
        else
            r = r .* whole
        end
    end
    for i in 1:M-1
        if sy[i] > 0
            s = Q[:, i+1] - Q[:, i]
            y = -(G[:, i+1] - G[:, i])
            beta = dot(y, r) / sy[i]
            r = r .+ (alpha[i] - beta) .* s
        end
    end
    step = pairs > 0 ? -r : g ./ max(norm(g), 1.0)
    (step, pairs)
end

# A new point behind the stored ones: the oldest column leaves. After a failed search (`forget`) only the new point
# stays, in every column.
@traceable remember_points(X, x, forget) = forget ? repeat(x, 1, size(X, 2)) : hcat(X[:, 2:end], x)
@traceable remember_values(LP, lp, forget) = forget ? fill(lp, length(LP)) : vcat(LP[2:end], lp)

# What the search carries between its statements, and what the caller sets once: every one of these is a source of
# the state, since a method's update can only write, and return, sources.
const SEARCH_SOURCES = [:p, :pairs, :which, :alpha, :next,
    :a_prev, :phi_prev, :dphi_prev, :a_lo, :phi_lo, :dphi_lo, :a_hi, :phi_hi, :dphi_hi,
    :doublings, :zooms, :halvings, :phase, :found, :fallback, :from_list, :small,
    :phi_now, :dphi_now, :gain_bound, :tried_alpha, :tried_phi, :tried_dphi, :tried_count, :slots, :halves,
    :saved_alpha, :saved_f, :saved_x, :saved_lp, :saved_gx, :saved_finite,
    :cur_f, :cur_x, :cur_lp, :cur_gx, :cur_finite,
    :evaluations, :status, :blocks, :shared_index, :by_blocks]

# The equations both states share. The first set needs the stored points in the coordinates the step works in (`Q`,
# `G`, of which `usable` count), and the newest of them (`q`, `f`, `g`). It gives the two directions and the point
# `trial` to evaluate.
const DIRECTION_EQUATIONS = quote
    largest = maximum(abs.(g))
    steepest = g ./ max(norm(g), 1.0)
    quasi = fixed_direction(Q, G, usable, blocks, shared_index, by_blocks)
    quasi_step = quasi[1]
    quasi_pairs = quasi[2]
    ascent = all(isfinite.(quasi_step)) & (dot(quasi_step, g) > 0)

    slope = dot(g, p)
    bound = -f - 1e-4 * alpha * slope   # the minimized function gains enough at `alpha` when it is at most this
    trial = q .+ alpha .* p
end

# The second set needs the evaluation at `trial`: `e_f` and `e_gq` in the step's coordinates, `e_finite`, and what
# the lane stores of it (`e_x`, `e_lp`, `e_gx`).
#
# The search along a direction `p` reads the log density at `q + alpha p` through `phi` and `dphi` (the minimized
# function is minus the log density): these are recomputed, with one gradient of the model, whenever `alpha` or `p`
# has changed. The lengths tried along the current direction are kept (`tried_*`) so that none is evaluated twice.
# The newest evaluation is kept whole (`cur_*`), and so is, of the lengths that are a halving length (1, 1/2, 1/4,
# ...) and gain enough, the one at the largest (`saved_*`): that is the one a halving search would take.
const SEARCH_EQUATIONS = quote
    phi = ifelse(e_finite, -e_f, 1e30)  # not finite: a very high value, so a search backs off
    dphi = ifelse(e_finite, -dot(e_gq, p), 0.0)

    same = tried_alpha .== alpha
    hit = any(same)
    hit_phi = sum(ifelse.(same, tried_phi, 0.0))
    hit_dphi = sum(ifelse.(same, tried_dphi, 0.0))
    halving_length = any(halves .== alpha)

    # The minimizer of the cubic through the two ends of the bracket, as LineSearches.jl 7.8 computes it
    # (Nocedal and Wright, 2nd edition, equation 3.59), or the bracket's middle when that leaves the bracket.
    in_order = a_lo < a_hi
    a1 = ifelse(in_order, a_lo, a_hi)
    a2 = ifelse(in_order, a_hi, a_lo)
    phi1 = ifelse(in_order, phi_lo, phi_hi)
    phi2 = ifelse(in_order, phi_hi, phi_lo)
    dphi1 = ifelse(in_order, dphi_lo, dphi_hi)
    dphi2 = ifelse(in_order, dphi_hi, dphi_lo)
    d1 = 3 * (phi1 - phi2) / (a2 - a1) + dphi1 + dphi2
    size_of = max(max(abs(d1), abs(dphi1)), abs(dphi2))
    radicand = (d1 / size_of)^2 - (dphi1 / size_of) * (dphi2 / size_of)
    d2 = size_of * sqrt(ifelse(radicand > 0, radicand, 0.0))
    cubic = a2 - (a2 - a1) * ((dphi2 + d2 - d1) / (dphi2 - dphi1 + 2 * d2))
    interpolated = ifelse((min(a1, a2) < cubic) & (cubic < max(a1, a2)), cubic, (a1 + a2) / 2)

    remembered_X = remember_points(X, cur_x, fallback)
    remembered_GX = remember_points(GX, cur_gx, fallback)
    remembered_LP = remember_values(LP, cur_lp, fallback)
end

statements(block) = filter(x -> !(x isa LineNumberNode), block.args)

# The state of one lane within one step, in the coordinates of the function `target`, which returns the log density
# and its gradient at a point.
#
# What the lane remembers, newest last: `X` and `GX` (one stored point and its gradient per column), `LP` (their
# log densities) and `count` (how many of the columns are stored points; the columns before them repeat the oldest
# stored point).
@eval @kernel plain_point(X, GX, LP, count, $(SEARCH_SOURCES...), target) = begin
    Q = X
    G = GX
    q = X[:, $MEMORY]
    f = LP[$MEMORY]
    g = GX[:, $MEMORY]
    usable = count
    $(statements(DIRECTION_EQUATIONS)...)
    there = target(trial)
    e_f = there[1]
    e_gq = there[2]
    e_x = trial
    e_lp = e_f
    e_gx = e_gq
    e_finite = isfinite(e_f) & all(isfinite.(trial)) & all(isfinite.(e_gq))
    $(statements(SEARCH_EQUATIONS)...)
end

# The same in the lane coordinates of the recipe's stand-ins, which `control` holds. The lane remembers its points
# in the model's coordinates. Two functions come from outside: `rewrite` writes the stored points in the lane
# coordinates of the stand-ins, and `evaluate` takes one gradient of the model at a point given in lane coordinates.
@eval @kernel lane_point(X, GX, LP, count, control, $(SEARCH_SOURCES...), rewrite, evaluate) = begin
    written = rewrite(X, GX, LP, count, control)
    Q = written[1]                      # the stored points in lane coordinates
    G = written[2]                      # and the gradients of the log density there
    q = written[3]                      # the newest of them: where the lane is
    f = written[4]
    g = written[5]
    usable = written[6]                 # how many stored points can be written in these coordinates (0: not even the newest)
    $(statements(DIRECTION_EQUATIONS)...)
    there = evaluate(trial, control)
    e_f = there[1]
    e_gq = there[2]
    e_x = there[3]
    e_lp = there[4]
    e_gx = there[5]
    e_finite = there[6]
    $(statements(SEARCH_EQUATIONS)...)
end

# The value and slope at the step length `alpha`, into `phi_now` and `dphi_now`: read from the lengths already tried
# along this direction, or with one gradient of the model, whose result is then kept in `cur_*`.
#
# The method is compiled without run-time marks of what is current, so every read of a recomputed value stands
# where that is the same on every way there: `alpha` is assigned right before each call of this.
@kernel probe!(s) = begin
    s.gain_bound = s.bound
    if s.hit
        s.phi_now = s.hit_phi
        s.dphi_now = s.hit_dphi
        s.from_list = true
    else
        s.phi_now = s.phi
        s.dphi_now = s.dphi
        s.cur_f = s.e_f
        s.cur_x = s.e_x
        s.cur_lp = s.e_lp
        s.cur_gx = s.e_gx
        s.cur_finite = s.e_finite
        s.from_list = false
        s.evaluations = s.evaluations + 1
        s.tried_count = s.tried_count + 1
        s.tried_phi = ifelse.(s.slots .== s.tried_count, s.phi_now, s.tried_phi)
        s.tried_dphi = ifelse.(s.slots .== s.tried_count, s.dphi_now, s.tried_dphi)
        if s.halving_length & (s.phi_now <= s.gain_bound) & (s.alpha > s.saved_alpha)
            s.saved_alpha = s.alpha
            s.saved_f = s.cur_f
            s.saved_x = s.cur_x
            s.saved_lp = s.cur_lp
            s.saved_gx = s.cur_gx
            s.saved_finite = s.cur_finite
        end
        s.tried_alpha = ifelse.(s.slots .== s.tried_count, s.alpha, s.tried_alpha)
    end
end

# A step length along `p` that satisfies the strong Wolfe conditions (constants 1e-4 and 0.9), found the way
# LineSearches.jl 7.8's `StrongWolfe` finds it from the first length 1: the length is doubled until a bracket holds
# such a length (`phase` 0), then the bracket is shrunk by cubic interpolation, at most 10 times (`phase` 1). `found`
# says whether there is one; `phase` 3 is the search giving up, where LineSearches.jl throws. `next` is the length to
# try next: it is computed where the bracket has just changed.
@kernel wolfe!(s) = begin
    s.found = false
    s.tried_count = 0
    s.tried_alpha = s.tried_alpha .* NaN
    s.saved_alpha = 0.0
    s.phase = 3
    if isfinite(s.f) & isfinite(s.slope) & !(-s.slope > 0)
        s.phase = 0
    end
    s.a_prev = 0.0
    s.phi_prev = -s.f
    s.dphi_prev = -s.slope
    s.next = 1.0
    s.doublings = 1
    while s.phase == 0
        if s.next < 65536.0
            s.alpha = s.next
            probe!(s)
            if (s.phi_now > s.gain_bound) | ((s.phi_now >= s.phi_prev) & (s.doublings > 1))
                s.a_lo = s.a_prev
                s.phi_lo = s.phi_prev
                s.dphi_lo = s.dphi_prev
                s.a_hi = s.alpha
                s.phi_hi = s.phi_now
                s.dphi_hi = s.dphi_now
                s.next = s.interpolated
                s.phase = 1
            else
                if abs(s.dphi_now) <= 0.9 * s.slope
                    s.found = true
                    s.phase = 2
                else
                    if s.dphi_now >= 0
                        s.a_lo = s.alpha
                        s.phi_lo = s.phi_now
                        s.dphi_lo = s.dphi_now
                        s.a_hi = s.a_prev
                        s.phi_hi = s.phi_prev
                        s.dphi_hi = s.dphi_prev
                        s.next = s.interpolated
                        s.phase = 1
                    else
                        s.a_prev = s.alpha
                        s.phi_prev = s.phi_now
                        s.dphi_prev = s.dphi_now
                        s.next = 2.0 * s.alpha
                        s.doublings = s.doublings + 1
                    end
                end
            end
        else
            s.phase = 3
        end
    end
    s.zooms = 0
    while s.phase == 1
        if s.zooms < 10
            s.zooms = s.zooms + 1
            s.alpha = s.next
            probe!(s)
            if (s.phi_now > s.gain_bound) | (s.phi_now > s.phi_lo)
                s.a_hi = s.alpha
                s.phi_hi = s.phi_now
                s.dphi_hi = s.dphi_now
                s.next = s.interpolated
            else
                if abs(s.dphi_now) <= 0.9 * s.slope
                    s.found = true
                    s.phase = 2
                else
                    if s.dphi_now * (s.a_hi - s.a_lo) >= 0
                        s.a_hi = s.a_lo
                        s.phi_hi = s.phi_lo
                        s.dphi_hi = s.dphi_lo
                    end
                    s.a_lo = s.alpha
                    s.phi_lo = s.phi_now
                    s.dphi_lo = s.dphi_now
                    s.next = s.interpolated
                end
            end
        else
            s.phase = 3
        end
    end
    if s.found
        s.found = isfinite(s.alpha) & (s.alpha > 0)
    end
end

# One step of the lane: the L-BFGS direction with the strong Wolfe search; when that finds nothing, the same search
# along the gradient, and the stored points are forgotten after the step; when that finds nothing either, the step
# is halved until it gains. `status` 0 says the lane goes on. The two tolerances and the number of stored points are
# the plain step's, handed in.
@kernel lane_step!(s; gradient_tolerance, gain_tolerance, memory) = begin
    s.status = 0
    s.evaluations = 0
    s.fallback = false
    s.found = false
    s.from_list = false
    s.small = false
    s.which = 1
    s.doublings = 0
    s.zooms = 0
    s.halvings = -1
    if s.usable == 0
        s.status = 4
    else
        if s.largest <= gradient_tolerance
            s.status = 2
        else
            if s.ascent
                s.p = s.quasi_step
                s.pairs = s.quasi_pairs
            else
                s.p = s.steepest
                s.pairs = 0
            end
            wolfe!(s)
            if !s.found
                s.fallback = true
                if s.pairs > 0
                    s.p = s.steepest
                    s.pairs = 0
                    s.which = 2
                    wolfe!(s)
                end
            end
            if !s.found
                s.next = 1.0
                s.halvings = 0
                while (s.halvings < 60) & !s.found
                    s.alpha = s.next
                    probe!(s)
                    if s.phi_now <= s.gain_bound
                        s.found = true
                    else
                        s.next = 0.5 * s.alpha
                        s.halvings = s.halvings + 1
                    end
                end
            end
            if s.found
                # A length read from the tried ones is taken only by the halving, which takes the largest halving
                # length that gains enough: the one whose evaluation is kept whole. Anything else is a defect.
                if s.from_list & !(s.alpha == s.saved_alpha)
                    s.status = 5
                else
                    if s.from_list
                        s.cur_f = s.saved_f
                        s.cur_x = s.saved_x
                        s.cur_lp = s.saved_lp
                        s.cur_gx = s.saved_gx
                        s.cur_finite = s.saved_finite
                    end
                    if s.cur_finite
                        s.small = !s.fallback & (s.cur_f - s.f <= gain_tolerance * max(max(abs(s.f), abs(s.cur_f)), 1.0))
                        s.X = s.remembered_X
                        s.GX = s.remembered_GX
                        s.LP = s.remembered_LP
                        s.count = ifelse(s.fallback, 1, min(s.count + 1, memory))
                        if s.small
                            s.status = 1
                        end
                    else
                        s.status = 3
                    end
                end
            else
                s.status = 3
            end
        end
    end
end

# The two functions of a target that the step in lane coordinates needs, on the fixed shapes the method carries.
function supplied(t::Target)
    stand_ins(control) = StandIns(control.D, control.B, control.kappa)
    finite(w) = all(isfinite, w[1]) && isfinite(w[2]) && all(isfinite, w[3])
    function rewrite(X, GX, LP, count, control)
        S = stand_ins(control)
        d, M = size(X)
        Q, G = zeros(d, M), zeros(d, M)
        q, f, g = zeros(d), NaN, zeros(d)
        all_finite = true
        for k in 1:M
            w = PreWarmupHMC.rewrite(t, S, view(X, :, k), view(GX, :, k), LP[k])
            Q[:, k] .= w[1]
            G[:, k] .= w[3]
            all_finite &= finite(w)
            k == M && ((q, f, g) = w)
        end
        usable = all_finite ? Int(count) : (finite((q, f, g)) ? 1 : 0)
        (Q, G, q, f, g, usable)
    end
    function evaluate(trial, control)
        e = PreWarmupHMC.evaluate(t, stand_ins(control), trial)
        (e.f, e.gq, e.x, e.lp, e.gx, e.finite)
    end
    (; rewrite, evaluate)
end

"""
    ReactiveLaneStep

The lane step of `PreWarmupHMC` as a ReactiveKernelMethods method, prepared for one target or one function. Made by
`reactive_lane_step(target)` or `reactive_lbfgs_step(value_and_gradient, d)`; `reactive_step` takes one step.
`sampler` is the compiled method. To emit JAX, run `import ReactiveKernelsJAX` before
`ReactiveKernelMethods.jax_source(method.sampler)`.
"""
struct ReactiveLaneStep{S,W}
    sampler::S
    prepared::W
    with_standins::Bool
end

# Example values of every source the search carries: they give the method its shapes and are overwritten in a step.
function search_inputs(d::Integer, blocks, shared_index, by_blocks::Bool)
    v = zeros(d)
    (; p = v, pairs = 0, which = 1, alpha = 1.0, next = 1.0,
       a_prev = 0.0, phi_prev = 0.0, dphi_prev = 0.0, a_lo = 0.0, phi_lo = 0.0, dphi_lo = 0.0,
       a_hi = 0.0, phi_hi = 0.0, dphi_hi = 0.0,
       doublings = 0, zooms = 0, halvings = 0, phase = 0, found = false, fallback = false, from_list = false, small = false,
       phi_now = 0.0, dphi_now = 0.0, gain_bound = 0.0, tried_alpha = fill(NaN, TRIED), tried_phi = zeros(TRIED), tried_dphi = zeros(TRIED),
       tried_count = 0, slots = collect(1:TRIED), halves = [2.0^-k for k in 0:59],
       saved_alpha = 0.0, saved_f = 0.0, saved_x = v, saved_lp = 0.0, saved_gx = v, saved_finite = false,
       cur_f = 0.0, cur_x = v, cur_lp = 0.0, cur_gx = v, cur_finite = false,
       evaluations = 0, status = 0, blocks, shared_index, by_blocks,
       gradient_tolerance = GRADIENT_TOLERANCE, gain_tolerance = GAIN_TOLERANCE, memory = MEMORY)
end

const OUTPUTS = (:X, :GX, :LP, :count, :status, :evaluations, :alpha, :which, :fallback, :cur_f,
                 :doublings, :zooms, :halvings, :from_list)

function PreWarmupHMC.reactive_lane_step(t::Target; metric::Symbol = :blocks)
    metric in (:blocks, :scalar) || throw(ArgumentError("metric is :blocks or :scalar, got :$metric"))
    d, J, shared = dimension(t), length(t.effects), length(t.shared)
    v, m = zeros(d), zeros(d, MEMORY)
    control = (; D = zeros(J), B = zeros(J, shared), kappa = zeros(J))
    inputs = (; X = m, GX = m, LP = zeros(MEMORY), count = 1, control,
              search_inputs(d, [i in t.shared for i in 1:d], collect(Int, t.shared), metric === :blocks)...)
    hints = (; written = (m, m, v, 0.0, v, 1), quasi = (v, 0), there = (0.0, v, v, 0.0, v, true),
        remembered_X = m, remembered_GX = m, remembered_LP = zeros(MEMORY), steepest = v)
    sampler = compile_state_transition(lane_point, lane_step!, inputs; bindings = supplied(t), hints, outputs = OUTPUTS)
    ReactiveLaneStep(sampler, prepare_julia(sampler), true)
end

function PreWarmupHMC.reactive_lbfgs_step(value_and_gradient, d::Integer)
    d > 0 || throw(ArgumentError("the number of coordinates must be positive, got $d"))
    v, m = zeros(d), zeros(d, MEMORY)
    inputs = (; X = m, GX = m, LP = zeros(MEMORY), count = 1, search_inputs(d, fill(true, d), collect(1:d), false)...)
    hints = (; q = v, g = v, quasi = (v, 0), there = (0.0, v), remembered_X = m, remembered_GX = m, remembered_LP = zeros(MEMORY), steepest = v)
    sampler = compile_state_transition(plain_point, lane_step!, inputs; bindings = (; target = value_and_gradient), hints, outputs = OUTPUTS)
    ReactiveLaneStep(sampler, prepare_julia(sampler), false)
end

function after(out)
    out.status == 5 && error("the lane step took the step length $(out.alpha) from the lengths it had tried, without having kept the " *
                             "model's evaluation there. This is a defect of the method version of PreWarmupHMC's step.")
    (; X = copy(out.X), GX = copy(out.GX), LP = copy(out.LP), count = out.count, status = STATUS[out.status+1],
       gradients = out.evaluations, alpha = out.alpha, direction = out.which, forgot = out.fallback, f = out.cur_f,
       search = (; doublings = out.doublings, shrinks = out.zooms, halvings = out.halvings, from_tried = out.from_list))
end

function PreWarmupHMC.reactive_step(method::ReactiveLaneStep, X::AbstractMatrix, GX::AbstractMatrix, LP::AbstractVector, count::Integer,
                                    S::StandIns)
    method.with_standins || throw(ArgumentError("this method works in the coordinates of its function and takes no stand-ins"))
    after(transition!(method.prepared; X, GX, LP, count = Int(count), control = (; D = S.D, B = S.B, kappa = S.kappa)))
end

function PreWarmupHMC.reactive_step(method::ReactiveLaneStep, X::AbstractMatrix, GX::AbstractMatrix, LP::AbstractVector, count::Integer)
    method.with_standins && throw(ArgumentError("this method works in the lane coordinates of stand-ins: pass them as the last argument"))
    after(transition!(method.prepared; X, GX, LP, count = Int(count)))
end

# A method that takes the model's data record (`data`) as an entry input, prepared natively with that record declared
# the same for every call of a run (ReactiveKernelMethods 0.1.55): the one preparation then serves every dataset of the
# model, also one of other array lengths, as the emitted C++ and wasm modules do.
prepare_with_data(method) = prepare_julia(method; data = (:data,))

# Where a kernel built for one model or chart is defined.
include("runtime_kernels.jl")
# The warm-up that learns its chart: ReactiveKernelMethods' NUTS on its frame density.
include("online_nuts.jl")
# Its pieces as methods that can be emitted.
include("online_methods.jl")
include("online_maps.jl")
include("online_entry_helpers.jl")
include("online_tree.jl")
include("online_ess.jl")
include("online_mass.jl")
include("online_entries.jl")
include("online_daily.jl")
include("online_entries_build.jl")
# The chart families the entries learn (what a chart gives them; the effects chart of online_maps.jl).
include("online_family.jl")
include("online_rkppl.jl")
# The few-directions chart: the effects' curvature a diagonal plus K directions.
include("few_shared.jl")
include("few_chart.jl")
# The few-directions chart as a chart family the entries learn.
include("few_family.jl")
include("available_memory.jl")
include("online_memory.jl")
# The few-directions chart in levels, where centre features read other cells' effects.
include("few_levels.jl")
include("few_stream.jl")
# The metric the chains run with: a diagonal plus a few directions, fitted from draws and gradients.
include("online_metric.jl")
# The entry that gives a dataset's inputs from its runtime data (a family's rule, the model's layout).
include("online_inputs.jl")
include("online_wasm.jl")
# The first stage: L-BFGS lanes to the pooled MALA level, then every step a draw.
include("first_stage.jl")
# The entries compiled for small models while the package image is built (when the preference turns it on).
include("precompile_workload.jl")

end
