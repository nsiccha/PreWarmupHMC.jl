# Step sizes while the chart is learned, which chains have arrived, and the dual averaging of the last part of warm-up
# (batched_nuts.warmup's `_start_dual` and `_dual`).

const ONLINE_TARGET = 0.8      # the mean acceptance the step size aims at, unless a caller sets its own `target`
const COUPLED_TARGET = 0.95    # the entries' default for a target with a coupled cell (`default_settings`)
const ONLINE_GAIN = 1.5        # gain before the first chart and to seed a new search

"""
    online_target(target) -> Float64

`target` as the mean acceptance the step size aims at: it must lie strictly between 0 and 1 (the pooled rule divides
by `1 - target`, and the step-size search needs a one-step acceptance it can meet). Default [`ONLINE_TARGET`](@ref).
"""
function online_target(target::Real)
    0 < target < 1 || throw(ArgumentError("the target acceptance must lie strictly between 0 and 1; got $target"))
    Float64(target)
end

"""
    arrival_band(d) = 50 + 10 d

A chain has arrived, and its draws are learned from, when its log density (of the model as written) is no more than
this far below the upper quartile of the chains' current log densities.
"""
arrival_band(d::Integer) = 50.0 + 10.0 * d

"""
    arrival_edge(lp, d) -> edge

The log density below which a chain has not arrived: the upper quartile of the chains' current log densities `lp`
(linear interpolation, as `np.quantile`) less [`arrival_band`](@ref).
"""
arrival_edge(lp::AbstractVector, d::Integer) = numpy_quantile(lp, 0.75) - arrival_band(d)

# np.quantile with its default ("linear") method, interpolating as numpy's `_lerp` does: `a + (b - a) t`, or
# `b - (b - a) (1 - t)` from `t = 1/2` on. Between -Inf and -Inf, or from -Inf with `t` below 1/2, that is NaN, where
# Statistics.quantile refuses; a NaN quartile leaves every chain below the edge.
function numpy_quantile(v::AbstractVector, q::Real)
    s = sort(collect(Float64, v))
    h = (length(s) - 1) * q
    lo = floor(Int, h)
    hi = min(lo + 1, length(s) - 1)
    t = h - lo
    a, b = s[lo+1], s[hi+1]
    numpy_lerp(a, b, t)
end
numpy_lerp(a, b, t) = t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t

"""
    gain_step(log_step, acceptance, target = ONLINE_TARGET) -> log_step

Before the first chart and to seed a fresh search, move the log step size by
`1.5 (mean acceptance in the segment - target)`, down to `log(1e-290)`. Between searches in a chart, use
`online_chart_steps` instead.
"""
gain_step(log_step::Real, acceptance::Real, target::Real = ONLINE_TARGET) =
    max(log_step + ONLINE_GAIN * (acceptance - target), log(1e-290))

# The stream's per-chain estimate, also used once per segment when learning in a chart. The rejection probability
# scales like step². Bound the implied increase before averaging the inverse squared steps.
ReactiveKernels.@traceable online_implied(acceptance, step, target, growth) =
    max(1.0 - acceptance, (1.0 - target) / (growth * growth)) / ((1.0 - target) * (step * step))
ReactiveKernels.@traceable function online_own_next(own, raw, report, own_gain)
    usable = report & isfinite(raw) & (raw > 0.0)
    ifelse(usable, (1.0 - own_gain) * own + own_gain * raw, own)
end

# Use the segment's step as the unit so even at the floor we never form 1 / step². Each chain uses its own
# mean acceptance once, without starting the pool. A chain about to search keeps the search seed from gain_step.
ReactiveKernels.@traceable function online_chart_steps(log_step, seed, again, acceptance, target, growth, own_gain,
                                                      floor_log_step)
    C = length(log_step)
    out = zeros(C)
    for c in 1:C
        raw = online_implied(acceptance[c], 1.0, target, growth)
        ratio = online_own_next(1.0, raw, true, own_gain)
        out[c] = ifelse(again[c], seed[c], max(log_step[c] - 0.5 * log(ratio), floor_log_step))
    end
    out
end

"""
    first_step_size(value_and_gradient, r0, inverse_mass, momentum, step0; todo = trues(chains),
                    target = ONLINE_TARGET) -> steps, gradients

Stan's first-step heuristic per chain: from `step0` (one per chain or one for
all) the step size is doubled while one leapfrog step from the chain's position `r0[:, c]` is accepted with
probability `target` (0.8 by default) or more, or halved until it is. `momentum[:, c]` are the chain's standard normal variates (supplied by
the caller, divided here by `sqrt(inverse_mass)`); `value_and_gradient(r)` returns the log density at `r` and its
gradient. With an inverse mass per chain (a matrix, a column a chain) it is called as `value_and_gradient(r, c)`. `todo` restricts the search to some chains; the others keep `step0`. Every round evaluates every chain, and
`gradients` counts them.
"""
function first_step_size(value_and_gradient, r0::AbstractMatrix, inverse_mass::AbstractVecOrMat, momentum::AbstractMatrix,
                         step0; todo::AbstractVector{Bool} = trues(size(r0, 2)), target::Real = ONLINE_TARGET)
    d, C = size(r0)
    steps = collect(Float64, step0 isa Real ? fill(Float64(step0), C) : step0)
    each = inverse_mass isa AbstractMatrix
    mass(c) = each ? view(inverse_mass, :, c) : inverse_mass
    evaluate(r, c) = each ? value_and_gradient(r, c) : value_and_gradient(r)
    p0 = momentum ./ sqrt.(inverse_mass)
    l0, g0 = zeros(C), zeros(d, C)
    for c in 1:C
        l0[c], g = evaluate(view(r0, :, c), c)
        g0[:, c] .= g
    end
    h0 = [-l0[c] + 0.5 * sum(mass(c) .* view(p0, :, c) .^ 2) for c in 1:C]
    function accepted(e)
        out = falses(C)
        for c in 1:C
            ph = view(p0, :, c) .+ 0.5 .* e[c] .* view(g0, :, c)
            l1, g1 = evaluate(view(r0, :, c) .+ e[c] .* mass(c) .* ph, c)
            p1 = ph .+ 0.5 .* e[c] .* g1
            a = exp(min(0.0, h0[c] - (-l1 + 0.5 * sum(mass(c) .* p1 .^ 2))))
            out[c] = (isfinite(a) ? a : 0.0) >= target
        end
        out
    end
    ok = accepted(steps)
    used = 2C
    up, down = ok .& todo, .!ok .& todo
    for _ in 1:220
        any(up) || any(down) || break
        trial = [up[c] ? 2.0 * steps[c] : down[c] ? 0.5 * steps[c] : steps[c] for c in 1:C]
        ok = accepted(trial)
        used += C
        steps .= ifelse.((up .& ok) .| down, trial, steps)
        up, down = up .& ok .& (trial .< 1e6), down .& .!ok .& (trial .> 1e-250)
    end
    max.(steps, 1e-290), used       # a chain nothing helps keeps a positive step size
end

"""
    DualAveraging

Per chain, Stan's dual averaging of the log step size as batched-nuts runs it in its warm-up (`DualAveraging`,
`_start_dual`, `_dual` of batched_nuts/warmup.py): gamma 0.05, t0 10, kappa 0.75, centred at the log of ten times the
first step size.
"""
mutable struct DualAveraging
    center::Float64
    iteration::Int
    error_sum::Float64
    log_average::Float64
end

DualAveraging(step::Real) = DualAveraging(log(step) + log(10.0), 0, 0.0, log(step))

"""
    dual_step!(state, acceptance; target = ONLINE_TARGET) -> step

One transition's update toward the mean acceptance `target` (0.8 by default): returns the step size for the next
transition.
"""
function dual_step!(s::DualAveraging, acceptance::Real; target::Real = ONLINE_TARGET)
    t = s.iteration + 1
    s.error_sum += target - acceptance
    log_step = s.center - sqrt(Float64(t)) / (0.05 * (t + 10)) * s.error_sum
    log_step = clamp(log_step, log(floatmin(Float64)) + 1, log(floatmax(Float64)) - 1)
    s.log_average += Float64(t)^-0.75 * (log_step - s.log_average)
    s.iteration = t
    exp(log_step)
end

"""
    final_step(state) = exp(state.log_average)

The step size dual averaging hands to sampling.
"""
final_step(s::DualAveraging) = exp(s.log_average)
