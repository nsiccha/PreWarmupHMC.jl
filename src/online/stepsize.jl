# Step sizes while the chart is learned, and which chains have arrived.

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

# The stream's per-chain estimate, also used once per segment when learning in a chart. The rejection probability
# scales like step². Bound the implied increase before averaging the inverse squared steps.
ReactiveKernels.@traceable online_implied(acceptance, step, target, growth) =
    max(1.0 - acceptance, (1.0 - target) / (growth * growth)) / ((1.0 - target) * (step * step))
ReactiveKernels.@traceable function online_own_next(own, raw, report, own_gain)
    usable = report & isfinite(raw) & (raw > 0.0)
    ifelse(usable, (1.0 - own_gain) * own + own_gain * raw, own)
end

# Use the segment's step as the unit so even at the floor we never form 1 / step². Each chain uses its own
# mean acceptance once, without starting the pool. A chain about to search keeps its search seed (`online_segment`).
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
