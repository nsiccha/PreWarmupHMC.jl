# The chart refitted on weighted draws: the effects' pseudo-observations, then the shared values' Gaussian.
#
# Per effect, for a candidate log scale `rho` of the pseudo-observation, the location `d + beta ⋅ theta` that fits the
# draws best is a weighted least squares whose inputs are sums over the draws; `rho` is found by a search in one
# dimension (`levels` zooms of a 33-point grid). One system of size p + 1 per effect and candidate. Then the shared
# values' Gaussian by Batch-and-Match's full step on the draws' shared values and their gradients in the new chart,
# which follow from the stored model gradients by the chain rule: no evaluation of the model. The refit itself is
# `online_refit_point` (ext/online_methods.jl).

const ONLINE_GRID = range(0.0, 1.0; length = 33)      # the points of the search for `rho`, as fractions of its bracket
const FULL_STEP = 1e9                                  # the limit of a large Batch-and-Match learning rate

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

