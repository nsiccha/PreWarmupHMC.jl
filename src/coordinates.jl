"""
    StandIns(D, B, kappa)

For each effect `j` a Gaussian that stands in for what the data say about it, in natural form: its precision is
`kappa[j]`, and its location times its precision is `D[j] + B[j, :] ⋅ theta`, with `theta` the shared parameters.
`kappa[j] == 0` means no stand-in.

Together with the effect's prior, `N(mu[j], exp(2 ls[j]))`, this gives the effect a Gaussian given `theta`:

    1 / v[j] = exp(-2 ls[j]) + kappa[j] * exp(-2 lambda)
    a[j]     = v[j] * (mu[j] * exp(-2 ls[j]) + exp(-2 lambda) * (D[j] + B[j, :] ⋅ theta))

`lambda` is the logarithm of the model's declared noise scale at `theta` (0 when the model declares none): the
stand-ins are held in units of the noise, so that they stay right while the lanes move the noise scale.

A lane's coordinates are the shared parameters as they are and, for each effect, `w[j] = (x[j] - a[j]) / sqrt(v[j])`
with `x[j]` the effect in centered form. `StandIns(J, p)` is no stand-in for any of `J` effects: the noncentered
coordinates.
"""
struct StandIns
    D::Vector{Float64}
    B::Matrix{Float64}
    kappa::Vector{Float64}
end

StandIns(J::Integer, p::Integer) = StandIns(zeros(J), zeros(J, p), zeros(J))

Base.all(f::typeof(isfinite), S::StandIns) = all(f, S.D) && all(f, S.B) && all(f, S.kappa)

# What a point needs from the model's declared prior and the stand-ins: every effect's prior location and log
# scale, the log noise scale, and the mean and variance of each effect's Gaussian given the shared parameters.
struct Parts
    mu::Vector{Float64}
    ls::Vector{Float64}
    lambda::Float64
    a::Vector{Float64}
    v::Vector{Float64}
end

# `z` is a point in either kind of coordinates: the prior reads the shared parameters only.
function parts(t::Target, S::StandIns, z::AbstractVector)
    J = length(t.effects)
    mu, ls, a, v = zeros(J), zeros(J), zeros(J), zeros(J)
    lambda = Float64(t.prior(mu, ls, z))
    noise = exp(-2 * lambda)
    theta = view(z, t.shared)
    for j in 1:J
        precision = exp(-2 * ls[j])
        v[j] = 1 / (precision + S.kappa[j] * noise)
        a[j] = v[j] * (mu[j] * precision + noise * (S.D[j] + dot(view(S.B, j, :), theta)))
    end
    Parts(mu, ls, lambda, a, v)
end

"""
    to_model(t, S, q) -> x, parts

The point with lane coordinates `q` in the model's coordinates.
"""
function to_model(t::Target, S::StandIns, q::AbstractVector)
    P = parts(t, S, q)
    x = collect(Float64, q)
    for (j, i) in enumerate(t.effects)
        centered = P.a[j] + sqrt(P.v[j]) * q[i]
        x[i] = t.form[j] * P.mu[j] + (centered - P.mu[j]) * exp((t.form[j] - 1) * P.ls[j])
    end
    x, P
end

"""
    from_model(t, S, x) -> q, parts

The model point `x` in the lane coordinates that the stand-ins `S` give.
"""
function from_model(t::Target, S::StandIns, x::AbstractVector)
    P = parts(t, S, x)
    q = collect(Float64, x)
    for (j, i) in enumerate(t.effects)
        centered = P.mu[j] + (x[i] - t.form[j] * P.mu[j]) * exp((1 - t.form[j]) * P.ls[j])
        q[i] = (centered - P.a[j]) / sqrt(P.v[j])
    end
    q, P
end

# Logarithm of the volume factor of the map from lane coordinates to the model's coordinates.
function log_volume(t::Target, P::Parts)
    total = 0.0
    for j in eachindex(P.v)
        total += (t.form[j] - 1) * P.ls[j] + 0.5 * log(P.v[j])
    end
    total
end

"""
    lane_gradient(t, S, q, gx, parts) -> gq

Gradient, in lane coordinates at `q`, of the log density there (the model's log density plus the logarithm of the
volume factor), from the model's gradient `gx` at the same point. No further gradient of the model is taken: the
chain rule runs through the declared prior alone.
"""
function lane_gradient(t::Target, S::StandIns, q::AbstractVector, gx::AbstractVector, P::Parts)
    J, p = length(t.effects), length(t.shared)
    gq = zeros(length(q))
    cmu, cls = zeros(J), zeros(J)          # what the log density changes with each effect's prior location and log scale
    clambda = 0.0                           # and with the log noise scale
    noise = exp(-2 * P.lambda)
    theta = view(q, t.shared)
    through_B = zeros(p)                    # the stand-in's location moves with the shared parameters
    for (j, i) in enumerate(t.effects)
        form, mu, ls, a, v = t.form[j], P.mu[j], P.ls[j], P.a[j], P.v[j]
        precision = exp(-2 * ls)
        unscale = exp((form - 1) * ls)      # model coordinate per unit of the centered effect
        s = sqrt(v)
        w = q[i]
        centered = a + s * w
        c = gx[i] * unscale                 # the log density's slope in the centered effect
        gq[i] = c * s
        cmu[j] = gx[i] * (form - unscale) + c * v * precision
        cls[j] = gx[i] * (centered - mu) * (form - 1) * unscale +
                 c * precision * v * (2 * (a - mu) + s * w) +
                 (form - 1) + precision * v
        pulled = S.kappa[j] * noise                     # the stand-in's precision
        location = S.D[j] + dot(view(S.B, j, :), theta)
        clambda += c * v * (2 * (pulled * a - noise * location) + s * w * pulled) + v * pulled
        for k in 1:p
            through_B[k] += c * v * noise * S.B[j, k]
        end
    end
    through_prior = zeros(length(q))
    t.pullback(through_prior, q, cmu, cls, clambda)
    for (k, i) in enumerate(t.shared)
        gq[i] = gx[i] + through_prior[i] + through_B[k]
    end
    gq
end

# One gradient of the model, at the point with lane coordinates `q`.
struct Evaluation
    x::Vector{Float64}      # the point in the model's coordinates
    lp::Float64             # the model's log density there
    gx::Vector{Float64}     # and its gradient
    f::Float64              # the log density in lane coordinates
    gq::Vector{Float64}     # and its gradient
    finite::Bool
end

function evaluate(t::Target, S::StandIns, q::AbstractVector)
    x, P = to_model(t, S, q)
    gx = similar(x)
    lp = all(isfinite, x) ? Float64(t.density(gx, x)) : (fill!(gx, NaN); NaN)
    f = lp + log_volume(t, P)
    gq = lane_gradient(t, S, q, gx, P)
    Evaluation(x, lp, gx, f, gq, isfinite(lp) && isfinite(f) && all(isfinite, x) && all(isfinite, gx) && all(isfinite, gq))
end

"""
    rewrite(t, S, x, gx, lp) -> q, f, gq

A stored model point, its gradient and its log density in the lane coordinates that `S` gives. Arithmetic with the
declared prior; the model's log density is not evaluated.
"""
function rewrite(t::Target, S::StandIns, x::AbstractVector, gx::AbstractVector, lp::Real)
    q, P = from_model(t, S, x)
    q, lp + log_volume(t, P), lane_gradient(t, S, q, gx, P)
end
