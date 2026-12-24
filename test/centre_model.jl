# Public synthetic model shared by numerical and portable chart checks.
const CENTRE_MODEL = @rkppl begin
    theta ~ Normal(0, 1)
    z[axes(y, 1)] .~ Normal.(0, 1)
    bend = theta * theta
    prediction = z .+ bend
    y .~ Normal.(prediction, noise)
    forbidden = sum(z .* z)
end

# Public synthetic model whose centre features read other cells' effects: `b`'s centre moves with the sum of `a`'s
# effects and `z`'s with the sum of `b`'s, so the few chart charts `a`, then `b`, then `z` (`centre_levels`).
# `own_b` reads `b` itself and `lift_a` reads `b` for `a`: the two refusals.
const LEVEL_CENTRE_MODEL = @rkppl begin
    theta ~ Normal(0, 1)
    a[1:k] .~ Normal.(0, 1)
    b[1:m] .~ Normal.(0, 1)
    z[1:n] .~ Normal.(0, 1)
    lift_b = theta * sum(a)
    lift_z = theta * sum(b) + theta * theta
    own_b = theta * sum(b)
    lift_a = theta * sum(b)
    u .~ Normal.(a, 0.5)
    v .~ Normal.(b .+ lift_b, 0.5)
    y .~ Normal.(z .+ lift_z, 0.3)
end

# A coupled cell whose centre moves with one nonlinear model value, `bend`, offered among others that it does not.
const CANDIDATE_MODEL = @rkppl begin
    alpha ~ Normal(0, 1)
    beta ~ Normal(0, 1)
    z[axes(y, 1)] .~ Normal.(0, 1)
    bend = exp(alpha) * beta
    square = alpha * alpha
    swing = exp(beta)
    cross = alpha * beta
    prediction = z .+ bend
    y .~ Normal.(prediction, noise)
    forbidden = sum(z .* z)
end

# A data-only value that is a tuple of arrays, as an HSGP term's settings are. A coupled cell's automatic pool
# leaves it out: it is no number and no vector with an entry per effect.
centre_pair(x) = (x, 2 .* x)
const PAIR_CENTRE_MODEL = @rkppl begin
    alpha ~ Normal(0, 1)
    z[axes(y, 1)] .~ Normal.(0, 1)
    pair = centre_pair(x)
    shift = pair[1]
    bend = exp(alpha)
    y .~ Normal.(z .+ bend .+ shift, noise)
end

# An automatic pool of more than 16 candidates: a positive authored value adds both itself and its logarithm.
const WIDE_POOL_MODEL = @rkppl begin
    x ~ Normal(0, 1)
    z[axes(y, 1)] .~ Normal.(0, 1)
    a = exp(x)
    b = exp(2 * x)
    c = exp(3 * x)
    d = exp(4 * x)
    e = exp(5 * x)
    f = exp(6 * x)
    g = exp(7 * x)
    h = exp(8 * x)
    i = exp(9 * x)
    y .~ Normal.(z .+ i, 0.3)
end
