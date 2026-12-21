# The chart learned during warm-up: the coordinates the sampler runs in while it learns them.
#
# The family: per effect a Gaussian given the shared values (its prior and a pseudo-observation), and a Gaussian for
# the shared values. Every map, its inverse, the logarithm of its volume factor and the gradient pulled back through it
# are written out here; nothing is differentiated but the model.

"""
    Chart(d, beta, rho, m, L)

The coordinates the sampler runs in. Per effect `j` a Gaussian given the shared values `theta`, made of the effect's
prior `N(mu[j], exp(2 ls[j]))` and a pseudo-observation with location `d[j] + beta[j, :] ⋅ theta` and log scale
`rho[j] + lambda`, `lambda` being the logarithm of the model's declared noise scale (0 where it declares none):

    r[j]     = exp(-2 (rho[j] + lambda))
    1 / v[j] = exp(-2 ls[j]) + r[j]
    a[j]     = v[j] * (mu[j] * exp(-2 ls[j]) + r[j] * (d[j] + beta[j, :] ⋅ theta))

The effect's coordinate is `(x[j] - a[j]) / sqrt(v[j])`, with `x[j]` the effect in centered form. The shared values
are whitened by a Gaussian `N(m, L L')`: their coordinate is `L \\ (theta - m)`. `L` is lower triangular.

A point in these coordinates is a *frame* position. Its *chart* position has the shared values unwhitened
(`theta`) and the effects as in the frame.
"""
struct Chart
    d::Vector{Float64}
    beta::Matrix{Float64}
    rho::Vector{Float64}
    m::Vector{Float64}
    L::Matrix{Float64}
end

"""
    Chart(t::Target)

The numbers that make the family the model as written where it can (location 0, `rho` 0, no dependence on the shared
values, the identity for the shared values). They are used only as the numbers an effect keeps when its first fit is
not finite.
"""
Chart(t::Target) = Chart(zeros(length(t.effects)), zeros(length(t.effects), length(t.shared)), zeros(length(t.effects)),
                         zeros(length(t.shared)), Matrix{Float64}(I, length(t.shared), length(t.shared)))

"""
    ChartFamily

A family of charts the resumable entries ([`online_entries`](@ref)) can learn. The entries hold a chart only as its
control, a vector of fixed length per family and target, and do everything that reads it through the family's
bindings (ReactiveKernelMethods' extension, `ext/online_family.jl`, lists what a family provides).
"""
abstract type ChartFamily end

"""
    EffectChartFamily()

The family of [`Chart`](@ref): per effect a location, a dependence on the shared values and a scale, and a Gaussian
for the shared values. Its control is `[flag; chart_vector(chart)]` ([`online_control`](@ref)).
"""
struct EffectChartFamily <: ChartFamily end

"""
    FewChartFamily(directions = 8; centre_slots = 8)

The family of the few-directions chart: the effects' curvature
`diag(dl) + UF UF'` with `directions` columns in `UF` (at most the number of effects), their location `e + B theta` in
it, and a Gaussian `N(m, Lp Lp')` for the shared values. Its control is `[flag; dl; vec(UF); e; vec(B); m; vec(Lp)]`;
the range finder of its refit draws one random matrix for the whole run (ReactiveKernelMethods' extension,
`ext/few_family.jl`).

Above 64 shared coordinates the control stores a compact factor. The location slopes `B` stack the
effect coefficients and the shared projection onto at most 64 learned directions. The shared factor stores
per-coordinate scales, eight directions and their scales. The fit uses positions and first derivatives.
Regenerate emitted entries for this layout and refit older wide charts from the original draws.

With a cell's `centre_features`, its natural linear term additionally includes fitted coefficients times those
model values. Controls for this form have a feature marker and width before `dl`, and the feature coefficients
after `B`; controls without features retain the layout above. Carry controls only between runs of the same model
and feature declaration. `FewChartFamily(directions)` takes the feature layout from the target automatically.

Where a cell's centre features read another cell's effects, the chart comes in `levels`, which it also takes from
the target ([`PreWarmupHMC.centre_levels`](@ref)): every cell whose effects a feature reads in a level before the
cells reading it, and every cell no feature reads in the last. Each level has its own `directions` directions (at
most its number of effects), fitted on its own effects given the shared values and the levels before it, in its own
block of `UF`'s columns: `UF` has `levels` times `min(directions, J)` columns, those a level does not use zero. The
features carry each level's effects into the centres of the levels after it, so no direction couples two levels and
no matrix of every effect against every other is formed. From frame to model a point then takes one pass a level.

A cell's `centre_candidates` take feature slots after the declared features, one a candidate. At each refit the chart
picks, per cell, the candidates its centre reads, at most `centre_slots` slots a cell with the declared ones counted
first ([`Target`](@ref)). The search compares all candidates in blocks of eight. For pools with more than 16 total
slots including declarations, the control stores the retained slopes and their original slot indices, padded with
zeros. Smaller charts store slopes in model order with zeros for unused candidates. With more than 16 candidates,
`centre_slots` must be at most 16 to bound the validation basis. Every declared term remains even above this limit.
A new pick is runtime data in the control, so it
needs no new compilation. The first refit needs `2 (1 + F + K)` training rows for K directions per level. F is the
largest number of slots a cell can read, capped at `centre_slots` unless more features are declared. The fit
regularizes shared slopes until it has two additional rows per shared value. A candidate needs enough rows
in both folds to score its contribution after fitting the shared values and declared terms.

The default for a target with a coupled cell ([`default_family`](@ref)). Where each effect has its own data it is not
better than [`EffectChartFamily`](@ref): on pilots (16 chains from prior draws, 8 December 2026) it took 148 gradients
per effective draw with 8 directions, against 63 for the effects chart; with 4 directions one chain stayed apart in
`sigma_b`, the scale of the eight effects `b`, and the run never ended.

With `directions = 0` the curvature is `diag(dl)` alone: per effect the prior and one pseudo-observation, the
Gaussian of [`Chart`](@ref) (`dl` its precision `r`, `e + B theta` its precision times its location), fitted by least
squares on the draws and their gradients instead of the effects chart's search for each scale. It is the default
for an uncoupled target with more than 64 shared coordinates or declared `centre_features` ([`Target`](@ref)), whose centres only it and
its levels can carry. On a synthetic model of 60 subjects with 6 LKJ-correlated non-centred effects each (390
coordinates, 25 chains, target 0.8, `bench/correlated_effects.jl`), the effects chart took steps of 0.10 to 0.11 and
119 to 131 leapfrog steps a draw, and none of 4 seeds ended within 50 minutes. This chart without features did no
better (0.104). With each effect's cross term declared it took steps of 0.24 to 0.26 and 30 to 34 leapfrog steps a
draw. All 4 seeds then ended on evidence, in 1,175 to 1,712 s, with means that agree with NUTS, and the slowest
coordinate mixed 4 to 6 times better per draw. Its levelled frame costs about three times the effects chart's per
gradient on that model.
"""
struct FewChartFamily <: ChartFamily
    directions::Int
    centre_width::Int
    levels::Int
    centre_slots::Int
    centre_read::Int        # the most feature slots a cell's centre reads: the declared ones and up to the slots' cap
end
function FewChartFamily(directions::Integer = 8; centre_slots::Integer = 8)
    centre_slots >= 0 || throw(ArgumentError("centre_slots must be nonnegative"))
    FewChartFamily(Int(directions), 0, 1, Int(centre_slots), 0)
end
FewChartFamily(directions::Integer, centre_width::Integer, levels::Integer = 1) =
    FewChartFamily(Int(directions), Int(centre_width), Int(levels), 8, Int(centre_width))
centre_read(t, slots) = max(centre_declared(t), min(centre_maximum(t), slots))
# Small pools already fit in two blocks. For larger pools the second
# half of each row carries model slot IDs alongside the fitted slopes.
const CENTRE_BASIS_LIMIT = 16  # two scoring blocks
compact_centres(t) = centre_width(t) > CENTRE_BASIS_LIMIT && centre_width(t) > centre_declared(t)
function control_width(t, slots)
    # The two folds retain a basis for up to min(slots, candidates)
    # winners. Never let a custom cap turn it into a copy of a wide pool.
    width, declared = centre_width(t), centre_declared(t)
    min(slots, width - declared) <= CENTRE_BASIS_LIMIT || throw(ArgumentError(
        "centre_slots = $slots would reserve more than $CENTRE_BASIS_LIMIT candidate columns per effect. " *
        "Use centre_slots <= $CENTRE_BASIS_LIMIT. All candidates still compete and all declared terms are retained."))
    compact_centres(t) ? 2 * min(width, max(declared, slots)) : width
end
function configured_family(t, family::FewChartFamily)
    FewChartFamily(family.directions, control_width(t, family.centre_slots), centre_level_count(t), family.centre_slots,
                   centre_read(t, family.centre_slots))
end
# Only the few-directions chart picks candidates. An explicit choice of
# another chart remains available unless the cell requires declared features.
configured_family(t, family::ChartFamily) = centre_declared(t) == 0 ? family :
    throw(ArgumentError("centre features take the few-directions chart: `FewChartFamily(0)`, a Gaussian per effect " *
                        "(the default where no cell is coupled), or `FewChartFamily(directions)`"))

"""
    default_family(t::Target) -> ChartFamily
    default_family(model::NamedTuple) -> ChartFamily

The chart family the resumable entries learn when none is passed: [`FewChartFamily`](@ref)`()` (8 directions, at
most the number of effects) when a cell is coupled (`coupled = true` in [`Target`](@ref)'s `cells`), the per-effect
[`EffectChartFamily`](@ref)`()` on small uncoupled targets without features. For uncoupled targets with
more than 64 shared coordinates or declared `centre_features`, the per-effect Gaussian is [`FewChartFamily`](@ref)`(0)`, which carries the features and their levels. For a model record
(as from `online_rkppl_model`), its `coupled`; a record without one has no coupled cell. A chart with declared features
or several levels includes their layout. The entry builders configure the feature width and first-refit size for both
explicit and default families.

Why: the per-effect chart takes each effect's scale from gradients, so its scale is the effect's spread with every
other coordinate held fixed. Where the data hold the effects only in combination (a Gaussian process's coefficients),
that is several times their spread given the shared values. In reference draws of an EpiNow2 model, the frame the
per-effect chart learned had a condition number (square root of the largest over the smallest eigenvalue of the draws'
covariance) of 23.9, against 12.5 for a diagonal metric; four directions gave 1.4. Run on gp_pois_regr (10 seeds of 8
chains from prior draws), the learned frames had 16.6 for the per-effect chart and 3.0 for the few-directions chart
(diagonal 22.6). At the target acceptance 0.95 the few-directions chart reached the end on ESS and R-hat in 0.19M to
0.38M gradients, against 0.38M to 0.63M, faster on every seed; on EpiNow2 in 0.33M, against 1.16M. At 0.8 it was not
faster on gp_pois_regr and did not end on EpiNow2, which is why a coupled cell also sets the target acceptance to 0.95
([`default_settings`](@ref)). On hierarchical models whose effects each have their own data the per-effect chart was
nearly round itself, 1.0 to 1.1.
"""
default_family(t::Target) = default_family(t, t.coupled)
const DENSE_SHARED_LIMIT = 64
default_family(model::NamedTuple) = default_family(model, get(model, :coupled, Bool[]))
function default_family(t, coupled)
    wide = hasproperty(t, :names) && hasproperty(t, :effects) &&
           length(t.names) - length(t.effects) > DENSE_SHARED_LIMIT
    wide || centre_declared(t) > 0 || centre_level_count(t) > 1 || return default_family(coupled)
    # Only the few-directions chart carries features; where every effect has its own data it needs no directions.
    configured_family(t, any(coupled) ? FewChartFamily() : FewChartFamily(0))
end
default_family(coupled::AbstractVector{Bool}) = any(coupled) ? FewChartFamily() : EffectChartFamily()

"""
    default_settings(t::Target; settings...) -> OnlineSettings
    default_settings(model::NamedTuple; settings...) -> OnlineSettings

The resumable entries' settings when none are passed: [`OnlineSettings`](@ref)`(; settings...)` with the target
acceptance `COUPLED_TARGET` (0.95) when a cell is coupled (`coupled = true` in [`Target`](@ref)'s `cells`) and
[`ONLINE_TARGET`](@ref) (0.8) otherwise. A `target` among `settings` wins. To change other settings and keep this
default, pass `settings = default_settings(t; chains, cap = 2000)` rather than `OnlineSettings(; chains, cap = 2000)`.
The plain `online_warmup` keeps `OnlineSettings()`.

Why: the few-directions chart ([`default_family`](@ref)) makes the frame nearly round in the bulk, so the step size
that meets 0.8 there is several times larger than the per-effect chart's. In the upper tail of a Gaussian process's
scale the data-pinned combinations narrow, and those steps diverge. On an EpiNow2 model (8 chains, the same starts,
emitted modules of the entries), the few-directions chart at 0.8 had not ended after 10.2M gradients, with 13.3% of
its kept draws divergent, against 0.54M and 7.6% for the per-effect chart. At 0.95 it ended in 0.33M gradients with
0.17% divergent, against 1.16M and 0.07%. On gp_pois_regr (10 seeds), at 0.95 it ended in a median 0.28M gradients,
against 0.46M. All runs finished. Of the kept draws, 4 of 45,632 diverged with the few-directions chart and 2 of
24,821 with the per-effect chart.
"""
default_settings(t::Target; settings...) = default_settings(t.coupled; settings...)
default_settings(model::NamedTuple; settings...) = default_settings(get(model, :coupled, Bool[]); settings...)
default_settings(coupled::AbstractVector{Bool}; settings...) =
    OnlineSettings(; merge((; target = any(coupled) ? COUPLED_TARGET : ONLINE_TARGET), values(settings))...)

"""
    draws_condition(X) -> Float64

How far from round the draws `X` (one a column) are: the square root of the largest over the smallest eigenvalue of
their covariance, 1 for draws that are round. This is the condition number [`default_family`](@ref) quotes. Of the
draws in a chart's frame ([`frame_draws`](@ref)'s `R`), it says how well the chart fits them; of the draws each
divided by its coordinate's standard deviation, `X ./ std(X; dims = 2)`, how well a diagonal metric does. Rows of `X`
select coordinates, for instance one cell's: `draws_condition(R[rows, :])`.

`NaN` when `X` holds a number that is not finite or fewer than two draws. `Inf` when the covariance is singular, so
that its smallest eigenvalue is 0: always when there are no more draws than coordinates (`n` draws vary in at most
`n - 1` directions), and when the draws vary in fewer directions than there are coordinates, to rounding (`rank` of the
draws minus their mean is below the number of coordinates). Draws of more coordinates than there are draws are scored
on fewer coordinates at a time, as one cell's above.

It is computed from the singular values of the draws minus their mean, which are the square roots of the covariance's
eigenvalues up to one common factor, so a rounding error never makes the smallest one negative.
"""
function draws_condition(X::AbstractMatrix)
    d, n = size(X)
    (n >= 2 && all(isfinite, X)) || return NaN
    n > d || return Inf    # n draws vary in at most n - 1 directions: the covariance is singular
    s = svdvals(X .- mean(X; dims = 2))    # d values, the largest first
    # fewer than d of them above `rank`'s default tolerance, d * eps times the largest: singular to rounding
    Float64(s[end] > d * eps(eltype(s)) * s[1] ? s[1] / s[end] : Inf)
end

# The same for a diagonal metric fitted to the draws: each coordinate divided by its standard deviation.
diagonal_condition(X::AbstractMatrix) = draws_condition(X ./ std(X; dims = 2))

function resolve_frame_loss_metric(d::Integer;
                                   inverse_mass::Union{AbstractVector,Nothing} = nothing,
                                   metric_valid::Union{AbstractVector{Bool},Nothing} = nothing,
                                   directions::Union{AbstractMatrix,Nothing} = nothing,
                                   variances::Union{AbstractVector,Nothing} = nothing,
                                   centre::Union{AbstractVector,Nothing} = nothing)
    metric_valid !== nothing && inverse_mass === nothing &&
        throw(ArgumentError("metric_valid requires inverse_mass"))
    D = if inverse_mass === nothing
        ones(d)
    elseif metric_valid !== nothing
        length(inverse_mass) == d && length(metric_valid) == d ||
            throw(DimensionMismatch("expected inverse_mass and metric_valid of length $d, got $(length(inverse_mass)) and $(length(metric_valid))"))
        first(online_carried_metric(collect(Float64, inverse_mass), collect(Bool, metric_valid), d))
    else
        length(inverse_mass) == d ||
            throw(DimensionMismatch("expected inverse_mass of length $d, got $(length(inverse_mass))"))
        vals = collect(Float64, inverse_mass)
        all(v -> isfinite(v) && v > 0.0, vals) ||
            throw(ArgumentError("inverse_mass entries must be finite and positive"))
        vals
    end
    (directions === nothing) == (variances === nothing) ||
        throw(ArgumentError("directions and variances must be passed together"))
    U, S = if directions === nothing
        zeros(d, 0), Float64[]
    else
        size(directions, 1) == d && size(directions, 2) == length(variances) ||
            throw(DimensionMismatch("expected directions of size ($d, k) and variances of length k, got $(size(directions)) and $(length(variances))"))
        Um = collect(Float64, directions)
        Sv = collect(Float64, variances)
        all(isfinite, Um) && all(v -> isfinite(v) && v > 0.0, Sv) ||
            throw(ArgumentError("expected finite directions and positive finite variances"))
        for j in axes(Um, 2)
            u = view(Um, :, j)
            iszero(u) && Sv[j] == 1.0 && continue
            abs(dot(u, u) - 1.0) <= 1e-8 && all(i -> abs(dot(u, view(Um, :, i))) <= 1e-8, 1:j-1) ||
                throw(ArgumentError("active metric directions must be orthonormal (inactive columns must be zero with variance 1)"))
        end
        Um, Sv
    end
    c = if centre === nothing
        zeros(d)
    else
        length(centre) == d ||
            throw(DimensionMismatch("expected centre of length $d, got $(length(centre))"))
        cv = collect(Float64, centre)
        all(isfinite, cv) || throw(ArgumentError("centre entries must be finite"))
        cv
    end
    (c, D, U, S)
end

function resolve_frame_loss_metric(d::Integer, metric::NamedTuple;
                                   centre = get(metric, :centre, nothing))
    inverse_mass = get(metric, :inverse_mass, nothing)
    metric_valid = get(metric, :metric_valid, nothing)
    directions = haskey(metric, :directions) ? metric.directions : get(metric, :metric_directions, nothing)
    variances = haskey(metric, :variances) ? metric.variances : get(metric, :metric_variances, nothing)
    resolve_frame_loss_metric(d; inverse_mass, metric_valid, directions, variances, centre)
end

"""
    frame_loss(R, G; inverse_mass = nothing, metric_valid = nothing,
               directions = nothing, variances = nothing, centre = nothing) -> Vector{Float64}
    frame_loss(R, G, metric::NamedTuple; centre = get(metric, :centre, nothing)) -> Vector{Float64}

Per-coordinate standard score-matching loss of draws `R` and gradients `G` (each coordinates × draws, one draw per
column, in the model's coordinate order): for each coordinate `i`, the mean over draws of `(z_i + g_{z,i})^2`, which
is `0` for an exact standard normal.

Without a metric, `z = R` and `g_z = G`, matching the chart loss the warm-up monitors internally. With a diagonal
`inverse_mass` `D` (and optional origin shift `centre`, defaulting to `0`), `y = (R - centre) ./ sqrt.(D)` and
`h = G .* sqrt.(D)`. When `metric_valid` is passed alongside `inverse_mass` (as returned by
[`draws_chart`](@ref)`(...; metric = :diagonal)`), invalid or non-positive coordinates keep mass `1.0`, matching the
exact diagonal [`carried_start`](@ref) installs.

With low-rank `directions` `U` (`d × k`, orthonormal active columns or zero inactive columns whose `variances` entry
is `1`) and positive `variances` `S` (length `k`), scores under the inverse mass matrix
`diag(sqrt.(D)) * (I + U * diag(S .- 1) * U') * diag(sqrt.(D))` in `O(d * k * M)` without forming a `d × d` matrix:
`z = y + U * ((1 ./ sqrt.(S) .- 1) .* (U' * y))` and `g_z = h + U * ((sqrt.(S) .- 1) .* (U' * h))`.

Passing a `metric::NamedTuple` reads `inverse_mass`, `metric_valid`, `directions` (or `metric_directions`),
`variances` (or `metric_variances`), and `centre` when present — accepting a [`draws_chart`](@ref) fit, a sampler
state, or a low-rank metric estimate. Also accepts raw model draws and gradients `(D, GD)` with a training-fitted
`inverse_mass` and `centre` to score a no-chart baseline. Returns `NaN` per coordinate when `R` has no columns.
"""
function frame_loss(R::AbstractMatrix, G::AbstractMatrix;
                    inverse_mass::Union{AbstractVector,Nothing} = nothing,
                    metric_valid::Union{AbstractVector{Bool},Nothing} = nothing,
                    directions::Union{AbstractMatrix,Nothing} = nothing,
                    variances::Union{AbstractVector,Nothing} = nothing,
                    centre::Union{AbstractVector,Nothing} = nothing)
    size(G) == size(R) || throw(DimensionMismatch("the gradients G are $(size(G)), the positions R $(size(R))"))
    c, D, U, S = resolve_frame_loss_metric(size(R, 1); inverse_mass, metric_valid, directions, variances, centre)
    online_metric_column_loss(R, G, c, D, U, S)
end

function frame_loss(R::AbstractMatrix, G::AbstractMatrix, metric::NamedTuple;
                    centre = get(metric, :centre, nothing))
    size(G) == size(R) || throw(DimensionMismatch("the gradients G are $(size(G)), the positions R $(size(R))"))
    c, D, U, S = resolve_frame_loss_metric(size(R, 1), metric; centre)
    online_metric_column_loss(R, G, c, D, U, S)
end

Base.copy(c::Chart) = Chart(copy(c.d), copy(c.beta), copy(c.rho), copy(c.m), copy(c.L))
Base.all(f::typeof(isfinite), c::Chart) = all(f, c.d) && all(f, c.beta) && all(f, c.rho) && all(f, c.m) && all(f, c.L)

"""
    chart_vector(c) -> Vector, chart_from_vector(v, J, p) -> Chart

The chart as one vector `[d; vec(beta); rho; m; vec(L)]`: the runtime data of the sampler's density, so that a new
chart compiles nothing.
"""
chart_vector(c::Chart) = vcat(c.d, vec(c.beta), c.rho, c.m, vec(c.L))
function chart_from_vector(v::AbstractVector, J::Integer, p::Integer)
    o = 0
    take(n) = (r = v[o+1:o+n]; o += n; r)
    d = take(J)
    beta = reshape(take(J * p), J, p)
    rho = take(J)
    m = take(p)
    L = reshape(take(p * p), p, p)
    Chart(d, beta, rho, m, L)
end
chart_length(J::Integer, p::Integer) = 2J + J * p + p + p * p

# What a chart position needs from the model's declared prior and the chart: every effect's prior location and log
# scale, the log noise scale, and per effect the pseudo-observation's precision `r`, location `loc`, and the effect's
# Gaussian (mean `a`, variance `v`) given the shared values.
struct ChartParts
    mu::Vector{Float64}
    ls::Vector{Float64}
    lambda::Float64
    r::Vector{Float64}
    loc::Vector{Float64}
    a::Vector{Float64}
    v::Vector{Float64}
end

# `z` is any point whose shared values are `z[t.shared]` (a model or a chart position): the prior reads only those.
function chart_parts(t::Target, c::Chart, z::AbstractVector)
    J = length(t.effects)
    mu, ls, r, loc, a, v = zeros(J), zeros(J), zeros(J), zeros(J), zeros(J), zeros(J)
    lambda = Float64(t.prior(mu, ls, z))
    theta = view(z, t.shared)
    for j in 1:J
        precision = exp(-2 * ls[j])
        r[j] = exp(-2 * (c.rho[j] + lambda))
        v[j] = 1 / (precision + r[j])
        loc[j] = c.d[j] + dot(view(c.beta, j, :), theta)
        a[j] = v[j] * (mu[j] * precision + r[j] * loc[j])
    end
    ChartParts(mu, ls, lambda, r, loc, a, v)
end

"""
    chart_to_model(t, c, q) -> x, parts

The point with chart position `q` (shared values as they are) in the model's coordinates.
"""
function chart_to_model(t::Target, c::Chart, q::AbstractVector)
    P = chart_parts(t, c, q)
    x = collect(Float64, q)
    for (j, i) in enumerate(t.effects)
        centered = P.a[j] + sqrt(P.v[j]) * q[i]
        x[i] = t.form[j] * P.mu[j] + (centered - P.mu[j]) * exp((t.form[j] - 1) * P.ls[j])
    end
    x, P
end

"""
    chart_from_model(t, c, x) -> q, parts

The model point `x` at its chart position.
"""
function chart_from_model(t::Target, c::Chart, x::AbstractVector)
    P = chart_parts(t, c, x)
    q = collect(Float64, x)
    for (j, i) in enumerate(t.effects)
        centered = P.mu[j] + (x[i] - t.form[j] * P.mu[j]) * exp((1 - t.form[j]) * P.ls[j])
        q[i] = (centered - P.a[j]) / sqrt(P.v[j])
    end
    q, P
end

# The chart position of a frame position and back: the shared values are whitened by `N(m, L L')`.
function unwhiten(t::Target, c::Chart, r::AbstractVector)
    q = collect(Float64, r)
    q[t.shared] .= c.m .+ LowerTriangular(c.L) * r[t.shared]
    q
end
function whiten(t::Target, c::Chart, q::AbstractVector)
    r = collect(Float64, q)
    r[t.shared] .= LowerTriangular(c.L) \ (q[t.shared] .- c.m)
    r
end

"""
    frame_to_model(t, c, r) -> x
    model_to_frame(t, c, x) -> r

A frame position in the model's coordinates, and back.
"""
frame_to_model(t::Target, c::Chart, r::AbstractVector) = first(chart_to_model(t, c, unwhiten(t, c, r)))
model_to_frame(t::Target, c::Chart, x::AbstractVector) = whiten(t, c, first(chart_from_model(t, c, x)))

# Logarithm of the volume factor of the map from chart positions to the model's coordinates. The whitening adds the
# constant log det L, which is left out.
function chart_log_volume(t::Target, P::ChartParts)
    total = 0.0
    for j in eachindex(P.v)
        total += (t.form[j] - 1) * P.ls[j] + 0.5 * log(P.v[j])
    end
    total
end

"""
    chart_gradient(t, c, q, gx, parts) -> gq

Gradient, at chart position `q`, of the log density there (the model's plus the logarithm of the volume factor), from
the model's gradient `gx` at the same point. No further gradient of the model is taken: the chain rule runs through the
declared prior alone (`t.pullback`).
"""
function chart_gradient(t::Target, c::Chart, q::AbstractVector, gx::AbstractVector, P::ChartParts)
    J, p = length(t.effects), length(t.shared)
    gq = zeros(length(q))
    cmu, cls = zeros(J), zeros(J)          # what the log density changes with each effect's prior location and log scale
    clambda = 0.0                           # and with the log noise scale
    through_beta = zeros(p)                 # the pseudo-observation's location moves with the shared values
    for (j, i) in enumerate(t.effects)
        form, mu, ls, r, loc, a, v = t.form[j], P.mu[j], P.ls[j], P.r[j], P.loc[j], P.a[j], P.v[j]
        precision = exp(-2 * ls)
        unscale = exp((form - 1) * ls)      # model coordinate per unit of the centered effect
        s = sqrt(v)
        w = q[i]
        centered = a + s * w
        g = gx[i] * unscale                 # the log density's slope in the centered effect
        gq[i] = g * s
        cmu[j] = gx[i] * (form - unscale) + g * v * precision
        cls[j] = gx[i] * (centered - mu) * (form - 1) * unscale +
                 g * precision * v * (2 * (a - mu) + s * w) +
                 (form - 1) + precision * v
        clambda += g * v * r * (2 * (a - loc) + s * w) + v * r
        for k in 1:p
            through_beta[k] += g * v * r * c.beta[j, k]
        end
    end
    through_prior = zeros(length(q))
    t.pullback(through_prior, q, cmu, cls, clambda)
    for (k, i) in enumerate(t.shared)
        gq[i] = gx[i] + through_prior[i] + through_beta[k]
    end
    gq
end

"""
    chart_point(t, c, x, gx) -> q, gq

The chart position of a model point and the chart density's gradient there, from the model's gradient `gx` at the
point: no evaluation of the model.
"""
function chart_point(t::Target, c::Chart, x::AbstractVector, gx::AbstractVector)
    q, P = chart_from_model(t, c, x)
    q, chart_gradient(t, c, q, gx, P)
end

# The gradient in frame coordinates from the gradient at the chart position.
function frame_gradient(t::Target, c::Chart, gq::AbstractVector)
    gr = copy(gq)
    gr[t.shared] .= transpose(LowerTriangular(c.L)) * gq[t.shared]
    gr
end

"""
    frame_density!(g, t, c, r) -> f, x, lp, gx

The sampler's log density at frame position `r` (the model's at the point, plus the logarithm of the volume factor),
with its gradient written to `g`; also the model point `x`, the model's log density `lp` there and its gradient `gx`.
One gradient of the model.
"""
function frame_density!(g::AbstractVector, t::Target, c::Chart, r::AbstractVector)
    q = unwhiten(t, c, r)
    x, P = chart_to_model(t, c, q)
    gx = similar(x)
    lp = all(isfinite, x) ? Float64(t.density(gx, x)) : (fill!(gx, NaN); NaN)
    f = lp + chart_log_volume(t, P)
    g .= frame_gradient(t, c, chart_gradient(t, c, q, gx, P))
    f, x, lp, gx
end

"""
    model_gradient_from_frame(t, c, r, gr) -> x, gx

The model point of frame position `r` and the model's gradient there, from the gradient `gr` of the sampler's log
density at `r` (what a transition ends with): the chain rule of [`chart_gradient`](@ref) run backwards. No evaluation
of the model; one pullback through the declared prior.
"""
function model_gradient_from_frame(t::Target, c::Chart, r::AbstractVector, gr::AbstractVector)
    q = unwhiten(t, c, r)
    x, P = chart_to_model(t, c, q)
    J, p = length(t.effects), length(t.shared)
    gq = copy(gr)
    gq[t.shared] .= transpose(LowerTriangular(c.L)) \ gr[t.shared]
    gx = similar(x)
    cmu, cls = zeros(J), zeros(J)
    clambda = 0.0
    through_beta = zeros(p)
    for (j, i) in enumerate(t.effects)
        form, mu, ls, r_, loc, a, v = t.form[j], P.mu[j], P.ls[j], P.r[j], P.loc[j], P.a[j], P.v[j]
        precision = exp(-2 * ls)
        unscale = exp((form - 1) * ls)
        s = sqrt(v)
        w = q[i]
        centered = a + s * w
        g = gq[i] / s                       # the slope in the centered effect
        gx[i] = g / unscale
        cmu[j] = gx[i] * (form - unscale) + g * v * precision
        cls[j] = gx[i] * (centered - mu) * (form - 1) * unscale +
                 g * precision * v * (2 * (a - mu) + s * w) +
                 (form - 1) + precision * v
        clambda += g * v * r_ * (2 * (a - loc) + s * w) + v * r_
        for k in 1:p
            through_beta[k] += g * v * r_ * c.beta[j, k]
        end
    end
    through_prior = zeros(length(q))
    t.pullback(through_prior, q, cmu, cls, clambda)
    for (k, i) in enumerate(t.shared)
        gx[i] = gq[i] - through_prior[i] - through_beta[k]
    end
    x, gx
end
