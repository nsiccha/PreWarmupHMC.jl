"""
    Target(built, plan; cells, noise_log_scale = nothing, backend = AutoEnzyme(; mode = Enzyme.Reverse))

How the method sees a model: a bound and built ReactiveKernelsPPL model (`plan`, `built = build_kernel(plan)`)
together with its cells.

`cells` names every array of effects and, for each, the two model values that give its prior location and the
logarithm of its prior scale, in the spelling ReactiveKernelsPPL's `adaptive_centering_problem` takes, plus how the
model writes the effect (`target`: `1.0` centered, `0.0` noncentered):

    cells = (theta = (location = :mu, log_scale = :theta_ls, target = 1.0),)

A location or log scale is a number or the name of a model value that is a scalar or has the effect array's shape.
It may depend on the shared parameters only (every coordinate that is not an effect); this is checked.

A cell may also say `coupled = true`: the data hold its effects only in combination, as for the coefficients of a
Gaussian process or a spline, not each effect by its own observations, as for a hierarchical model's groups.

    cells = (eta = (location = 0.0, log_scale = 0.0, target = 0.0, coupled = true),)

The chart learned then defaults to the few-directions chart ([`default_family`](@ref)). The per-effect chart fits each
effect's scale from gradients, which gives its spread with every other coordinate held fixed; for coupled effects
that is several times their spread given the shared values, and its frame is worse than a diagonal metric's.
Cells are not coupled by default.

A coupled cell can declare `centre_features = (:feature_a, :feature_b)`, named scalar or effect-shaped vector
model values that describe nonlinear changes in its conditional centre. The few-directions chart fits their
coefficients as well as a linear term in the shared coordinates. Features may read shared parameters, data and other
cells' effects, but not their own cell's. A cell whose effects a feature reads is then charted before the cell that
reads it: the chart comes in levels ([`FewChartFamily`](@ref)), and cells whose features read each other in a cycle
are refused. Structural dependency validation includes reads whose derivative is zero at the validation point.
Features and their first-order pullback are evaluated from the model graph. Products or other nonlinear combinations
must be named explicitly. Coefficients and feature slots are local to the declaring cell. An empty tuple (the
default) keeps the original linear family.

`noise_log_scale` names a scalar model value: the logarithm of the scale of the observation noise, where the model
has one such scale as a parameter (`noise_log_scale = :sigma_ls` with `sigma_ls = log(sigma)` in the model). The
stand-ins are then held in units of that scale. It, too, may depend on the shared parameters only.

The fields: `names` (the unconstrained coordinates, in the model's packed order), `effects` and `shared` (their
positions), `form` (per effect, the cell's `target`), `coupled` (per effect, whether its cell is coupled), and three
functions used by the lanes:

- `density(g, x)` returns the log density at `x` and writes its gradient to `g`;
- `prior(mu, ls, x)` writes every effect's prior location and log scale at `x` and returns the logarithm of the
  declared noise scale there (`0.0` when none is declared);
- `pullback(out, x, cmu, cls, clambda)` writes to `out` the gradient, in all coordinates, of
  `sum(cmu .* mu) + sum(cls .* ls) + clambda * lambda`.

The three functions of a ReactiveKernelsPPL model keep work space, so one task at a time may call them. `replicate`
makes another `Target` of the same model with its own work space, for another task; [`lanes`](@ref) makes one per
task it runs. A `Target` put together from functions by hand (`Target(names, effects, form, density, prior,
pullback; coupled = falses(length(effects)))`) has `replicate === nothing`, which says that its functions may be
called from several tasks at once.
"""
struct Target{D,P,B,C}
    names::Vector{String}
    effects::Vector{Int}
    shared::Vector{Int}
    form::Vector{Float64}
    coupled::Vector{Bool}
    density::D
    prior::P
    pullback::B
    centres::C
    replicate::Union{Nothing,Function}
    replicas::Vector{Any}                   # the replicates made so far, kept for the next call

    function Target(names, effects, form, density::D, prior::P, pullback::B; replicate = nothing,
                    coupled = falses(length(effects)), centres = nothing) where {D,P,B}
        d = length(names)
        allunique(effects) && all(in(1:d), effects) ||
            throw(ArgumentError("the effects' positions must be distinct and lie in 1:$d"))
        length(form) == length(effects) || throw(ArgumentError("one form is needed per effect"))
        all(f -> f == 0 || f == 1, form) ||
            throw(ArgumentError("a cell's target is 1.0 (the model writes the effect centered) or 0.0 (noncentered)"))
        length(coupled) == length(effects) || throw(ArgumentError("`coupled` says, per effect, whether its cell is " *
                                                                  "coupled: it needs $(length(effects)) entries"))
        shared = setdiff(1:d, effects)
        new{D,P,B,typeof(centres)}(collect(String, names), collect(Int, effects), shared, collect(Float64, form),
                   collect(Bool, coupled), density, prior, pullback, centres, replicate, Any[])
    end
end

dimension(@nospecialize(t::Target)) = length(t.names)
centre_width(@nospecialize(t::Target)) = t.centres === nothing ? 0 : t.centres.width
centre_width(model::NamedTuple) = get(model, :centre_width, 0)
# The number of levels of the few-directions chart (`centre_levels`): more than one when a cell's centre features read
# another cell's effects.
centre_level_count(@nospecialize(t::Target)) =
    t.centres === nothing || !hasproperty(t.centres, :levels) ? 1 : length(t.centres.levels)
centre_level_count(model::NamedTuple) = get(model, :centre_levels, 1)

# `n` targets of the same model that `n` tasks may use at the same time, the first being `t` itself. Call it from one
# task: a replicate is prepared, and its gradient compiled, here and not in the tasks.
function replicates(@nospecialize(t::Target), n::Integer)
    n <= 1 && return Target[t]
    t.replicate === nothing && return Target[t for _ in 1:n]
    while length(t.replicas) < n - 1
        push!(t.replicas, t.replicate())
    end
    Target[t; t.replicas[1:n-1]]
end

function Base.show(io::IO, @nospecialize(t::Target))
    print(io, "Target with ", dimension(t), " coordinates: ", length(t.shared), " shared, ", length(t.effects), " effects")
    any(t.coupled) && print(io, " (", count(t.coupled), " coupled)")
end

# A cell's `coupled` (false when it does not say), checked.
function cell_coupled(site, cell)
    c = get(cell, :coupled, false)
    c isa Bool || throw(ArgumentError("cell $site: `coupled` is true or false; got $(repr(c))"))
    c
end

# Feature slots are local to a cell. In particular, adding cells does not make
# a dense matrix of every effect against every cell's features.
function cell_centre_features(site, cell)
    features = get(cell, :centre_features, ())
    features isa Tuple && all(x -> x isa Symbol, features) || throw(ArgumentError(
        "cell $site: `centre_features` must be a tuple of model value names"))
    allunique(features) || throw(ArgumentError("cell $site: repeated centre feature"))
    isempty(features) || cell_coupled(site, cell) || throw(ArgumentError(
        "cell $site: `centre_features` requires `coupled = true`"))
    features
end

# The cells whose effects a cell's centre features read (`owners`: a coordinate's cell), from the model graph's
# structural reads (`partition_footprint`): these include both arms of a branch and reads whose derivative vanishes at
# the exemplar, which a numerical gradient probe would miss. `:whole` where the graph does not say which coordinates.
function centre_feature_reads(built, plan, features::Tuple, owners::AbstractDict)
    isempty(features) && return Int[]
    q = ReactiveKernelsPPL.prepare_query(built, plan, features)
    fp = ReactiveKernels.partition_footprint(q, zeros(built.layout.total)).unconstrained
    fp === :whole && return :whole
    sort!(unique(Int[owners[i] for i in fp if haskey(owners, i)]))
end

"""
    centre_levels(sites, features, reads) -> Vector{Int}

The level of each cell's chart, when centre features read other cells' effects (`reads[c]`: the cells whose effects
the features `features[c]` of cell `sites[c]` read). A cell whose effects some feature reads is charted after every
cell its own features read, so its level is one more than theirs (1 if they read none). Every cell no feature reads
is charted together in the last level, one after the deepest read cell; with no such reads every cell is in level 1.

Refused, naming the cells and their features: a feature that reads its own cell's effects (the chart of a cell's
effects cannot move its centre with those same effects), features whose reads form a cycle, and features whose reads
the model graph does not resolve to coordinates.
"""
function centre_levels(sites, features, reads)
    n = length(sites)
    for c in 1:n
        reads[c] === :whole && throw(ArgumentError(
            "cell $(sites[c]): the model graph does not say which coordinates its centre features " *
            "$(features[c]) read, so the cells charted before it cannot be told; a centre feature may read shared " *
            "parameters, data and other cells' effects"))
        c in reads[c] && throw(ArgumentError(
            "cell $(sites[c]): its centre features $(features[c]) read its own effects; a centre feature may read " *
            "shared parameters, data and other cells' effects (those cells are then charted before it)"))
    end
    read = falses(n)
    foreach(r -> read[r] .= true, reads)
    depth, state = zeros(Int, n), zeros(Int, n)            # state: 0 not seen, 1 on the path, 2 done
    path = Int[]
    function visit(c)
        state[c] == 2 && return depth[c]
        if state[c] == 1
            cycle = [path[findfirst(==(c), path):end]; c]
            throw(ArgumentError("the centre features of cells " * join(sites[cycle], " → ") *
                " read each other's effects in a cycle (" *
                join(("$(sites[a]) $(features[a]) reads $(sites[b])" for (a, b) in zip(cycle, cycle[2:end])), ", ") *
                "); every cell's centre has to be charted after the cells it reads"))
        end
        state[c] = 1
        push!(path, c)
        depth[c] = 1 + maximum(visit, reads[c]; init = 0)
        pop!(path)
        state[c] = 2
        depth[c]
    end
    foreach(visit, 1:n)
    deepest = maximum((depth[c] for c in 1:n if read[c]); init = 0)
    [read[c] ? depth[c] : deepest + 1 for c in 1:n]
end

# Group the cells in declaration order. The runtime layout needs the cell indices, the native one their effects.
function centre_level_members(levels)
    members = [Int[] for _ in 1:maximum(levels; init = 1)]
    for (c, l) in enumerate(levels)
        push!(members[l], c)
    end
    members
end
centre_level_positions(levels, blocks) =
    [Int[j for c in group for j in blocks[c]] for group in centre_level_members(levels)]

# One endpoint of a cell: a constant, or the position of a named model value among the queried ones.
const Endpoint = Union{Float64,Int}

# Non-parametric callables keeping prepared ReactiveKernelsPPL sampler and query types out of `Target{D,P,B,C}`:
# each call crosses one function barrier before the compiled kernel or AD pullback runs.
_sampler_density!(sampler, g, x) = Float64(ReactiveKernelsPPL.sampler_value_and_gradient!(sampler, g, x)[1])

struct PreparedSamplerDensity <: Function
    sampler::Any
end
(d::PreparedSamplerDensity)(g, x)::Float64 = _sampler_density!(d.sampler, g, x)

struct ConstantPrior <: Function
    blocks::Vector{UnitRange{Int}}
    locations::Vector{Endpoint}
    log_scales::Vector{Endpoint}
end
function (p::ConstantPrior)(mu, ls, x)::Float64
    for (b, block) in enumerate(p.blocks)
        mu[block] .= p.locations[b]
        ls[block] .= p.log_scales[b]
    end
    0.0
end

struct ZeroPullback <: Function end
(::ZeroPullback)(out, x, cmu, cls, clambda) = (fill!(out, 0.0); nothing)

function _query_values(query, single::Bool, x)
    v = Base.invokelatest(query, x)
    single ? (v,) : v
end
_spread!(dest, block, v::Real) = (dest[block] .= v)
_spread!(dest, block, v::AbstractArray) = (dest[block] .= vec(v))
_gather(c, block, v::Real) = sum(view(c, block))
_gather(c, block, v::AbstractArray) = reshape(c[block], size(v))

function _apply_query_pullback!(out, prepared, seed, x)
    out .= ReactiveKernelsPPL.ad_pullback(prepared, seed, x)
    nothing
end

struct PreparedQueryPrior <: Function
    query::Any
    single::Bool
    blocks::Vector{UnitRange{Int}}
    locations::Vector{Endpoint}
    log_scales::Vector{Endpoint}
    noise::Union{Nothing,Int}
end
function (p::PreparedQueryPrior)(mu, ls, x)::Float64
    vals = _query_values(p.query, p.single, x)
    for (b, block) in enumerate(p.blocks)
        l, s = p.locations[b], p.log_scales[b]
        l isa Int ? _spread!(mu, block, vals[l]) : (mu[block] .= l)
        s isa Int ? _spread!(ls, block, vals[s]) : (ls[block] .= s)
    end
    p.noise === nothing ? 0.0 : Float64(vals[p.noise])
end

function _query_seeds(exemplar, blocks, locations, log_scales, noise, single::Bool, cmu, cls, clambda)
    acc = Any[zero(v) for v in exemplar]
    noise === nothing || (acc[noise] = acc[noise] + clambda)
    for (b, block) in enumerate(blocks)
        l, s = locations[b], log_scales[b]
        l isa Int && (acc[l] = acc[l] + _gather(cmu, block, exemplar[l]))
        s isa Int && (acc[s] = acc[s] + _gather(cls, block, exemplar[s]))
    end
    single ? only(acc) : Tuple(acc)
end

struct PreparedQueryPullback <: Function
    prepared::Any
    exemplar::Any
    single::Bool
    blocks::Vector{UnitRange{Int}}
    locations::Vector{Endpoint}
    log_scales::Vector{Endpoint}
    noise::Union{Nothing,Int}
end
function (p::PreparedQueryPullback)(out, x, cmu, cls, clambda)
    seed = _query_seeds(p.exemplar, p.blocks, p.locations, p.log_scales, p.noise, p.single, cmu, cls, clambda)
    _apply_query_pullback!(out, p.prepared, seed, x)
end

struct PreparedCentreValues <: Function
    query::Any
    single::Bool
    blocks::Vector{UnitRange{Int}}
    slots::Vector{Vector{Int}}
end
function (p::PreparedCentreValues)(out, x)
    fill!(out, 0.0)
    vals = _query_values(p.query, p.single, x)
    for (block, fs) in zip(p.blocks, p.slots), (k, slot) in enumerate(fs)
        v = vals[slot]
        out[block, k] .= v
    end
    nothing
end

function _centre_seeds(exemplar, blocks, slots, single::Bool, c)
    acc = Any[zero(v) for v in exemplar]
    for (block, fs) in zip(blocks, slots), (k, slot) in enumerate(fs)
        acc[slot] = acc[slot] + (exemplar[slot] isa Real ? sum(view(c, block, k)) : c[block, k])
    end
    single ? only(acc) : Tuple(acc)
end

struct PreparedCentrePullback <: Function
    prepared::Any
    exemplar::Any
    single::Bool
    blocks::Vector{UnitRange{Int}}
    slots::Vector{Vector{Int}}
end
function (p::PreparedCentrePullback)(out, x, c)
    seed = _centre_seeds(p.exemplar, p.blocks, p.slots, p.single, c)
    _apply_query_pullback!(out, p.prepared, seed, x)
end

function target_centres(built, plan, cells, blocks, effects, backend)
    features = [cell_centre_features(site, cell) for (site, cell) in pairs(cells)]
    width = maximum(length, features; init = 0)
    width == 0 && return nothing
    R = ReactiveKernelsPPL
    wanted = unique(Symbol[f for fs in features for f in fs])
    selection = Tuple(wanted)
    single = length(wanted) == 1
    q = R.prepare_query(built, plan, selection)
    u0 = zeros(built.layout.total)
    owners = Dict(effects[j] => c for (c, block) in enumerate(blocks) for j in block)
    reads = [centre_feature_reads(built, plan, fs, owners) for fs in features]
    levels = centre_level_positions(centre_levels(collect(keys(cells)), features, reads), blocks)
    exemplar = _query_values(q, single, u0)
    slots = [Int[findfirst(==(f), wanted) for f in fs] for fs in features]
    for (block, fs) in zip(blocks, slots), slot in fs
        v = exemplar[slot]
        v isa Real || (v isa AbstractVector && length(v) == length(block)) || throw(ArgumentError(
            "centre feature `$(wanted[slot])` must be scalar or a vector with $(length(block)) entries"))
    end
    values! = PreparedCentreValues(q, single, blocks, slots)
    pb = R.prepare_query_ad(R.prepare_ad_pullback, built, plan, selection, backend,
                            _centre_seeds(exemplar, blocks, slots, single, zeros(length(effects), width)), u0)
    pullback! = PreparedCentrePullback(pb, exemplar, single, blocks, slots)
    (; width, levels, values!, pullback!)
end

function Target(built, plan; cells::NamedTuple, noise_log_scale::Union{Nothing,Symbol} = nothing,
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
    R = ReactiveKernelsPPL
    layout = built.layout
    d = layout.total
    names = String.(R.coordinate_names(layout))
    catalogue = R.density_factors(built, plan)

    wanted = Symbol[]                       # the named model values to query, each once
    port(v::Real) = Float64(v)
    function port(v::Symbol)
        i = findfirst(==(v), wanted)
        i === nothing ? (push!(wanted, v); length(wanted)) : i
    end
    effects, form, coupled = Int[], Float64[], Bool[]
    blocks = UnitRange{Int}[]               # each cell's effects, as positions in `effects`
    locations, log_scales = Endpoint[], Endpoint[]
    for (site, cell) in pairs(cells)
        for key in (:location, :log_scale, :target)
            haskey(cell, key) || throw(ArgumentError("cell $site needs `$key`"))
        end
        owned = collect(Int, R.factor_coordinates(R.select_factors(catalogue; kind = :prior, site)))
        isempty(owned) && throw(ArgumentError("cell $site: the model has no prior statement for a parameter of that name"))
        push!(blocks, length(effects) .+ (1:length(owned)))
        append!(effects, owned)
        append!(form, fill(Float64(cell.target), length(owned)))
        append!(coupled, fill(cell_coupled(site, cell), length(owned)))
        push!(locations, port(cell.location))
        push!(log_scales, port(cell.log_scale))
    end
    isempty(effects) && throw(ArgumentError("`cells` names no effects"))
    noise = noise_log_scale === nothing ? nothing : port(noise_log_scale)
    J = length(effects)
    u0 = zeros(d)
    centres = target_centres(built, plan, cells, blocks, effects, backend)

    replicate = () -> Target(built, plan; cells, noise_log_scale, backend)
    sampler = R.prepare_sampler(built, plan, u0; backend, warm = true)      # the gradient is compiled here
    density = PreparedSamplerDensity(sampler)

    if isempty(wanted)                      # every location and log scale is a constant
        prior = ConstantPrior(blocks, locations, log_scales)
        pullback = ZeroPullback()
        return Target(names, effects, form, density, prior, pullback; replicate, coupled, centres)
    end

    selection = Tuple(wanted)               # a selection of one name gives its value, not a tuple of one
    single = length(wanted) == 1
    query = R.prepare_query(built, plan, selection)
    exemplar = _query_values(query, single, u0)
    for (b, block) in enumerate(blocks), e in (locations[b], log_scales[b])
        e isa Int || continue
        v = exemplar[e]
        v isa Real || length(v) == length(block) || throw(ArgumentError(
            "the model value `$(wanted[e])` has $(length(v)) entries, but its cell has $(length(block)) effects"))
    end
    noise === nothing || exemplar[noise] isa Real ||
        throw(ArgumentError("`noise_log_scale` must name a scalar model value; `$noise_log_scale` has $(length(exemplar[noise])) entries"))
    prior = PreparedQueryPrior(query, single, blocks, locations, log_scales, noise)
    prepared = R.prepare_query_ad(R.prepare_ad_pullback, built, plan, selection, backend,
                                  _query_seeds(exemplar, blocks, locations, log_scales, noise, single, zeros(J), zeros(J), 0.0), u0)
    pullback = PreparedQueryPullback(prepared, exemplar, single, blocks, locations, log_scales, noise)

    t = Target(names, effects, form, density, prior, pullback; replicate, coupled, centres)
    # The lanes change the effects' coordinates but not the shared parameters', and they read the prior's location
    # and log scale at a point of either kind. That is only right if neither reads an effect.
    probe = zeros(d)
    t.pullback(probe, u0, ones(J), ones(J), 1.0)
    reads = [names[i] for i in effects if probe[i] != 0]
    isempty(reads) || throw(ArgumentError(
        "a cell's location or log scale, or the noise scale, reads an effect ($(join(first(reads, 3), ", "))); " *
        "effects whose prior depends on other effects are not supported"))
    t
end
