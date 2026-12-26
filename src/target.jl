"""
    Target(built, plan; cells, noise_log_scale = nothing, backend = AutoEnzyme(; mode = Enzyme.Reverse),
           prepare = false, progress = nothing)

How the method sees a model: a bound and built ReactiveKernelsPPL model (`plan`, `built = build_kernel(plan)`)
together with its cells.

`cells` names every array of effects and, for each, the two model values that give its prior location and the
logarithm of its prior scale, in the spelling ReactiveKernelsPPL's `adaptive_centering_problem` takes, plus how the
model writes the effect (`target`: `1.0` centered, `0.0` noncentered):

    cells = (theta = (location = :mu, log_scale = :theta_ls, target = 1.0),)

A location or log scale is a number or the name of a model value: a scalar, a real array with the cell's number of
effects (read in Julia's column-major order), or a vector of real arrays (one per plate member, read concatenated in
member order and column-major within each member, covering members of different sizes). It may depend on the shared
parameters only (every coordinate that is not an effect); cell specifications, endpoint shapes and structural
dependencies are checked before the model's gradient is compiled.

A model whose parameters are all shared, such as a pooled regression, has no cells: `cells = (;)`, or `nothing` as
BayesianRegressionModels' `rk_centering_cells` gives for it. Its chart is then the Gaussian of the shared parameters
alone.

A cell may also say `coupled = true`: the data hold its effects only in combination, as for the coefficients of a
Gaussian process or a spline, not each effect by its own observations, as for a hierarchical model's groups.

    cells = (eta = (location = 0.0, log_scale = 0.0, target = 0.0, coupled = true),)

The chart learned then defaults to the few-directions chart ([`default_family`](@ref)). The per-effect chart fits each
effect's scale from gradients, which gives its spread with every other coordinate held fixed; for coupled effects
that is several times their spread given the shared values, and its frame is worse than a diagonal metric's.
Cells are not coupled by default.

A cell can declare `centre_features = (:feature_a, :feature_b)`, named scalar, effect-shaped real array, or
plate-member vector-of-arrays model values that describe nonlinear changes in its conditional centre. The chart fits
their coefficients as well as a linear term in the shared coordinates. Features may read shared parameters, data and
other cells' effects, but not their own cell's. A cell whose effects a feature reads is then charted before the cell
that reads it: the chart comes in levels ([`FewChartFamily`](@ref)), and cells whose features read each other in a
cycle are refused. Structural dependency validation includes reads whose derivative is zero at the validation point.
Features and their first-order pullback are evaluated from the model graph. Products or other nonlinear combinations
must be named explicitly. Coefficients and feature slots are local to the declaring cell.

For a matrix with groups in rows and terms in columns, use one named tuple per column in place of
site-wide features. For example, with `cross2 = a .* z[:, 1]` in the model, use

    cells = (z = (location = 0.0, log_scale = :ls, target = 0.0,
                  columns = ((;), (centre_features = (:cross2,),))),)

Each column is a separate cell for chart ordering and feature slots. A feature supplies a scalar or one
value per row. Plate members can have different row counts and must share the declared width. Their
column values concatenate in member order. The prior, target and packing still apply to the entire site.

A cell that is not coupled declares features where its effects each have their own data but the model's value that
the data inform adds other cells' effects to it. Correlated effects declared by their own term are the case: with an
LKJ Cholesky factor `C`, effect `k` enters the model as `mu_k + tau_k * (C[k, k] * z_k + sum(C[k, i] * z_i for i < k))`,
its cell's location and log scale (`mu_k`, `log(tau_k * C[k, k])`) can read only shared values, and the cross term
`cross_k = tau_k .* (C[k, 1] .* z_1 .+ ... .+ C[k, k - 1] .* z_(k-1))` is its feature. Without it, an effect that its
data inform strongly is charted as a thin ridge along the earlier effects. The chart is then the per-effect Gaussian in
levels ([`default_family`](@ref)), and the target acceptance stays that of cells that are not coupled.

For a coupled cell, `centre_candidates = :model` (the default) offers every scalar or cell-length vector
authored by the model that reads only shared coordinates, data or earlier levels, plus the logarithm of
each such value the graph proves positive. Explicit tuples establish the chart order. The automatic pool
can also put uncoupled cells that declare no features first where a value reads their effects. It never orders
peers by name or declaration order. Set `centre_candidates = (:value_a, :value_b)` to offer just those names, or `:none` to use only
the declared features. An uncoupled cell offers no candidates. Only the few-directions chart
selects candidates. Choosing another chart family explicitly leaves them unused.

At each refit the chart adds the candidate that most reduces the cell's centre error on held-out chains.
It stops when no candidate reduces that error by at least 1% or the cell has used its `centre_slots`
([`FewChartFamily`](@ref)). The chart always keeps declared features and counts them first.
[`centre_picks`](@ref) names each cell's picks in the trace and the fitted chart.

`noise_log_scale` names a scalar model value: the logarithm of the scale of the observation noise, where the model
has one such scale as a parameter (`noise_log_scale = :sigma_ls` with `sigma_ls = log(sigma)` in the model). The
stand-ins are then held in units of that scale. It, too, may depend on the shared parameters only.

By default construction validates the layout and queries, leaving derivative preparation to the first
density or pullback call. A chart run checks memory first and prepares on the coordinating task.
Use `prepare = true` to compile at construction, for example to check the model or collect compiler diagnostics.
For a large model this can take minutes. Pass a live Treebars node as `progress` at eager construction or at
sampling. On that node every
preparation shows its phases with their elapsed times: ReactiveKernelsPPL's "prepare the density program" and "prepare
its gradient", with the native compile under the second, and "prepare the query program" and "prepare its derivative"
for the cells' prior values (and, before the gradient, their centre features). The default `nothing` records nothing
and prepares the same target. Replicas record nothing.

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
task it runs. A replicate reuses this target's validated cells and centre layout and prepares only its own queries
and derivatives. A `Target` put together from functions by hand (`Target(names, effects, form, density, prior,
pullback; coupled = falses(length(effects)))`) has `replicate === nothing`, which says that its functions may be
called from several tasks at once.

    Target(t::Target; density)

The target `t` with another log density around its own: `density(f)` takes `t.density` and returns the function
`(g, x) -> lp` to call in its place, for example one that counts calls or answers `-Inf` with a zero gradient where the
model throws. Everything else is `t`'s, and the model is prepared when `t` would be, before the first call. Every
replicate of the new target is a replicate of `t` with `density` applied to its own function, so what the returned
function keeps to itself belongs to one task. What `density` shares between them needs a lock or atomics.

    counted = Target(t; density = f -> (g, x) -> (Threads.atomic_add!(calls, 1); f(g, x)))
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

# A density around another one, which `prepare_target!` still reaches.
struct WrappedDensity{F,D} <: Function
    call::F
    inner::D
end
(d::WrappedDensity)(g, x)::Float64 = d.call(g, x)
Target(t::Target; density) =
    Target(t.names, t.effects, t.form, WrappedDensity(density(t.density), t.density), t.prior, t.pullback;
           replicate = t.replicate === nothing ? nothing : () -> Target(t.replicate(); density),
           coupled = t.coupled, centres = t.centres)

dimension(@nospecialize(t::Target)) = length(t.names)
centre_width(@nospecialize(t::Target)) = t.centres === nothing ? 0 : t.centres.width
centre_width(model::NamedTuple) = get(model, :centre_width, 0)
# The number of levels of the few-directions chart (`centre_levels`): more than one when a cell's centre features read
# another cell's effects.
centre_level_count(@nospecialize(t::Target)) =
    t.centres === nothing || !hasproperty(t.centres, :levels) ? 1 : length(t.centres.levels)
centre_level_count(model::NamedTuple) = get(model, :centre_levels, 1)
# The largest pool used by any one cell, including its declared features.
centre_maximum(t::Target) = t.centres === nothing ? 0 : get(t.centres, :maximum, t.centres.width)
centre_maximum(model::NamedTuple) = get(model, :centre_maximum, centre_width(model))
# How many of the feature slots hold declared `centre_features` (the first ones); the rest hold `centre_candidates`.
centre_declared(t::Target) = t.centres === nothing ? 0 : get(t.centres, :declared, t.centres.width)
centre_declared(model::NamedTuple) = get(model, :centre_declared, centre_width(model))
# The candidates' names, one a candidate slot, in slot order.
centre_candidate_names(t::Target) = t.centres === nothing ? () : Tuple(get(t.centres, :candidates, ()))
centre_candidate_names(model::NamedTuple) = get(model, :centre_candidates, ())
# Per effect, the cell whose candidates its centre may pick (its position in `cells`), 0 for a cell without them.
centre_cells(t::Target) = t.centres === nothing ? zeros(length(t.effects)) :
    get(t.centres, :cells, zeros(length(t.effects)))
centre_cells(model::NamedTuple) = get(model, :centre_cells, zeros(length(model.effects)))
# The cells' names, in the order of `cells` (what `centre_cells` counts).
centre_sites(t::Target) = t.centres === nothing ? () : Tuple(get(t.centres, :sites, ()))
centre_sites(model::NamedTuple) = get(model, :centre_sites, ())
centre_counts(t::Target) = t.centres === nothing ? Float64[] : get(t.centres, :counts, Float64[])
centre_counts(model::NamedTuple) = get(model, :centre_counts, Float64[])

"""
    centre_picks(t, control) -> NamedTuple

The centre candidates ([`Target`](@ref)'s `centre_candidates`) that a few-directions chart's `control` reads, per cell
that offers candidates, in slot order: `(; z = (:a, :b))` for a cell `z` whose centre reads the candidates `a` and `b`,
`(; z = ())` for one whose centre reads none of its candidates. `t` is the target or the model record (as from
`online_rkppl_model`) the chart was learned for; a chart learned while the entries ran is the `control` they return.

    centre_picks(t, report::NamedTuple)

Pass the report returned by `online_step` to read the proposed chart's picks from its learning trace, in selection
order per cell, even when the chart was rejected. With candidates and at least one slot, a call without a refit
returns `nothing`. Without candidate slots the result is an empty named tuple.
"""
function centre_picks end

# `n` targets of the same model that `n` tasks may use at the same time, the first being `t` itself. Call it from one
# task: a replicate is prepared, and its gradient compiled, here and not in the tasks.
function replicates(@nospecialize(t::Target), n::Integer)
    prepare_target!(t)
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
    features
end

# The cells whose effects a cell's centre features read (`owners`: a coordinate's cell), from the model graph's
# structural reads (`partition_footprint`): these include both arms of a branch and reads whose derivative vanishes at
# the exemplar, which a numerical gradient probe would miss. `:whole` where the graph does not say which coordinates.
function centre_feature_reads(built, plan, features::Tuple, owners::AbstractDict, u0)
    isempty(features) && return Int[]
    q = ReactiveKernelsPPL.prepare_query(built, plan, features)
    fp = ReactiveKernels.partition_footprint(q, u0).unconstrained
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
# each call crosses one function barrier before the compiled kernel or AD pullback runs. Such a call boxes a number it
# returns or is given, so numbers cross it in a vector of one entry that the callable keeps.
function _sampler_density!(value, sampler, g, x)
    value[1] = ReactiveKernelsPPL.sampler_value_and_gradient!(sampler, g, x)[1]
    nothing
end

# One preparation per target, shared by its density and both pullbacks. These objects
# already require a separate workspace per task. Release the builder after success.
mutable struct TargetPreparation
    build::Union{Nothing,Function}
end
function ensure_prepared!(state::TargetPreparation, progress = nothing)
    build = state.build
    if build !== nothing
        build(progress)
        state.build = nothing
    end
    nothing
end
mutable struct PreparedSamplerDensity <: Function
    sampler::Any
    state::TargetPreparation
    value::Vector{Float64}
end
function (d::PreparedSamplerDensity)(g, x)::Float64
    ensure_prepared!(d.state)
    _sampler_density!(d.value, d.sampler, g, x)
    d.value[1]
end
prepare_density!(density, progress) = nothing          # a function given by hand
prepare_density!(density::PreparedSamplerDensity, progress) = ensure_prepared!(density.state, progress)
prepare_density!(density::WrappedDensity, progress) = prepare_density!(density.inner, progress)
function prepare_target!(@nospecialize(t::Target), progress = nothing)
    prepare_density!(t.density, progress)
    t
end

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

# The same inside a compiled call, for a prepared query whose type is known there.
_query_entries(query, x, ::Val{true}) = (query(x),)
_query_entries(query, x, ::Val{false}) = query(x)

# A query's result is a tuple of values of different types. Julia boxes the whole tuple each time it is indexed with a
# position known only at run time, and `map` collects one of more than 31 entries through an array. These two read each
# entry at a literal position instead, so neither allocates at any width: `f` of every entry, and `f(entries..., args...)`
# for the entries at position `at` of tuples of one length.
@generated _map_entries(f::F, values::Tuple) where {F} =
    Expr(:tuple, (:(f(getfield(values, $i))) for i in 1:fieldcount(values))...)
@generated function _at_entry(f::F, tuples::Tuple{Tuple,Vararg{Tuple}}, at::Int, args::Vararg{Any,N}) where {F,N}
    widths = map(fieldcount, fieldtypes(tuples))
    allequal(widths) || return :(throw(DimensionMismatch("tuples of different lengths")))
    calls = map(1:first(widths)) do i
        entries = (:(getfield(getfield(tuples, $t), $i)) for t in 1:fieldcount(tuples))
        :(at == $i && (f($(entries...), args...); return nothing))
    end
    Expr(:block, calls..., :(throw(BoundsError(tuples, at))))
end

_endpoint_count(v::Real) = 1
_endpoint_count(v::AbstractArray{<:Real}) = length(v)
_endpoint_count(v::AbstractVector{<:AbstractArray{<:Real}}) = sum(length, v; init = 0)

# How the closed kernels read an endpoint (`online_rkppl_model`).
_endpoint_kind(::Real) = :scalar
_endpoint_kind(::AbstractVector{<:Real}) = :vector
_endpoint_kind(::AbstractArray{<:Real}) = :array
_endpoint_kind(::AbstractVector{<:AbstractArray{<:Real}}) = :plate
_endpoint_kind(_) = nothing

# Per-member dimensions of a plate-scoped latent (`built.layout.cell_latents`), or `nothing` for non-plate cells
# (and older ReactiveKernelsPPL builds without `cell_latents`).
function _cell_member_port(built, owned::AbstractVector{Int})
    layout = built.layout
    hasproperty(layout, :cell_latents) || return nothing
    isempty(layout.cell_latents) && return nothing
    isempty(owned) && return nothing
    first_i, n = first(owned), length(owned)
    owned == first_i:(first_i + n - 1) || return nothing
    entry = nothing
    for e in layout.entries
        if e.offset == first_i && e.size == n
            entry = e
            break
        end
    end
    entry === nothing && return nothing
    haskey(layout.cell_latents, entry.name) || return nothing
    dims_port = last(layout.cell_latents[entry.name])
    haskey(built.spec.ports, dims_port) || return nothing
    dims_port
end

function _cell_member_dims(built, plan, owned, u0)
    dims_port = _cell_member_port(built, owned)
    dims_port === nothing && return nothing
    q = ReactiveKernelsPPL.prepare_query(built, plan, (dims_port,))
    Base.invokelatest(q, u0)
end

# Refuse a cell endpoint (location, log scale, or explicit centre feature/candidate) that does not fit the cell's `n`
# effects.
function _validate_cell_endpoint(v, name::Symbol, site::Symbol, n::Int, member_dims = nothing)
    v isa Real && return nothing
    if v isa AbstractArray{<:Real}
        length(v) == n || throw(ArgumentError(
            "the model value `$name` has $(length(v)) entries, but cell `$site` has $n effects"))
        return nothing
    end
    if v isa AbstractVector{<:AbstractArray{<:Real}}
        total = _endpoint_count(v)
        total == n || throw(ArgumentError(
            "the model value `$name` has $total entries across $(length(v)) members, " *
            "but cell `$site` has $n effects"))
        if member_dims !== nothing
            length(v) == length(member_dims) &&
                all(((m, dims),) -> size(m) == dims || (m isa AbstractVector && length(m) == prod(dims)),
                    zip(v, member_dims)) ||
                throw(ArgumentError(
                    "the model value `$name` has member shapes $(size.(v)), " *
                    "which do not match cell `$site`'s member shapes $(collect(member_dims))"))
        end
        return nothing
    end
    throw(ArgumentError(
        "the model value `$name` has unsupported type $(typeof(v)) for cell `$site`; " *
        "expected a real number, a real array, or a vector of real arrays"))
end

_zero_endpoint(v::Real) = zero(v)
_zero_endpoint(v::AbstractArray{<:Real}) = zero(v)
function _zero_endpoint(v::AbstractVector{<:AbstractArray{<:Real}})
    isempty(v) && return similar(v)
    [zero(m) for m in v]
end

# Write a queried value over the effects of `block`, in column `k` of `dest`. A cell's prior location or log scale is the
# one column of a vector.
_spread_centre!(dest, block, k, v::Real, logged::Bool) =
    (dest[block, k] .= (logged ? log(v) : v))
function _spread_centre!(dest, block, k, v::AbstractArray{<:Real}, logged::Bool)
    for (i, j) in enumerate(block)
        dest[j, k] = logged ? log(v[i]) : v[i]
    end
    dest
end
function _spread_centre!(dest, block, k, v::AbstractVector{<:AbstractArray{<:Real}}, logged::Bool)
    pos = 0
    for entry in v, val in entry
        pos += 1
        dest[block[pos], k] = logged ? log(val) : val
    end
    pos == length(block) || throw(DimensionMismatch(
        "plate centre feature supplied $pos entries for $(length(block)) effects"))
    dest
end

# A cell's endpoint is written over its effects: a constant, or the queried value at that position.
_spread_endpoint!(dest, block, e::Float64, vals) = (dest[block] .= e; nothing)
_spread_endpoint!(dest, block, e::Int, vals) = _at_entry(_spread_entry!, (vals,), e, dest, block, 1, false)
_spread_entry!(v, dest, block, k, logged) = _spread_centre!(dest, block, k, v, logged)

# What is prepared over reusable storage takes only the vector type it was prepared for. `kept` holds the numbers of any
# other point, such as a column of a matrix.
_dense_point(kept, x::Vector{Float64}) = x
function _dense_point(kept, x)
    length(x) == length(kept) ||
        throw(DimensionMismatch("a point of $(length(x)) coordinates for a target of $(length(kept))"))
    copyto!(kept, x)
end

struct PreparedQueryPrior <: Function
    query::Any
    single::Bool
    blocks::Vector{UnitRange{Int}}
    locations::Vector{Endpoint}
    log_scales::Vector{Endpoint}
    noise::Vector{Endpoint}                 # one entry
    lambda::Vector{Float64}
    point::Vector{Float64}
end
function (p::PreparedQueryPrior)(mu, ls, x)::Float64
    Base.invokelatest(_query_prior!, mu, ls, p.lambda, _dense_point(p.point, x), p.blocks, p.locations, p.log_scales,
                      p.noise, p.query, Val(p.single))
    p.lambda[1]
end

# As for the centre values, consume the query's borrowed values in the same call.
function _query_prior!(mu, ls, lambda, x, blocks, locations, log_scales, noise, query, single::Val)
    vals = _query_entries(query, x, single)
    for (b, block) in enumerate(blocks)
        _spread_endpoint!(mu, block, locations[b], vals)
        _spread_endpoint!(ls, block, log_scales[b], vals)
    end
    _spread_endpoint!(lambda, 1:1, noise[1], vals)
    nothing
end

# `prepared`, `buffers` and `exemplar` as in `PreparedCentrePullback`.
mutable struct PreparedQueryPullback <: Function
    state::TargetPreparation
    prepared::Any
    exemplar::Any
    buffers::Any
    prior::PreparedQueryPrior
    clambda::Vector{Float64}
    gradient::Vector{Float64}
end
function (p::PreparedQueryPullback)(out, x, cmu, cls, clambda)
    ensure_prepared!(p.state)
    _query_pullback!(p, out, x, cmu, cls, clambda)
end
function _query_pullback!(p::PreparedQueryPullback, out, x, cmu, cls, clambda)
    q = p.prior
    p.clambda[1] = clambda
    dense = out isa Vector{Float64} ? out : p.gradient
    Base.invokelatest(_query_pullback!, dense, _dense_point(q.point, x), cmu, cls, p.clambda, q.blocks, q.locations,
                      q.log_scales, q.noise, p.prepared, p.buffers, p.exemplar, Val(q.single))
    dense === out || (out .= dense)
    nothing
end
function _query_pullback!(out, x, cmu, cls, clambda, blocks, locations, log_scales, noise, prepared, buffers, exemplar,
                          single::Val)
    _map_entries(_clear_centre!, buffers)
    _gather_endpoint!(buffers, clambda, 1:1, noise[1], exemplar)
    for (b, block) in enumerate(blocks)
        _gather_endpoint!(buffers, cmu, block, locations[b], exemplar)
        _gather_endpoint!(buffers, cls, block, log_scales[b], exemplar)
    end
    ReactiveKernels.ad_value_and_pullback!(prepared, out, _query_seed(buffers, single), x)
    nothing
end
_gather_endpoint!(buffers, c, block, e::Float64, vals) = nothing
_gather_endpoint!(buffers, c, block, e::Int, vals) =
    _at_entry(_gather_entry!, (buffers, vals), e, c, block, 1, false)
_gather_entry!(dest, v, c, block, k, logged) = _gather_centre!(dest, c, block, k, v, logged)

# The output column, index in the query and whether to take its logarithm.
const CentreSlot = Tuple{Int,Int,Bool}

# Explicit candidates follow the same structural checks as declared features.
function cell_centre_candidates(site, cell)
    coupled = cell_coupled(site, cell)
    candidates = get(cell, :centre_candidates, coupled ? :model : :none)
    if candidates === :model
        coupled || throw(ArgumentError("cell $site: `centre_candidates` requires `coupled = true`"))
        return :model
    end
    candidates === :none && return ()
    candidates isa Tuple && all(x -> x isa Symbol, candidates) || throw(ArgumentError(
        "cell $site: `centre_candidates` is `:model`, `:none` or a tuple of model value names; got $(repr(candidates))"))
    allunique(candidates) || throw(ArgumentError("cell $site: repeated centre candidate"))
    isempty(candidates) || cell_coupled(site, cell) || throw(ArgumentError(
        "cell $site: `centre_candidates` requires `coupled = true`"))
    declared = cell_centre_features(site, cell)
    for c in candidates
        c in declared && throw(ArgumentError("cell $site: `$c` is both a centre feature and a centre candidate"))
    end
    candidates
end

# A centre column is a number or a real vector with one entry per effect of the cell.
centre_value_fits(v, n) = v isa Real || (v isa AbstractVector{<:Real} && length(v) == n)

# The chart may split a prior site into columns. A ragged plate packs each
# matrix in column-major order before the next member, so one column can own
# several disjoint runs. Use this same map in the closed runtime-data kernels.
ReactiveKernels.@traceable function centre_column_positions(offset, rows, width, column)
    positions = fill(0, sum(rows))
    j = 0
    base = offset
    for m in 1:length(rows)
        n = rows[m]
        for r in 1:n
            j = j + 1
            positions[j] = base + (column - 1) * n + r
        end
        base = base + n * width
    end
    positions
end

const CentreBlock = Union{UnitRange{Int},Vector{Int}}

# Read shapes from the bound layout, including on a new online binding.
# The packed length alone cannot distinguish a different column count.
function centre_column_rows(layout, metadata, site, width, plate)
    path = get(layout.name_paths, site, (site,))
    param = get(metadata, path, nothing)
    param === nothing && throw(ArgumentError("cell $site: missing matrix parameter"))
    plate == (param.element_shapes !== nothing) || throw(ArgumentError(
        "cell $site: expected $(plate ? "a plate of matrices" : "one matrix")"))
    shapes = plate ? param.element_shapes : (param.shape,)
    all(d -> length(d) == 2 && d[2] == width, shapes) || throw(ArgumentError(
        "cell $site: expected matrices with $width columns, got $(collect(shapes))"))
    rows = Int[first(d) for d in shapes]
    sum(rows) * width == param.ncoordinates || throw(ArgumentError(
        "cell $site: `columns` requires one packed coordinate per matrix entry"))
    rows
end

centre_metadata(layout) = Dict(m.path => m for m in ReactiveKernelsPPL.parameter_metadata(layout))

function centre_groups(built, cells, site_blocks, effects)
    groups = NamedTuple[]
    metadata = nothing
    for (i, ((site, cell), block)) in enumerate(zip(pairs(cells), site_blocks))
        if !haskey(cell, :columns)
            push!(groups, (; site, cell, block, index = i, column = 0, width = 1, port = nothing, dims = nothing))
            continue
        end
        columns = cell.columns
        columns isa Tuple && !isempty(columns) || throw(ArgumentError(
            "cell $site: `columns` needs a tuple with one named tuple per matrix column"))
        isempty(cell_centre_features(site, cell)) || throw(ArgumentError(
            "cell $site: declare `centre_features` either for the site or in `columns`"))
        width = length(columns)
        port = _cell_member_port(built, effects[block])
        metadata === nothing && (metadata = centre_metadata(built.layout))
        rows = centre_column_rows(built.layout, metadata, site, width, port !== nothing)
        dims = port === nothing ? nothing : [(n,) for n in rows]
        sum(rows) * width == length(block) || throw(ArgumentError(
            "cell $site: `columns` requires one packed coordinate per matrix entry"))
        common = Base.structdiff(cell, (; columns))
        for (column, spec) in enumerate(columns)
            spec isa NamedTuple && all(==(:centre_features), keys(spec)) || throw(ArgumentError(
                "cell $site column $column: expected (;) or a named tuple with `centre_features`"))
            positions = centre_column_positions(first(block) - 1, rows, width, column)
            push!(groups, (; site = Symbol(site, "[:,", column, "]"), cell = merge(common, spec),
                            block = positions, index = i, column, width, port, dims))
        end
    end
    groups
end

# A single layout for the native target and the closed model. Query an
# authored value once, even if several cells or its logarithm also use it.
# The automatic pool keeps only values that evaluate to a number or to a real
# vector of the cell's length. `authored_values` gives a value that is not an
# array, such as a tuple of arrays, the shape `()` of a number, so the pool
# checks what each value evaluates to. A value that fits no centre column is
# left out, and the layout is built again without it. Named features and
# candidates that do not fit are refused.
function centre_layout(built, plan, cells, blocks, effects)
    u0 = zeros(built.layout.total)
    groups = centre_groups(built, cells, blocks, effects)
    requested = [cell_centre_candidates(g.site, g.cell) for g in groups]
    available = :model in requested ? ReactiveKernelsPPL.authored_values(built, plan) : ()
    while true
        result, unfit = centre_layout(built, plan, groups, effects, requested, available, u0)
        isempty(unfit) && return result
        available = filter(v -> !(v.name in unfit), available)
    end
end

function centre_layout(built, plan, groups, effects, requested, available, u0)
    blocks = CentreBlock[g.block for g in groups]
    sites = Symbol[g.site for g in groups]
    lengths = length.(blocks)
    R = ReactiveKernelsPPL
    features = [cell_centre_features(g.site, g.cell) for g in groups]
    owners = Dict(effects[j] => c for (c, block) in enumerate(blocks) for j in block)
    explicit = [req === :model ? fs : (fs..., req...) for (fs, req) in zip(features, requested)]
    # A query may serve several columns. Reuse its structural footprint,
    # leaving each group its own list for automatic dependencies below.
    dependencies = Dict{Tuple,Union{Symbol,Vector{Int}}}()
    reads = map(explicit) do fs
        deps = get!(dependencies, fs) do
            centre_feature_reads(built, plan, fs, owners, u0)
        end
        deps === :whole ? :whole : copy(deps)
    end
    # Only uncoupled cells without declared features are guaranteed to have no
    # incoming dependencies. A value reading just these effects may establish an
    # earlier level without breaking an explicit order or choosing an arbitrary
    # order among peers.
    rooted = [!cell_coupled(g.site, g.cell) && isempty(fs) for (g, fs) in zip(groups, features)]
    roots = Dict{Tuple,BitSet}()
    for v in available
        v.reads === :whole && continue
        deps = BitSet(owners[i] for i in v.reads if haskey(owners, i))
        if !isempty(deps) && all(i -> rooted[i], deps)
            union!(get!(BitSet, roots, v.shape), deps)
        end
    end
    for (c, req) in enumerate(requested)
        req === :model && reads[c] !== :whole || continue
        for shape in ((), (lengths[c],))
            haskey(roots, shape) && union!(reads[c], roots[shape])
        end
    end
    levels = centre_levels(sites, explicit, reads)
    last_read = [v.reads === :whole ? typemax(Int) :
                 maximum((levels[owners[i]] for i in v.reads if haskey(owners, i)); init = 0) for v in available]
    counts = Float64[length(fs) for fs in features]
    declared = maximum(length, features; init = 0)
    pool = Symbol[]
    positions = Dict{Tuple{Symbol,Bool},Int}()
    wanted = Symbol[]
    queried = Dict{Symbol,Int}()
    function query(name)
        get!(queried, name) do
            push!(wanted, name)
            length(wanted)
        end
    end
    function slot(name, logged)
        get!(positions, (name, logged)) do
            push!(pool, logged ? Symbol("log(", name, ")") : name)
            declared + length(pool)
        end
    end
    slots = Vector{CentreSlot}[]
    cell_of = zeros(length(effects))
    for (c, (fs, req, n, level)) in enumerate(zip(features, requested, lengths, levels))
        sl = CentreSlot[(k, query(f), false) for (k, f) in enumerate(fs)]
        if req === :model
            fixed = Set(fs)
            for (v, depth) in zip(available, last_read)
                depth < level && v.shape in ((), (n,)) || continue
                at = query(v.name)
                v.name in fixed || push!(sl, (slot(v.name, false), at, false))
                v.positive && push!(sl, (slot(v.name, true), at, true))
            end
        else
            for name in req
                push!(sl, (slot(name, false), query(name), false))
            end
        end
        push!(slots, sl)
        length(sl) > length(fs) && (cell_of[blocks[c]] .= c)
    end
    allunique(pool) || throw(ArgumentError("an authored name conflicts with a generated log candidate"))
    width = declared + length(pool)
    layout = (; width, declared, maximum = maximum(length, slots; init = 0), candidates = Tuple(pool),
              cells = cell_of, sites = Tuple(sites), counts, levels)
    unfit = Set{Symbol}()
    if width == 0
        return (; layout, groups, blocks, slots, wanted, u0, query = nothing, exemplar = ()), unfit
    end
    q = R.prepare_query(built, plan, Tuple(wanted))
    exemplar = _query_values(q, length(wanted) == 1, u0)
    for (c, (fs, req, n, sl)) in enumerate(zip(features, requested, lengths, slots))
        member_dims = groups[c].dims
        dims_loaded = groups[c].column != 0
        for (k, at, _) in sl
            v = exemplar[at]
            # Slots after a cell's declared features hold the values its automatic pool chose.
            if req === :model && k > length(fs)
                centre_value_fits(v, n) && continue
                push!(unfit, wanted[at])
                continue
            end
            if v isa AbstractVector{<:AbstractArray{<:Real}} && !dims_loaded
                member_dims = _cell_member_dims(built, plan, effects[blocks[c]], u0)
                dims_loaded = true
            end
            _validate_cell_endpoint(v, wanted[at], sites[c], n, member_dims)
        end
    end
    (; layout, groups, blocks, slots, wanted, u0, query = q, exemplar), unfit
end

struct PreparedCentreValues <: Function
    query::Any
    single::Bool
    blocks::Vector{CentreBlock}
    slots::Vector{Vector{CentreSlot}}
end
function (p::PreparedCentreValues)(out, x)
    Base.invokelatest(_centre_values!, out, x, p.blocks, p.slots, p.query, Val(p.single))
end

# Consume the query's borrowed values in the same call, before any reuse.
function _centre_values!(out, x, blocks, slots, query, single::Val)
    fill!(out, 0.0)
    vals = _query_entries(query, x, single)
    for (block, sl) in zip(blocks, slots), (k, at, logged) in sl
        _at_entry(_spread_entry!, (vals,), at, out, block, k, logged)
    end
    nothing
end

# One buffer per queried value, shared by all columns using that value.
# Clear it once per pullback and accumulate from packed positions directly.
_centre_buffer(v::Real) = Ref(zero(v))
_centre_buffer(v) = _zero_endpoint(v)
_clear_centre!(v::Ref) = (v[] = zero(v[]))
_clear_centre!(v::AbstractArray{<:Real}) = fill!(v, 0)
_clear_centre!(v::AbstractVector{<:AbstractArray}) = foreach(_clear_centre!, v)
_centre_seed(v::Ref) = v[]
_centre_seed(v) = v
_query_seed(buffers, ::Val{true}) = _centre_seed(only(buffers))
_query_seed(buffers, ::Val{false}) = _map_entries(_centre_seed, buffers)

_block_sum(c::AbstractVector, block, k) = sum(view(c, block))
function _block_sum(c, block, k)
    s = zero(eltype(c))
    for j in block
        s += c[j, k]
    end
    s
end
function _gather_centre!(dest::Ref, c, block, k, v, logged)
    s = _block_sum(c, block, k)
    dest[] += logged ? s / v : s
end

function _gather_centre!(dest::AbstractArray{<:Real}, c, block, k, v, logged)
    for (i, j) in enumerate(block)
        dest[i] += logged ? c[j, k] / v[i] : c[j, k]
    end
end

function _gather_centre!(dest::AbstractVector{<:AbstractArray}, c, block, k, v, logged)
    pos = 0
    for m in eachindex(dest)
        for i in eachindex(dest[m])
            pos += 1
            g = c[block[pos], k]
            dest[m][i] += logged ? g / v[m][i] : g
        end
    end
end

# An integer model value, such as a count, has no derivative in the coordinates.
# Its seed stays the zero the pullback was prepared with, whatever the chart's
# cotangent: a fractional weight, or the NaN of a row without a finite draw
# (such as an empty window row), would not fit in it.
_gather_centre!(::Ref{<:Integer}, c, block, k, v, logged) = nothing
_gather_centre!(::AbstractArray{<:Integer}, c, block, k, v, logged) = nothing
_gather_centre!(::AbstractVector{<:AbstractArray{<:Integer}}, c, block, k, v, logged) = nothing

function _centre_seeds!(buffers, blocks, slots, single::Val, c, vals)
    _map_entries(_clear_centre!, buffers)
    for (block, sl) in zip(blocks, slots), (k, at, logged) in sl
        _at_entry(_gather_entry!, (buffers, vals), at, c, block, k, logged)
    end
    _query_seed(buffers, single)
end

mutable struct PreparedCentrePullback <: Function
    state::TargetPreparation
    prepared::Any
    exemplar::Any
    buffers::Any
    values!::PreparedCentreValues
    logs::Bool
end
(p::PreparedCentrePullback)(out, x, c) = _centre_pullback!(p, out, x, c, p.values!, p.logs)
function _centre_pullback!(p::PreparedCentrePullback, out, x, c, v::PreparedCentreValues, logs::Bool)
    ensure_prepared!(p.state)
    Base.invokelatest(_centre_pullback!, out, x, c, v.blocks, v.slots, p.prepared, p.buffers,
                      logs ? v.query : nothing, p.exemplar, Val(v.single))
end

function _centre_pullback!(out, x, c, blocks, slots, prepared, buffers, query, exemplar,
                           single::Val)
    vals = query === nothing ? exemplar : _query_entries(query, x, single)
    seed = _centre_seeds!(buffers, blocks, slots, single, c, vals)
    ReactiveKernels.ad_value_and_pullback!(prepared, out, seed, x)
    nothing
end

function target_centres(plan, state)
    (; layout, blocks, slots, wanted, u0, query, exemplar) = plan
    layout.width == 0 && return nothing
    single = length(wanted) == 1
    buffered = Base.invokelatest(ReactiveKernels.prepare_nonallocating, query, u0)
    values! = PreparedCentreValues(buffered, single, blocks, slots)
    buffers = _map_entries(_centre_buffer, exemplar)
    pullback! = PreparedCentrePullback(state, nothing, exemplar, buffers, values!, any(sl -> any(last, sl), slots))
    # Keep the number of cells and candidate names out of the native Target type.
    (; layout..., candidates = collect(Symbol, layout.candidates), sites = collect(Symbol, layout.sites),
       levels = centre_level_positions(layout.levels, blocks), wanted, values!, pullback!)
end

function prepare_centres!(p::PreparedCentrePullback, u0, backend, progress)
    buffered = p.values!.query
    seed = _query_seed(p.buffers, Val(p.values!.single))
    p.prepared = Base.invokelatest(ReactiveKernels.prepare_ad_pullback, buffered, backend, seed, u0;
                                  active = :unconstrained, progress)
end

# Ordered source names, transforms and assignments matter even at identical width.
function centre_identity(@nospecialize(t::Target))
    c = t.centres
    c === nothing && return nothing
    (; sites = centre_sites(t), names = centre_candidate_names(t), declared = centre_declared(t),
       counts = centre_counts(t), cells = centre_cells(t), levels = get(c, :levels, nothing),
       sources = get(c, :wanted, nothing),
       mapping = hasproperty(c, :wanted) ? (c.values!.blocks, c.values!.slots) : nothing)
end

function _check_prior_reads(query, u0, effects, names)
    fp = ReactiveKernels.partition_footprint(query, u0).unconstrained
    if fp !== :whole
        effect_set = Set(effects)
        reads = [names[i] for i in fp if i in effect_set]
        isempty(reads) || throw(ArgumentError(
            "a cell's location or log scale, or the noise scale, reads an effect ($(join(first(reads, 3), ", "))); " *
            "effects whose prior depends on other effects are not supported"))
    end
end

function Target(built, plan; cells::Union{Nothing,NamedTuple}, noise_log_scale::Union{Nothing,Symbol} = nothing,
                backend = AutoEnzyme(; mode = Enzyme.Reverse), prepare::Bool = false, progress = nothing)
    t = analysed_target(target_analysis(built, plan, something(cells, (;)), noise_log_scale), built, plan, backend)
    prepare && prepare_target!(t, progress)
    t
end

# What the targets and the closed model record (`online_rkppl_model`) of one model share: the coordinates, the cells'
# effects and endpoints, and the centre layout, all validated once. It also keeps the queries the validation prepared,
# which the first target uses, and the values they gave (`exemplar`, one per `wanted`).
function target_analysis(built, plan, cells::NamedTuple, noise_log_scale)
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
        target_val = Float64(cell.target)
        (target_val == 0.0 || target_val == 1.0) || throw(ArgumentError(
            "cell $site: `target` is 1.0 (the model writes the effect centered) or 0.0 (noncentered); got $(cell.target)"))
        is_coupled = cell_coupled(site, cell)
        owned = collect(Int, R.factor_coordinates(R.select_factors(catalogue; kind = :prior, site)))
        isempty(owned) && throw(ArgumentError("cell $site: the model has no prior statement for a parameter of that name"))
        push!(blocks, length(effects) .+ (1:length(owned)))
        append!(effects, owned)
        append!(form, fill(target_val, length(owned)))
        append!(coupled, fill(is_coupled, length(owned)))
        push!(locations, port(cell.location))
        push!(log_scales, port(cell.log_scale))
    end
    allunique(effects) && all(in(1:d), effects) ||
        throw(ArgumentError("the effects' positions must be distinct and lie in 1:$d"))
    noise = noise_log_scale === nothing ? nothing : port(noise_log_scale)
    J = length(effects)
    u0 = zeros(d)

    # Validate queried endpoints and structural effect reads before any gradient compilation.
    selection = Tuple(wanted)               # a selection of one name gives its value, not a tuple of one
    single = length(wanted) == 1
    query = nothing
    exemplar = ()
    if !isempty(wanted)
        query = R.prepare_query(built, plan, selection)
        exemplar = _query_values(query, single, u0)
        for (site, block, location, log_scale) in zip(keys(cells), blocks, locations, log_scales)
            member_dims = nothing
            dims_loaded = false
            for e in (location, log_scale)
                e isa Int || continue
                v = exemplar[e]
                if v isa AbstractVector{<:AbstractArray{<:Real}} && !dims_loaded
                    member_dims = _cell_member_dims(built, plan, effects[block], u0)
                    dims_loaded = true
                end
                _validate_cell_endpoint(v, wanted[e], site, length(block), member_dims)
            end
        end
        if noise !== nothing && !(exemplar[noise] isa Real)
            nv = exemplar[noise]
            desc = nv isa AbstractArray{<:Real} ? "has $(length(nv)) entries" :
                   nv isa AbstractVector{<:AbstractArray{<:Real}} ?
                       "has $(_endpoint_count(nv)) entries across $(length(nv)) members" :
                   "has type $(typeof(nv))"
            throw(ArgumentError("`noise_log_scale` must name a scalar model value; `$noise_log_scale` $desc"))
        end
        _check_prior_reads(query, u0, effects, names)
    end
    centre = centre_layout(built, plan, cells, blocks, effects)
    (; names, effects, form, coupled, blocks, locations, log_scales, wanted, selection, single, noise, u0, query,
       exemplar, centre)
end

# A target from the shared analysis `a`. The first target uses the queries the analysis prepared. A replicate
# (`fresh = true`) prepares queries of its own, since prepared queries keep work space, and evaluates its own exemplars,
# but repeats none of the analysis: listing the model's values and laying out the centre candidates can take far
# longer than preparing a query.
function analysed_target(a, built, plan, backend; fresh::Bool = false)
    R = ReactiveKernelsPPL
    (; names, effects, form, coupled, blocks, locations, log_scales, wanted, selection, single, noise) = a
    query, exemplar, centre = a.query, a.exemplar, a.centre
    # A preparation may keep its exemplar point: each target has its own.
    u0 = fresh ? copy(a.u0) : a.u0
    d, J = length(u0), length(effects)
    if fresh && query !== nothing
        query = R.prepare_query(built, plan, selection)
        exemplar = _query_values(query, single, u0)
    end
    if fresh && centre.query !== nothing
        q, c0 = R.prepare_query(built, plan, Tuple(centre.wanted)), copy(centre.u0)
        centre = merge(centre, (; query = q, u0 = c0, exemplar = _query_values(q, length(centre.wanted) == 1, c0)))
    end
    state = TargetPreparation(nothing)
    centres = target_centres(centre, state)
    replicate = () -> prepare_target!(analysed_target(a, built, plan, backend; fresh = true))
    density = PreparedSamplerDensity(nothing, state, zeros(1))
    if isempty(wanted)
        prior = ConstantPrior(blocks, locations, log_scales)
        pullback = ZeroPullback()
    else
        buffered = Base.invokelatest(ReactiveKernels.prepare_nonallocating, query, u0)
        prior = PreparedQueryPrior(buffered, single, blocks, locations, log_scales, Endpoint[something(noise, 0.0)],
                                   zeros(1), zeros(d))
        pullback = PreparedQueryPullback(state, nothing, exemplar, _map_entries(_centre_buffer, exemplar), prior,
                                         zeros(1), zeros(d))
    end
    t = Target(names, effects, form, density, prior, pullback; replicate, coupled, centres)
    state.build = function (node)
        centres === nothing || prepare_centres!(centres.pullback!, u0, backend, node)
        density.sampler = R.prepare_sampler(built, plan, u0; backend, warm = true, progress = node)
        if !isempty(wanted)
            # Keep the derivative itself, over storage its calls reuse: called through the `QueryAD` that holds it, it
            # would allocate what it returns.
            function reusing(query, args...; keywords...)
                buffered = ReactiveKernels.prepare_nonallocating(query, u0)
                pullback.prepared = Base.invokelatest(ReactiveKernels.prepare_ad_pullback, buffered, args...; keywords...)
            end
            R.prepare_query_ad(reusing, built, plan, selection, backend, _query_seed(pullback.buffers, Val(single)), u0;
                               progress = node)
            # Check opaque prior reads before making the prepared target available.
            probe = zeros(d)
            _query_pullback!(pullback, probe, u0, ones(J), ones(J), 1.0)
            reads = [names[i] for i in effects if probe[i] != 0]
            isempty(reads) || throw(ArgumentError(
                "a cell's location or log scale, or the noise scale, reads an effect ($(join(first(reads, 3), ", "))); " *
                "effects whose prior depends on other effects are not supported"))
        end
    end
    t
end
