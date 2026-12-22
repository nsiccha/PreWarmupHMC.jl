# One NUTS transition for the warm-up that learns its chart (`PreWarmupHMC.online_warmup`): ReactiveKernelMethods'
# reactive NUTS (DynamicHMC's stopping rule, unit diagonal metric), run natively, on the sampler's density in the
# chart's frame. The chart enters as the control, a vector of fixed length, so a new chart compiles nothing.

using PreWarmupHMC: OnlineTransition, online_control_length, frame_value_and_gradient, ChartFamily, EffectChartFamily

# Non-parametric native frame callables and oracles: keep model and chart-family types out of NUTS and step-size
# search workspaces, and drive gradient sites through `ReactiveKernelMethods.bind_julia_oracle`.
_effect_frame_call(t, control, r) = frame_value_and_gradient(t, control, r)

struct NativeEffectFrame <: Function
    target::Any
end
(f::NativeEffectFrame)(control, r) = _effect_frame_call(f.target, control, r)

struct NativeFrameFunction <: Function
    call::Any
end
function (f::NativeFrameFunction)(control, r)::Tuple{Float64,Vector{Float64},Vector{Float64},Float64,Vector{Float64}}
    v = f.call(control, r)
    (Float64(v[1]), v[2], v[3], Float64(v[4]), v[5])
end

struct NativeJointTarget <: Function
    frame::NativeFrameFunction
end
(j::NativeJointTarget)(q, control)::Tuple{Float64,Vector{Float64}} = j.frame(control, q)[1:2]

# The gradient site's callable (`bind_julia_oracle`): the frame density's value, its gradient written into `gradient`.
# The few chart's frame writes it there itself and keeps nothing else (`few_frame_gradient!`, few_family.jl); another
# frame hands back its outputs, and the gradient is copied from them.
struct NativeFrameOracle <: Function
    frame::Any
end
function (o::NativeFrameOracle)(gradient, q, ctrl)::Float64
    call = o.frame isa NativeFrameFunction ? o.frame.call : o.frame
    call isa FewFrameState && return few_frame_gradient!(call, gradient, q, ctrl)
    v = o.frame(ctrl, q)
    gradient .= v[2]
    Float64(v[1])
end

# The control to run a native method with that evaluates `frame` in one chart until it returns: a step-size search, a
# segment, a leapfrog step. The few chart's frame (few_family.jl) checks the numbers of `control` once, here, and gives its
# own vector of them, whose chart its gradients then take without reading a number of it. Any other frame, and a control
# without a chart, gets `control`'s numbers in `scratch`. The result is for that one call: the frame's next chart
# overwrites it. `control` may be a view, and may change after the call. `scratch` has the length the method takes.
bound_control(frame, control::AbstractVector, scratch::Vector{Float64}) = copyto!(scratch, sized_control(control, scratch))
sized_control(control, scratch) = length(control) == length(scratch) ? control : throw(DimensionMismatch(
    "this method runs on a chart control of $(length(scratch)) numbers and was handed $(length(control))"))
bound_control(f::NativeFrameFunction, control::AbstractVector, scratch::Vector{Float64}) =
    bound_control(f.call, control, scratch)::Vector{Float64}

# The one chart a frame keeps unpacked, as `(; control, version)`: its own vector of the chart's numbers and a count that
# grows with each new chart. `nothing` for a frame that keeps none.
chart_cache(frame) = nothing
chart_cache(f::NativeFrameFunction) = chart_cache(f.call)

# The chains' charts as the entries' leapfrog steps take them: chain c's is column c of `pinned`. A step is one gradient, so
# checking its column at each step would read the whole chart for each gradient. While a native entry runs (`owned`,
# `owning_charts`), only that call writes `pinned`: it pins a column when it starts the chain's trajectory
# (`ROUTINE_BEGIN`), under a number the chain has not had in the call, and leaves it alone until the next. There a column
# is checked at its trajectory's first step, and again only when the frame has taken another chart since. `trajectory` and
# `version` hold each chain's trajectory and `cache`'s version at its last check (version 0: none). Any other call may have
# changed numbers, under the same trajectory too, and has its column checked to the last number.
mutable struct PinnedCharts
    frame::Any
    cache::Any
    scratch::Vector{Float64}
    owned::Bool
    trajectory::Vector{Int}
    version::Vector{Int}
end
PinnedCharts(frame, L::Integer) = PinnedCharts(frame, chart_cache(frame), zeros(L), false, Int[], Int[])

pinned_control!(h::PinnedCharts, pinned, c::Int, trajectory::Int)::Vector{Float64} =
    h.owned ? owned_control!(h, h.cache, pinned, c, trajectory) : bound_control(h.frame, view(pinned, :, c), h.scratch)
owned_control!(h::PinnedCharts, ::Nothing, pinned, c, trajectory) = bound_control(h.frame, view(pinned, :, c), h.scratch)
function owned_control!(h::PinnedCharts, cache, pinned, c, trajectory)
    if length(h.version) != size(pinned, 2)
        resize!(h.trajectory, size(pinned, 2))
        fill!(resize!(h.version, size(pinned, 2)), 0)
    end
    h.version[c] != 0 && h.version[c] == cache.version && h.trajectory[c] == trajectory && return cache.control
    control = bound_control(h.frame, view(pinned, :, c), h.scratch)
    h.trajectory[c] = trajectory
    h.version[c] = control === cache.control ? cache.version : 0
    control
end

# The entries' leapfrog step in the chains' charts (`advance_frame`, `LEAF_ARGUMENTS`).
struct PinnedLeaf{F} <: Function
    leaf::F
    charts::PinnedCharts
end
function (l::PinnedLeaf)(tree, v, column, r, f, g, step, inverse_mass, U, S, pinned, chain, trajectory, effects, shared,
                         form, data, D, threshold)
    l.leaf(tree, v, column, r, f, g, step, inverse_mass, U, S,
           pinned_control!(l.charts, pinned, Int(chain), Int(trajectory)), D, threshold)
end

# `run()`, a native entry's call whose leapfrog steps are `leaf`'s and that alone holds the pinned charts until it returns
# (`PinnedCharts`). The next call starts with nothing checked: its record may hold other numbers.
owning_charts(run, leaf) = run()
function owning_charts(run, leaf::PinnedLeaf)
    h = leaf.charts
    was_owned = h.owned
    fill!(h.version, 0)
    h.owned = true
    try
        run()
    finally
        h.owned = was_owned
        fill!(h.version, 0)
    end
end

"""
    ReactiveOnlineNUTS(t; max_depth = 10, rule = :dynamichmc)

The reactive NUTS of ReactiveKernelMethods on the warm-up's frame density for `t`, prepared natively. Called as
`nuts(r, f, g, step, control, key)` (see `PreWarmupHMC.OnlineTransition`): a transition reuses the log density and
gradient it is handed and evaluates the target once per leapfrog step.
"""
struct ReactiveOnlineNUTS <: OnlineTransition
    target::Any
    native::Any
    oracle::Any
    prototypes::NamedTuple
    outputs::Tuple
    inputs::Tuple
    buffers::Vector{Any}            # two sets of output buffers, used in turn
    turn::Base.RefValue{Int}
    max_depth::Int
end

# A frame density `frame(control, r) -> (f, g, ...)` (`online_frame_function`) as a black-box target
# `(position, control) -> (logdensity, gradient)`, its control a chart's control vector, run natively on Julia
# functions. For a `Target`: the effects chart's frame density (`frame_value_and_gradient`, `online_control`).
function online_joint_target(frame)
    wrapped = frame isa NativeFrameFunction ? frame : NativeFrameFunction(frame)
    BlackBoxKernel(:eval; native = NativeBinding(NativeJointTarget(wrapped)),
                   jax = JAXBinding("prewarmuphmc_online", "frame_value_and_gradient"))
end
online_joint_target(@nospecialize(t::Target)) = online_joint_target(NativeFrameFunction(NativeEffectFrame(t)))

function PreWarmupHMC.reactive_online_nuts(@nospecialize(t::Target); max_depth::Integer = 10, rule::Symbol = :dynamichmc)
    d = dimension(t)
    frame = NativeFrameFunction(NativeEffectFrame(t))
    method = reactive_nuts_method(; value_and_gradient = online_joint_target(frame), rule)
    q = zeros(d)
    control = zeros(online_control_length(t))
    prototypes = reactive_nuts_prototypes(method; position = q, logdensity = 0.0, gradient = copy(q),
                                          inverse_mass = ones(d), step_size = 0.1, max_depth, key = UInt64(1), control)
    inputs, outputs = nuts_inputs(method), nuts_outputs(method)
    program = resolve_method(method; valid = inputs, outputs)
    native = prepare_julia(program, prototypes; gradient = :eval)
    oracle = bind_julia_oracle(native, NativeFrameOracle(frame))
    buffer() = map(name -> (x = prototypes[name]; x isa AbstractArray ? similar(x) : nothing), outputs)
    ReactiveOnlineNUTS(t, native, oracle, NamedTuple{inputs}(prototypes), outputs, inputs, Any[buffer(), buffer()], Ref(0),
                       Int(max_depth))
end

function (n::ReactiveOnlineNUTS)(r, f, g, step, control, key)
    args = merge(n.prototypes, (; key = UInt64(key), position = r, logdensity = f, gradient = g, step_size = Float64(step),
                                  control, max_depth = n.max_depth))
    n.turn[] = n.turn[] == 1 ? 2 : 1
    dest = n.buffers[n.turn[]]
    res = NamedTuple{n.outputs}(transition!(n.native, dest, n.oracle; inputs = Tuple(NamedTuple{n.inputs}(args))))
    (copy(res.position), Float64(res.logdensity), copy(res.gradient), Float64(res.acceptance_rate), Int(res.n_states),
     Bool(res.diverged))
end

"""
    SegmentOnlineNUTS

ReactiveKernelMethods' NUTS segment on the warm-up's frame density for a `Target` and a chart family (its
`online_frame_function`, the control a vector of `control_length` numbers), prepared natively, run one transition at a
time with the step size fixed (`adapting = false`). Called as `nuts(r, f, g, step, control, key)` with
`key = (seed, number)`: the transition reads `nuts_variates(seed, number, 1, d, max_depth)`. `run(...)` runs `n`
transitions at once from `first`, which is the same as `n` calls (the segment continues exactly).
`segment_advance(...)` takes one leapfrog step of a transition, the form the warm-up's entries run (`advance_bindings`,
online_tree.jl).
"""
struct SegmentOnlineNUTS <: OnlineTransition
    target::Any
    frame::Any              # (control, r) -> (f, g, x, lp, gx)
    control_length::Int
    rule::Symbol
    method::Any
    program::Any
    max_depth::Int
    # per (number of transitions, metric rank): the prototypes, the method prepared natively, and its bound oracle (a
    # prepared method takes inputs of its prototypes' sizes)
    prepared::Dict{Tuple{Int,Int},Any}
    # per metric rank: the one-leapfrog-step NUTS (`nuts_advance_method`) prepared natively with its bound oracle
    # (`advance_prepared`)
    advancing::Dict{Int,Any}
end

# The segment's trace: the outputs the transition reads (its state to continue from is the trace's last column).
const SEGMENT_TRACE = (:positions, :gradients, :logdensities, :acceptance_rates, :depths, :gradient_counts, :divergences)

# The adaptation state of a segment whose step size stays as it is handed.
const ONLINE_FIXED_STEP = merge(dual_averaging_state(1.0), (; adapting = false))

function PreWarmupHMC.segment_online_nuts(@nospecialize(t::Target); max_depth::Integer = 10, rule::Symbol = :dynamichmc,
                                          family::ChartFamily = PreWarmupHMC.default_family(t))
    frame = online_frame_function(t, family)
    method = nuts_segment_method(; value_and_gradient = online_joint_target(frame), rule, metric = :lowrank)
    program = resolve_method(method; valid = nuts_segment_inputs(method), outputs = SEGMENT_TRACE)
    SegmentOnlineNUTS(t, frame, length(online_default_control(t, family)), rule, method, program, Int(max_depth),
                      Dict{Tuple{Int,Int},Any}(), Dict{Int,Any}())
end

# The segment of `k` transitions with metrics of rank `rank`: its inputs' prototypes, the method prepared for them, and
# its bound oracle.
function segment_prepared(n::SegmentOnlineNUTS, k::Int, rank::Int)
    get!(n.prepared, (k, rank)) do
        d = dimension(n.target)
        prototypes = nuts_segment_prototypes(n.method; variates = nuts_variates(0, 1, k, d, n.max_depth),
                                             position = zeros(d), logdensity = 0.0, gradient = zeros(d), step_size = 0.1,
                                             inverse_mass = ones(d), metric_directions = zeros(d, rank),
                                             metric_variances = ones(rank), adaptation = ONLINE_FIXED_STEP,
                                             control = zeros(n.control_length), n_transitions = k,
                                             max_depth = n.max_depth, divergence_threshold = 1000.0)
        inputs = nuts_segment_inputs(n.method)
        native = prepare_julia(n.program, prototypes; gradient = :eval)
        oracle = bind_julia_oracle(native, NativeFrameOracle(n.frame))
        (; prototypes = NamedTuple{inputs}(map(q -> prototypes[q], inputs)), native, oracle)
    end
end

"""
    segment_run(nuts, r, f, g, step, control, seed, first, n; inverse_mass = ones(length(r))) -> NamedTuple

`n` transitions of one chain from `(r, f, g)` at step size `step`, reading the variates of numbers `first` to
`first + n - 1` of `seed`: the segment's trace, one column per transition (`SEGMENT_TRACE`).
"""
segment_run(n::SegmentOnlineNUTS, r, f, g, step, control, seed, first, count; inverse_mass = ones(length(r))) =
    segment_tapes(n, nuts_variates(seed, first, count, length(r), n.max_depth), r, f, g, step, control, count; inverse_mass)

"""
    segment_tapes(nuts, variates, r, f, g, step, control, n; inverse_mass, metric_directions, metric_variances)

[`segment_run`](@ref) on variates already drawn. The diagonal defaults to ones. The optional
directions in the scaled frame and their variances default to empty arrays.
"""
function segment_tapes(n::SegmentOnlineNUTS, variates, r, f, g, step, control, count;
                       inverse_mass::AbstractVector = ones(length(r)),
                       metric_directions::AbstractMatrix = zeros(length(r), 0),
                       metric_variances::AbstractVector = ones(size(metric_directions, 2)))
    d, k = length(r), Int(count)
    length(inverse_mass) == d || throw(DimensionMismatch(
        "the inverse metric has $(length(inverse_mass)) entries for $d coordinates"))
    rank = length(metric_variances)
    size(metric_directions) == (d, rank) || throw(DimensionMismatch(
        "expected $d rows and $rank columns of metric directions"))
    prepared = segment_prepared(n, k, rank)
    args = merge(prepared.prototypes, (; variates, position = collect(Float64, r),
                                  logdensity = Float64(f), gradient = collect(Float64, g), step_size = Float64(step),
                                  inverse_mass = collect(Float64, inverse_mass),
                                  metric_directions = convert(Matrix{Float64}, metric_directions),
                                  metric_variances = convert(Vector{Float64}, metric_variances),
                                  control = bound_control(n.frame, control, zeros(n.control_length)),
                                  n_transitions = k))
    out = (zeros(d, k), zeros(d, k), zeros(k), zeros(k), zeros(Int, k), zeros(Int, k), zeros(Bool, k))
    NamedTuple{SEGMENT_TRACE}(transition!(prepared.native, out, prepared.oracle; inputs = Tuple(args)))
end

# The one-leapfrog-step NUTS (ReactiveKernelMethods' `nuts_advance_method`, its native route for a target given as Julia
# functions) prepared for one metric rank. The entries call it once a chain and round, beside a gradient of a few
# microseconds, so every name and type is fixed here for the compiler: `I` the method's inputs in order, `O` its
# outputs, `S` the tree's slots among them. `oracle`: the frame density bound to the workspace (`bind_julia_oracle`), so
# the workspace's type is the same for every model and chart family. `buffers`: two sets of output buffers used in turn.
struct PreparedAdvance{I,O,S,P<:NamedTuple,W,R,B<:Tuple}
    prototypes::P
    native::W
    oracle::R
    buffers::NTuple{2,B}
    turn::Base.RefValue{Int}
end
PreparedAdvance{I,O,S}(prototypes::P, native::W, oracle::R, buffers::NTuple{2,B}) where {I,O,S,P<:NamedTuple,W,R,B<:Tuple} =
    PreparedAdvance{I,O,S,P,W,R,B}(prototypes, native, oracle, buffers, Ref(1))

function advance_prepared(n::SegmentOnlineNUTS, rank::Int)
    get!(n.advancing, rank) do
        d = dimension(n.target)
        method = nuts_advance_method(; value_and_gradient = online_joint_target(n.frame), rule = n.rule, metric = :lowrank)
        prototypes = nuts_advance_prototypes(method; variates = nuts_variates(0, 1, 1, d, n.max_depth),
                                             position = zeros(d), logdensity = 0.0, gradient = zeros(d), step_size = 0.1,
                                             inverse_mass = ones(d), metric_directions = zeros(d, rank),
                                             metric_variances = ones(rank), control = zeros(n.control_length),
                                             max_depth = n.max_depth, divergence_threshold = 1000.0)
        inputs, outputs = nuts_advance_inputs(method), nuts_advance_outputs(method)
        slots = keys(nuts_advance_state(zeros(d), n.max_depth; rule = n.rule))
        native = prepare_julia(resolve_method(method; valid = inputs, outputs), prototypes; gradient = :eval)
        oracle = bind_julia_oracle(native, NativeFrameOracle(n.frame))
        buffer() = map(name -> (x = prototypes[name]; x isa AbstractArray ? similar(x) : nothing), outputs)
        PreparedAdvance{inputs,outputs,slots}(prototypes, native, oracle, (buffer(), buffer()))
    end
end

# `values(nt)`, whose type Julia 1.10 loses past 32 fields; a step's inputs are more than that.
field_values(nt::NamedTuple{K}) where {K} = ntuple(i -> getfield(nt, i), Val(length(K)))

# One leapfrog step in the bound frame density; the result has the fields of `nuts_advance_kernel`'s.
function (a::PreparedAdvance{I,O,S})(tree, variates, transition, r, f, g, step, inverse_mass, metric_directions,
                                     metric_variances, control, divergence_threshold) where {I,O,S}
    args = merge(a.prototypes, tree,
                 (; variates, transition = Int(transition), position = convert(Vector{Float64}, r),
                    logdensity = Float64(f), gradient = convert(Vector{Float64}, g), step_size = Float64(step),
                    inverse_mass = convert(Vector{Float64}, inverse_mass),
                    metric_directions = convert(Matrix{Float64}, metric_directions),
                    metric_variances = convert(Vector{Float64}, metric_variances),
                    control = convert(Vector{Float64}, control), divergence_threshold = Float64(divergence_threshold)))
    a.turn[] = 3 - a.turn[]
    out = NamedTuple{O}(transition!(a.native, a.buffers[a.turn[]], a.oracle; inputs = field_values(NamedTuple{I}(args))))
    (; tree = NamedTuple{S}(out), out.position, out.logdensity, out.gradient, done = !out.in_transition, out.n_states,
       out.depth, out.diverged, out.acceptance_rate)
end

function check_advance(n::SegmentOnlineNUTS, control, max_depth)
    Int(max_depth) == n.max_depth || throw(DimensionMismatch(
        "this NUTS was prepared for trees of depth $(n.max_depth), and was handed $max_depth"))
    length(control) == n.control_length || throw(DimensionMismatch(
        "this NUTS runs on a chart control of $(n.control_length) numbers and was handed $(length(control))"))
end

"""
    segment_advance(nuts, tree, variates, transition, r, f, g, step, inverse_mass, metric_directions,
                    metric_variances, control, max_depth, divergence_threshold) -> NamedTuple

One leapfrog step of a NUTS transition from the integrator's point `(r, f, g)` (ReactiveKernelMethods'
`nuts_advance_kernel`, run natively): `tree` is the transition's tree so far (a fresh `nuts_advance_state` at its start)
and `variates` the transition's, its column `transition`. The result has the kernel's fields (`tree`, `position`,
`logdensity`, `gradient`, `done`, `n_states`, `depth`, `diverged`, `acceptance_rate`); it shares buffers that the call
after next overwrites, so read it before then. While `done` is false every input but the tree and the point must stay
as it is; a transition's calls give the draw the segment gives for the same variates.
"""
function segment_advance(n::SegmentOnlineNUTS, tree, variates, transition, r, f, g, step, inverse_mass,
                         metric_directions, metric_variances, control, max_depth, divergence_threshold)
    check_advance(n, control, max_depth)
    advance_prepared(n, length(metric_variances))(tree, variates, transition, r, f, g, step, inverse_mass,
                                                  metric_directions, metric_variances, control, divergence_threshold)
end

# The entries' bindings of it for metrics of the prepared rank (`LEAF_ARGUMENTS`, online_tree.jl): in model coordinates,
# which take a zero control, and in a chart's frame, with chain `chain`'s own, its column of `pinned` (`PinnedCharts`). A
# function of its own, since `a`'s type is known only once it has been prepared.
function advance_bindings(a::PreparedAdvance, n::SegmentOnlineNUTS, model_control::Vector{Float64})
    function leaf(tree, v, column, r, f, g, step, inverse_mass, U, S, control, D, threshold)
        check_advance(n, control, D)
        out = a(tree, v, column, r, f, g, step, inverse_mass, U, S, control, threshold)
        (out.tree, out.position, Float64(out.logdensity), out.gradient, Bool(out.done), Int(out.n_states),
         Int(out.depth), Bool(out.diverged), Float64(out.acceptance_rate))
    end
    advance_model(tree, v, column, r, f, g, step, inverse_mass, U, S, pinned, chain, trajectory, effects, shared, form,
                  data, D, threshold) =
        leaf(tree, v, column, r, f, g, step, inverse_mass, U, S, model_control, D, threshold)
    (; advance_model, advance_frame = PinnedLeaf(leaf, PinnedCharts(n.frame, length(model_control))))
end

# `nuts_variates` for the entries, which ask for a transition's variates at each of its leapfrog steps: a chain's last
# ones are kept by its seed, and drawn again only for another transition. They depend on the arguments alone, so a kept
# value is never stale. Read-only for the method. Like the prepared entries' other work space, for one call at a time.
const TransitionVariates = Tuple{Matrix{Float64},Matrix{Bool},Matrix{Float64},Matrix{Float64}}
const KEPT_VARIATES = 256
function native_variates()
    kept = Dict{Int,Tuple{NTuple{3,Int},TransitionVariates}}()
    function variates(seed, first, n, dim, D)
        Int(n) == 1 || return nuts_variates(seed, first, n, dim, D)::TransitionVariates
        key = (Int(first), Int(dim), Int(D))
        last = get(kept, Int(seed), nothing)
        last !== nothing && last[1] == key && return last[2]
        drawn = nuts_variates(seed, first, n, dim, D)::TransitionVariates
        length(kept) >= KEPT_VARIATES && empty!(kept)
        kept[Int(seed)] = (key, drawn)
        drawn
    end
end

# `online_warmup`'s `initial_diagonal`: the start's diagonal alone, with no directions.
PreWarmupHMC.online_diagonal_rules(n::SegmentOnlineNUTS) =
    (; start = (starts, LP, GX) -> (m = online_start_metric(starts, LP, GX, 0, true); (m[1], m[2], m[5])),
       fit = online_diagonal_fit, loss = online_diagonal_loss,
       min_rows = online_min_rows(n.target, EffectChartFamily()))

function (n::SegmentOnlineNUTS)(r, f, g, step, control, key::Tuple{<:Integer,<:Integer};
                                inverse_mass = ones(length(r)))
    # online_warmup learns the per-effect chart only: a transition of another family must not read its control
    length(control) == n.control_length || throw(ArgumentError(
        "this NUTS transition runs on a chart control of $(n.control_length) numbers and was handed " *
        "$(length(control)): online_warmup learns the per-effect chart, so build its transition with " *
        "segment_online_nuts(t; family = EffectChartFamily())"))
    res = segment_run(n, r, f, g, step, control, key[1], key[2], 1; inverse_mass)
    (res.positions[:, 1], Float64(res.logdensities[1]), res.gradients[:, 1], Float64(res.acceptance_rates[1]),
     Int(res.gradient_counts[1]), Bool(res.divergences[1]))
end

PreWarmupHMC.online_normals(::SegmentOnlineNUTS, key, d) = nuts_variates(key[1], key[2], 1, d, 0)[1][:, 1]
