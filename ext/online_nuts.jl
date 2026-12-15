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

struct NativeFrameOracle <: Function
    frame::Any
end
function (o::NativeFrameOracle)(gradient, q, ctrl)::Float64
    v = o.frame(ctrl, q)
    gradient .= v[2]
    Float64(v[1])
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
"""
struct SegmentOnlineNUTS <: OnlineTransition
    target::Any
    frame::Any              # (control, r) -> (f, g, x, lp, gx)
    control_length::Int
    method::Any
    program::Any
    max_depth::Int
    # per number of transitions: the prototypes, the method prepared natively, and its bound oracle
    prepared::Dict{Int,Any}
end

# The segment's trace: the outputs the transition reads (its state to continue from is the trace's last column).
const SEGMENT_TRACE = (:positions, :gradients, :logdensities, :acceptance_rates, :depths, :gradient_counts, :divergences)

# The adaptation state of a segment whose step size stays as it is handed.
const ONLINE_FIXED_STEP = merge(dual_averaging_state(1.0), (; adapting = false))

function PreWarmupHMC.segment_online_nuts(@nospecialize(t::Target); max_depth::Integer = 10, rule::Symbol = :dynamichmc,
                                          family::ChartFamily = PreWarmupHMC.default_family(t))
    frame = online_frame_function(t, family)
    method = nuts_segment_method(; value_and_gradient = online_joint_target(frame), rule)
    program = resolve_method(method; valid = nuts_segment_inputs(method), outputs = SEGMENT_TRACE)
    SegmentOnlineNUTS(t, frame, length(online_default_control(t, family)), method, program, Int(max_depth),
                      Dict{Int,Any}())
end

# The segment of `k` transitions: its inputs' prototypes, the method prepared for them, and its bound oracle.
function segment_prepared(n::SegmentOnlineNUTS, k::Int)
    get!(n.prepared, k) do
        d = dimension(n.target)
        prototypes = nuts_segment_prototypes(n.method; variates = nuts_variates(0, 1, k, d, n.max_depth),
                                             position = zeros(d), logdensity = 0.0, gradient = zeros(d), step_size = 0.1,
                                             inverse_mass = ones(d), adaptation = ONLINE_FIXED_STEP,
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
    segment_tapes(nuts, variates, r, f, g, step, control, n; inverse_mass = ones(length(r))) -> NamedTuple

[`segment_run`](@ref) on variates already drawn (the four tapes of `nuts_variates`, `n` columns), with the diagonal
inverse metric `inverse_mass` (one variance per frame coordinate).
"""
function segment_tapes(n::SegmentOnlineNUTS, variates, r, f, g, step, control, count;
                       inverse_mass::AbstractVector = ones(length(r)))
    d, k = length(r), Int(count)
    length(inverse_mass) == d || throw(DimensionMismatch(
        "the inverse metric has $(length(inverse_mass)) entries for $d coordinates"))
    prepared = segment_prepared(n, k)
    args = merge(prepared.prototypes, (; variates, position = collect(Float64, r),
                                  logdensity = Float64(f), gradient = collect(Float64, g), step_size = Float64(step),
                                  inverse_mass = collect(Float64, inverse_mass),
                                  control = collect(Float64, control), n_transitions = k))
    out = (zeros(d, k), zeros(d, k), zeros(k), zeros(k), zeros(Int, k), zeros(Int, k), zeros(Bool, k))
    NamedTuple{SEGMENT_TRACE}(transition!(prepared.native, out, prepared.oracle; inputs = Tuple(args)))
end

PreWarmupHMC.online_diagonal_rules(n::SegmentOnlineNUTS) =
    (; start = online_start_metric, fit = online_diagonal_fit, loss = online_diagonal_loss,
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
