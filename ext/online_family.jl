# Chart families: what the resumable entries (online_entries.jl) need of the chart they learn. The entries hold the
# chart only as its control, a vector of fixed length (`control[1]` 0: the model's own coordinates; otherwise the
# chart's numbers follow, laid out as the family lays them out), and every operation that reads the chart is a binding
# that takes the record `fc = online_frame_control(control, effects, shared, form, data)`, `data` being the model's
# runtime data (an opaque NamedTuple, `NamedTuple()` for a model without; the model's kernels take it last). A family
# is a `PreWarmupHMC.ChartFamily`; for a target `t` it provides
#
#   online_chart_rule(family) -> (rule, constants)          the @traceable `rule(J, p, constants...) ->
#                                                           (default_control, min_rows)` for J effects and p shared
#                                                           values, and the family's own numbers it takes; from it
#                                                           come the two below, natively and in the entry that gives
#                                                           a dataset's inputs (online_inputs.jl)
#   online_default_control(t, family) -> Vector{Float64}   the control of the model's own coordinates: 0, then the
#                                                           numbers an unfit part of a first refit keeps; its length
#                                                           is every control's
#   online_min_rows(t, family) -> Int                       the fewest weighted rows a refit needs
#   online_frame_function(t, family) -> frame               natively, `frame(control, r) -> (f, g, x, lp, gx)`: the
#                                                           sampler's log density at frame position `r` and its
#                                                           gradient, the model point, the model's log density and
#                                                           gradient there; the model's own coordinates where
#                                                           `control[1] == 0` (a native target's functions take no
#                                                           runtime data)
#   online_chart_maps(t, family; data)                     the four native maps below, prepared by kind and row count
#   online_chart_refit(t, family; rows, settings, data)     the native refit of a window of `rows` rows (the effects
#                                                           chart's reads only its weighted rows); `data` an exemplar
#                                                           of the runtime data, for the layouts
#   online_closed_chart_bindings(t, family, model; rows, settings, data)
#                                                           the same as ReactiveKernels kernels (`PureKernel`s, their
#                                                           inputs in the order below), for a model written as graphs
#                                                           (`model`: its `density`, `prior`, `pullback`, `prior_rows`
#                                                           and `pullback_rows`, each taking `data` last; see
#                                                           `online_closed_bindings`), and besides them `vg_frame`,
#                                                           the frame density as a pure kernel `(position, control) ->
#                                                           (logdensity, gradient)` whose control is the family's own
#                                                           record, `record`, an exemplar of that record, and
#                                                           `unpack`, the @traceable function
#                                                           `unpack(control, effects, shared, form, data) -> record`
#                                                           (its arguments after `control` are `FRAME_FIELDS`); the
#                                                           record carries `data` for the model's kernels
#
# The five bindings, rows being points (one per row, model or frame coordinates):
#
#   model_rows(RR, GR, FR, fc) -> (X, GX, LP)    frame positions with their frame densities and gradients to model
#                                                points with the model's log densities and gradients
#   frame_rows(X, GX, LP, fc) -> (R, F, G)       model points with the model's log densities and gradients to frame
#                                                positions with their frame densities and gradients
#   sits(X, fc) -> Bool                          whether `fc.control` holds a usable chart (non-zero flag, finite
#                                                numbers, the family's own conditions) and every row maps into its frame
#                                                and back within the family's tolerance (the effects chart: 1e-6
#                                                (1 + max |x|)); it must give false, never fail, on any control of the
#                                                right length
#   model_points(RR, fc) -> X                    frame positions to model points
#   refit(X, GX, w, chains, levels, fc) -> (control, numbers)
#                                                the chart refitted on rows X, GX with weights w, from the chart of
#                                                `fc` (whose numbers an unfit part keeps): its control (flag 1), and
#                                                seven numbers for the trace: the largest and the median loss over the
#                                                effects, the largest over the shared values, how many effects kept
#                                                their old numbers, whether the shared values' Gaussian did (1 or 0),
#                                                and the smallest and largest of the family's spread per effect
#                                                (`rho` for the effects chart). `levels` is `settings.levels`, an input
#                                                of the entries like every other setting: the effects chart's zooms of
#                                                its search for each `rho`; a family without such a search ignores it.
#                                                `chains` gives each row's chain (1 to the chains, 0 for none): the
#                                                few chart picks a cell's centre candidates on chains held out of the
#                                                fit; a family that picks nothing ignores it
#
# What a family's bindings need besides their arguments and the settings is theirs to hold: the effects chart's refit
# holds its grid and full step (natively compiled into the prepared method, as kernels the @traceable constants of
# `online_constant`, defined as the extension loads). A constant must exist before the host's code that runs the
# entries starts (Julia's world age: a method defined while that code runs is too new for it to call), so a family
# defines its constants at load time; one that depends on the target, such as a range finder's random matrix for a
# whole run, is best drawn inside the kernel from a fixed counter-based key. A setting is never such a constant: it is
# an argument of the binding, so that one emitted module runs any value of it.
#
# The NUTS segment and the step-size search in the chart's frame are made from `frame` (natively) and from `vg_frame`
# and `unpack` (as kernels) by online_entries_build.jl, the same for every family.

using PreWarmupHMC: ChartFamily, EffectChartFamily, Chart, chart_vector, frame_value_and_gradient, ONLINE_GRID, FULL_STEP

# ---------------------------------------------------------------- the interface

function online_chart_rule end
function online_frame_function end
function online_chart_maps end
function online_chart_refit end

# All five native chart operations together, for callers that use the chart directly.
function online_chart_bindings(@nospecialize(t::Target), family::ChartFamily; rows::Integer, settings::OnlineSettings,
                               data::NamedTuple = NamedTuple(), bindings = online_bindings(t), tasks::Integer = 1)
    maps = online_chart_maps(t, family; bindings, data)
    refit = online_chart_refit(t, family; rows, settings, data, tasks)
    (; maps..., refit)
end
function online_closed_chart_bindings end

# Shared non-parametric native chart bindings: every chart family returns these same five concrete types, so prepared
# entry workspaces (`draws`, `scaled_draws`, `frame`, `carried`, `step`, `group`, `coordinate`) share one compiled
# driver across all models, cell sets, row counts and chart families.
function _native_model_rows end
function _native_frame_rows end
function _native_sits end
function _native_model_points end
function _native_refit end

struct NativeModelRows <: Function
    maps::Any
end
(b::NativeModelRows)(RR, GR, FR, fc)::Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}} =
    _native_model_rows(b.maps, RR, GR, FR, fc)

struct NativeFrameRows <: Function
    maps::Any
end
(b::NativeFrameRows)(X, GX, LP, fc)::Tuple{Matrix{Float64},Vector{Float64},Matrix{Float64}} =
    _native_frame_rows(b.maps, X, GX, LP, fc)

struct NativeSits <: Function
    maps::Any
end
(b::NativeSits)(X, fc)::Bool = _native_sits(b.maps, X, fc)

struct NativeModelPoints <: Function
    maps::Any
end
(b::NativeModelPoints)(RR, fc)::Matrix{Float64} = _native_model_points(b.maps, RR, fc)

struct NativeRefit <: Function
    state::Any
end
(b::NativeRefit)(X, GX, w, chains, levels, fc)::Tuple{Vector{Float64},Vector{Float64}} =
    _native_refit(b.state, X, GX, w, chains, levels, fc)

# ---------------------------------------------------------------- piece B's chart: per effect (src/online/chart.jl)

# A family's control of the model's own coordinates and the fewest rows its refit needs, by its rule.
online_chart_sizes(family::ChartFamily, J, p) = (r = online_chart_rule(family); r[1](J, p, r[2]...))
online_default_control(@nospecialize(t::Target), family::ChartFamily) =
    online_chart_sizes(PreWarmupHMC.configured_family(t, family), length(t.effects), length(t.shared))[1]
online_min_rows(@nospecialize(t::Target), family::ChartFamily) =
    online_chart_sizes(PreWarmupHMC.configured_family(t, family), length(t.effects), length(t.shared))[2]

# A control of `o + p p` numbers, zero but for the identity in its last `p p` (a chart's factor of the shared values,
# column by column, after the `o` numbers before it): every family's control of the model's own coordinates.
@traceable function online_identity_control(o, p)
    control = zeros(o + p * p)
    for k in 1:p
        control[o + (k - 1) * p + k] = 1.0
    end
    control
end

# The effects chart's rule: `[flag; d; vec(beta); rho; m; vec(L)]` all zero but `L = I` (`Chart(t)`, src/online/chart.jl),
# and a refit on at least 32 rows; until there are 2 (p + 1), the fit shrinks toward the diagonal (`online_support`).
@traceable function online_effect_sizes(J, p)
    (online_identity_control(1 + 2 * J + J * p + p, p), 32)
end
online_chart_rule(::EffectChartFamily) = (online_effect_sizes, ())
# How many numbers a family's refit gives the trace (`online_trace_refit`) for a target: the seven every family gives,
# unless its refit reports more.
online_refit_numbers(t::Target, ::ChartFamily) = 7
online_frame_function(@nospecialize(t::Target), ::EffectChartFamily) = NativeFrameFunction(NativeEffectFrame(t))

# The effects chart's record: its numbers from `control`, where the effects and the shared values are, and the runtime
# data (what `online_frame_point` and the maps of online_maps.jl take).
@traceable function online_effect_record(control, effects, shared, form, data)
    chart = online_chart_unpack(control, length(effects), length(shared))
    (; cd = chart[1], cbeta = chart[2], crho = chart[3], cm = chart[4], cL = chart[5], effects, shared, form, data)
end

# The effects chart's usable charts (`chart_valid`): non-zero flag, every number finite, a positive diagonal of `L`.
@traceable online_effect_valid(control, effects, shared) = online_control_valid(control, length(effects), length(shared))

# The refit's seven numbers for the trace (`online_trace_refit`). A model without effects has no effect losses and no
# `rho`: those four are NaN, as in the few chart's trace when it has no losses.
@traceable function online_refit_trace(effect_loss, pop_loss, effects_kept, gaussian_kept, rho)
    out = zeros(7)
    out[1] = NaN
    out[2] = NaN
    out[6] = NaN
    out[7] = NaN
    if length(effect_loss) > 0
        out[1] = online_maximum(effect_loss)
        out[2] = online_heap_median(effect_loss)
        out[6] = online_minimum(rho)
        out[7] = online_maximum(rho)
    end
    out[3] = online_maximum(pop_loss)
    out[4] = 1.0 * effects_kept
    out[5] = ifelse(gaussian_kept, 1.0, 0.0)
    out
end

# Native maps only need the methods prepared for the row counts actually used.
function _native_model_rows(maps::OnlineMapMethods, RR, GR, FR, fc)
    t = maps.target
    c = online_chart_unpack(fc.control, length(t.effects), length(t.shared))
    tuple_of(transition!(map_prepared(maps, :model_rows, size(RR, 1)); RR, GR, FR, cd = c[1], cbeta = c[2],
                         crho = c[3], cm = c[4], cL = c[5], data = fc.data), MAPS_OUTPUTS.model_rows)
end
function _native_frame_rows(maps::OnlineMapMethods, X, GX, LP, fc)
    t = maps.target
    c = online_chart_unpack(fc.control, length(t.effects), length(t.shared))
    tuple_of(transition!(map_prepared(maps, :frame_rows, size(X, 1)); X, GX, LP, cd = c[1], cbeta = c[2],
                         crho = c[3], cm = c[4], cL = c[5], data = fc.data), MAPS_OUTPUTS.frame_rows)
end
function _native_sits(maps::OnlineMapMethods, X, fc)
    t = maps.target
    J, p = length(t.effects), length(t.shared)
    online_control_valid(fc.control, J, p) || return false
    c = online_chart_unpack(fc.control, J, p)
    outputs_of(transition!(map_prepared(maps, :sits, size(X, 1)); X, cd = c[1], cbeta = c[2], crho = c[3],
                           cm = c[4], cL = c[5], data = fc.data), MAPS_OUTPUTS.sits)
end
function _native_model_points(maps::OnlineMapMethods, RR, fc)
    t = maps.target
    c = online_chart_unpack(fc.control, length(t.effects), length(t.shared))
    outputs_of(transition!(map_prepared(maps, :model_points, size(RR, 1)); RR, cd = c[1], cbeta = c[2],
                           crho = c[3], cm = c[4], cL = c[5], data = fc.data), MAPS_OUTPUTS.model_points)
end

function online_chart_maps(@nospecialize(t::Target), ::EffectChartFamily; data::NamedTuple,
                           bindings = online_bindings(t))
    maps = OnlineMapMethods(t, bindings, nothing, Dict{Tuple{Symbol,Int},Any}(), data)
    (; model_rows = NativeModelRows(maps),
       frame_rows = NativeFrameRows(maps),
       sits = NativeSits(maps),
       model_points = NativeModelPoints(maps))
end

# The rows of a window with weights `w` that a native refit reads, by the same rule and helpers as the emitted entries
# (`online_refit_size`, `online_weighted_index`, `online_gathered_weights`): those of positive weight, in their order,
# then copies of the last of them with weight 0 up to 64, 128, … rows (at most the window's length), so that a refit
# costs what its weighted rows cost, not what the whole window does, from a few prepared sizes. A row of weight 0 adds
# nothing to the refit but rounding (its sums run over more terms). With no row of positive weight the window is read
# whole.
function online_weighted_rows(w::AbstractVector)
    N = length(w)
    n = online_refit_size(online_count_positive(w), N)
    n == N && return (; rows = collect(1:N), w = collect(Float64, w))
    (; rows = online_weighted_index(w, n), w = online_gathered_weights(w, n))
end

struct EffectChartRefit
    target::Any
    bindings::Any
    J::Int
    p::Int
    effects::Vector{Int}
    shared::Vector{Int}
    form::Vector{Float64}
    grid::Vector{Float64}
    levels::Int
    default_tasks::Int
    data::Any
    prepared::Dict{Int,Any}
    guard::ReentrantLock
end

function _effect_refit_prepared(state::EffectChartRefit, n::Int)
    lock(state.guard) do
        get!(state.prepared, n) do
            prepare_with_data(online_refit_method(state.target, state.bindings, n, state.levels, state.data))
        end
    end
end

function _native_refit(state::EffectChartRefit, X, GX, w, chains, levels, fc)
    c = online_chart_unpack(fc.control, state.J, state.p)
    read = online_weighted_rows(w)
    nt = get(task_local_storage(), :prewarmuphmc_refit_tasks, state.default_tasks)
    if nt <= 1 || state.J <= 1
        out = transition!(_effect_refit_prepared(state, length(read.rows)); X = X[read.rows, :], GX = GX[read.rows, :],
                          w = read.w, od = c[1], obeta = c[2], orho = c[3], om = c[4], oL = c[5], levels = Int(levels),
                          data = fc.data)
        return (online_chart_pack(fc.control, out.nd, out.nbeta, out.nrho, out.nm, out.nL),
                online_refit_trace(out.effect_loss, out.pop_loss, out.effects_kept, out.gaussian_kept, out.nrho))
    end
    Xw = X[read.rows, :]
    GXw = GX[read.rows, :]
    ww = read.w
    MU, LS, LAMBDA = state.bindings.prior_rows(Xw, fc.data)
    xc, glik, theta = online_effect_inputs(Xw, GXw, MU, LS, state.effects, state.shared, state.form)
    sigma = online_support(ww, size(theta, 2), 1.0)
    lam = online_ridge(sigma)
    fd, fbeta, frho, loss = online_refit_effects_threaded(xc, glik, LS, LAMBDA, theta, ww, state.grid, Int(levels), lam, nt)
    nd, nbeta, nrho, effects_kept = online_keep(fd, fbeta, frho, loss, c[1], c[2], c[3])
    QE, GE, CMU, CLS, CL, TB = online_rows_cotangents(Xw, GXw, MU, LS, LAMBDA, theta, nd, nbeta, nrho, state.effects, state.form)
    pulled = state.bindings.pullback_rows(Xw, CMU, CLS, CL, fc.data)
    nm, nL, effect_loss, pop_loss, gaussian_kept =
        online_gaussian(theta, GXw, pulled, TB, QE, GE, ww, c[4], c[5], state.shared, FULL_STEP, sigma)
    (online_chart_pack(fc.control, nd, nbeta, nrho, nm, nL),
     online_refit_trace(effect_loss, pop_loss, effects_kept, gaussian_kept, nrho))
end

function online_chart_refit(@nospecialize(t::Target), ::EffectChartFamily; rows::Integer, settings::OnlineSettings,
                            data::NamedTuple, tasks::Integer = 1)
    tasks >= 1 || throw(ArgumentError("tasks must be at least 1, got $tasks"))
    J, p = length(t.effects), length(t.shared)
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    grid = collect(ONLINE_GRID)
    b = online_bindings(t)
    # Prepare each row count lazily on first use, so a scoring call with fewer draws than `rows` never builds an unused
    # full-window refit workspace.
    NativeRefit(EffectChartRefit(t, b, J, p, effects, shared, form, grid, Int(settings.levels), Int(tasks), data,
                                 Dict{Int,Any}(), ReentrantLock()))
end

# A @traceable function of no arguments giving `value` (a constant a family's kernel holds: a number, or a vector or
# matrix of numbers), defined once by `name`: a name stands for one value. Call it at the extension's top level: the
# prepared entries call the function, and one defined while a host's function runs is too new for that function.
function online_constant(name::Symbol, value)
    isdefined(@__MODULE__, name) && return getfield(@__MODULE__, name)
    if value isa AbstractArray
        writes = [:(out[$(Tuple(i)...)] = $(Float64(value[i]))) for i in CartesianIndices(value)]
        Core.eval(@__MODULE__, :(@traceable function $name()
            out = zeros($(size(value)...))
            $(writes...)
            out
        end))
    else
        Core.eval(@__MODULE__, :(@traceable $name() = $value))
    end
    getfield(@__MODULE__, name)
end

# The effects chart's constants for its kernels: the grid and the full step. Its `levels` is the refit's input.
online_constant(:online_effect_grid, collect(ONLINE_GRID))
online_constant(:online_effect_full_step, FULL_STEP)

# A pure kernel `(before..., fc) -> outputs` that reads a chart family's record from `fc` (`record(fc.control,
# fc.effects, fc.shared, fc.form, fc.data)`, the family's @traceable `unpack`) and calls the resolved method `method`
# with its inputs by name: `before` but those in `ignore` (arguments of the binding the family does not read, such as
# a setting of another family's refit); `after` (names of constants given by 0-argument @traceable helpers); `lets`
# (`name => expression` of the record `chart` and of `fc`, computed in the kernel); every other input from the record,
# the input `i` being its field `rename[i]` when given, else `i`. With `valid` (an expression of `fc`), its one output
# is `valid & output` (`sits`). With `finish`, its outputs are `finish`'s names, each the expression beside it of the
# method's result `res`. With `bounded = N` (a refit over a window of `N` rows), the method reads only the window's rows
# of weight `w`, gathered to their size (`online_refit_size`): one lazy branch per size (`online_refit_sizes(N)`), each
# calling the method on `X`, `GX`, `w` and `chains` gathered to that size, the last on the whole window. The method
# must be one that takes any number of rows.
function chart_closed(method, bindings, before::Tuple, outputs; record, valid = nothing, rename::NamedTuple = (;),
                      lets = (), after = (), finish = nothing, ignore::Tuple = (), bounded = nothing)
    inputs = Tuple(method.program.inputs)
    given = Dict{Symbol,Any}(b => b for b in before if !(b in ignore))
    for (a, _) in after
        given[a] = a
    end
    for (a, _) in lets
        given[a] = a
    end
    for i in inputs
        haskey(given, i) || (given[i] = :(chart.$(get(rename, i, i))))
    end
    length(given) == length(inputs) || throw(ArgumentError(
        "the chart gives this method $(Tuple(keys(given))), but it takes $(inputs)"))
    K = ReactiveKernelMethods.resolved_kernel(method; bindings, outputs)
    kname, name = gensym(:online_chart_kernel), gensym(:online_chart_closed)
    Core.eval(@__MODULE__, :(const $kname = $K))
    have = (before..., :fc)
    body = Any[:(chart = $(nameof(record))(fc.control, $((:(fc.$f) for f in FRAME_FIELDS)...)))]
    for (a, helper) in after
        push!(body, :($a = $helper()))
    end
    for (a, ex) in lets
        push!(body, :($a = $ex))
    end
    if bounded === nothing
        push!(body, :(res = $kname($((given[i] for i in inputs)...))))
    else
        push!(body, :(refit_rows = online_refit_size(online_count_positive(w), $(Int(bounded)))))
        push!(body, :(res = $(chart_bounded_call(kname, inputs, given, Int(bounded)))))
    end
    if finish !== nothing
        for (w, ex) in finish
            push!(body, :($w = $ex))
        end
        want = Tuple(first.(finish))
    elseif outputs isa Symbol
        valid === nothing || push!(body, :(ok = $valid))
        push!(body, valid === nothing ? :(result = res) : :(result = ok & res))
        want = :result
    else
        wants = Tuple(Symbol(:out_, o) for o in outputs)
        for (w, o) in zip(wants, outputs)
            push!(body, :($w = res.$o))
        end
        want = wants
    end
    Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $name($(have...)) = begin
        $(body...)
    end))
    PureKernel(getfield(@__MODULE__, name); have, want)
end

# The call of a refit kernel `kname` with its inputs `given` (`chart_closed`) on the rows of weight of a window of `N`
# rows: `refit_rows == n ? kname(<inputs gathered to n rows>) : …` for each size `n` below `N`, the whole window last.
# `refit_rows`, the size read (`online_refit_size`), is a local of the kernel, assigned once before the call.
function chart_bounded_call(kname, inputs, given, N::Int)
    gathered(i, n) = i in (:X, :GX) ? :(online_gathered_rows($(given[i]), w, $n)) :
                     i === :w ? :(online_gathered_weights(w, $n)) :
                     i === :chains ? :(online_gathered_entries($(given[i]), w, $n)) : given[i]
    :w in inputs || throw(ArgumentError("a bounded refit needs the window's weights `w`; the method takes $(inputs)"))
    sizes = online_refit_sizes(N)
    call = :($kname($((given[i] for i in inputs)...)))
    for n in reverse(sizes[1:end-1])
        call = :(refit_rows == $n ? $kname($((gathered(i, n) for i in inputs)...)) : $call)
    end
    call
end

# The effects chart's bindings as kernels, for a model written as graphs (`online_closed_bindings`): `model` holds its
# kernels as they take `data`.
function online_closed_chart_bindings(t::Target, family::EffectChartFamily, model; rows::Integer, settings::OnlineSettings,
                                      data::NamedTuple = NamedTuple())
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    native = online_bindings(t)
    methods = PreWarmupHMC.online_methods(t; rows, levels = settings.levels, data, prepare = false)
    maps = online_map_methods(t; bindings = native, data)
    frame_bindings = (; prior = model.prior, density = model.density, pullback = model.pullback)
    row_bindings = (; prior_rows = model.prior_rows, pullback_rows = model.pullback_rows)
    prior_binding = (; prior_rows = model.prior_rows)
    M = maps.methods
    constants = (:grid => online_effect_grid, :lambda_bam => online_effect_full_step)
    refit = chart_closed(methods.refit, row_bindings, (:X, :GX, :w, :chains, :levels), REFIT_OUTPUTS;
                         record = online_effect_record, ignore = (:chains,), bounded = rows,
                         rename = (; od = :cd, obeta = :cbeta, orho = :crho, om = :cm, oL = :cL),
                         after = map(c -> c.first => nameof(c.second), constants),
                          finish = (:out_control => :(online_chart_pack(fc.control, res.nd, res.nbeta, res.nrho, res.nm, res.nL)),
                                    :out_numbers => :(online_refit_trace(res.effect_loss, res.pop_loss, res.effects_kept,
                                                                         res.gaussian_kept, res.nrho))))
    (; record = online_effect_record(online_default_control(t, family), effects, shared, form, data),
       unpack = online_effect_record,
       vg_frame = closed_frame_target(methods.frame, frame_bindings),
       model_rows = chart_closed(M.model_rows.method, row_bindings, (:RR, :GR, :FR), MAPS_OUTPUTS.model_rows;
                                 record = online_effect_record),
       frame_rows = chart_closed(M.frame_rows.method, row_bindings, (:X, :GX, :LP), MAPS_OUTPUTS.frame_rows;
                                 record = online_effect_record),
       sits = chart_closed(M.sits.method, prior_binding, (:X,), MAPS_OUTPUTS.sits; record = online_effect_record,
                           valid = :(online_effect_valid(fc.control, fc.effects, fc.shared))),
       model_points = chart_closed(M.model_points.method, prior_binding, (:RR,), MAPS_OUTPUTS.model_points;
                                   record = online_effect_record),
       refit)
end
