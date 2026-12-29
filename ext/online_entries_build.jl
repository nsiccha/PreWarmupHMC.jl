# The resumable entries (online_entries.jl) compiled for a `Target` and a chart family (online_family.jl), with native
# bindings: the model's Julia functions and the warm-up's methods prepared natively. `online_closed_bindings` gives
# bindings that are ReactiveKernels kernels throughout, for a model written as graphs, from which the entries emit to
# portable C++.

using PreWarmupHMC: OnlineSettings, window_size, ONLINE_TARGET, ONLINE_GAIN, POOLED_STEP_GROWTH,
                    POOLED_OWN_GAIN, ChartFamily, EffectChartFamily, Chart, chart_vector

# The maps' outputs; a method with one output gives it bare (`resolved_kernel`), so the entries read `sits` and
# `model_points` as values.
const MAPS_OUTPUTS = (; model_rows = (:X, :GX, :LP), frame_rows = (:R, :F, :G), sits = :sits, model_points = :X)

"""
    OnlineMapMethods

The chart's maps on many points (online_maps.jl) as methods for one target: `methods` compiled for four points for
closed bindings only (their resolved kernels take any number), and `prepared` the native methods by kind and
number of points, compiled on first use (a natively prepared method takes inputs of its prototypes' sizes, its
`data` excepted).
"""
struct OnlineMapMethods
    target::Any
    bindings::Any
    methods::Any          # (; model_rows, frame_rows, sits, model_points), each (; method)
    prepared::Dict{Tuple{Symbol,Int},Any}
    data::Any
end

# One map (`kind`) of a chart family's compiled for `N` points, from its kernel, the chart's inputs `chart`, the `bindings`
# it reads and the exemplars `hints` of its locals: frame positions with their frame gradients and densities, or model
# points with the model's.
function chart_map_method(kernel, @nospecialize(t::Target), kind::Symbol, N::Int, chart::NamedTuple, bindings, hints, data)
    M, v = zeros(N, dimension(t)), zeros(N)
    rows = kind === :model_rows ? (; RR = M, GR = M, FR = v) :
           kind === :frame_rows ? (; X = M, GX = M, LP = v) :
           kind === :sits ? (; X = M) : (; RR = M)
    compile_state_transition(kernel, online_evaluate!,
        (; rows..., chart..., effects = collect(Int, t.effects), shared = collect(Int, t.shared),
           form = collect(Float64, t.form), data); bindings, hints, outputs = MAPS_OUTPUTS[kind])
end

# One map of the effects chart compiled for `N` points.
function online_map_method(@nospecialize(t::Target), bindings, kind::Symbol, N::Int, data::NamedTuple = NamedTuple())
    J, p, d = length(t.effects), length(t.shared), dimension(t)
    chart = (; cd = zeros(J), cbeta = zeros(J, p), crho = zeros(J), cm = zeros(p), cL = Matrix{Float64}(I, p, p))
    # exemplars of every value a helper or a bound function computes: they give the layouts
    M, NJ, v = zeros(N, d), zeros(N, J), zeros(N)
    pr, theta, parts = (NJ, NJ, v), zeros(N, p), (NJ, NJ, NJ, NJ)
    kernel, hints =
        kind === :model_rows ? (online_model_rows_point,
                                (; Q = M, pr, theta, parts, X = M, GQ = M, cot = (NJ, NJ, NJ, v, zeros(N, p)),
                                   pulled = M, GX = M, logvol = v)) :
        kind === :frame_rows ? (online_frame_rows_point,
                                (; pr, theta, rows = (NJ, NJ, NJ, NJ, v, zeros(N, p)), pulled = M, parts,
                                   frame = (M, v, M))) :
        kind === :sits ? (online_sits_point,
                          (; pr, theta, parts, FROM = M, R = M, Q2 = M, pr2 = pr, theta2 = theta, parts2 = parts,
                             BACK = M, sits = false)) :
        kind === :model_points ? (online_model_points_point, (; Q = M, pr, theta, parts, X = M)) :
        throw(ArgumentError("no map $kind"))
    reads = kind in (:model_rows, :frame_rows) ? (:prior_rows, :pullback_rows) : (:prior_rows,)
    chart_map_method(kernel, t, kind, N, chart, NamedTuple{reads}(bindings), hints, data)
end

function online_map_methods(@nospecialize(t::Target); bindings = online_bindings(t), data::NamedTuple = NamedTuple())
    methods = NamedTuple{(:model_rows, :frame_rows, :sits, :model_points)}(
        map(k -> (; method = online_map_method(t, bindings, k, 4, data)), (:model_rows, :frame_rows, :sits, :model_points)))
    OnlineMapMethods(t, bindings, methods, Dict{Tuple{Symbol,Int},Any}(), data)
end

# The map `kind` prepared natively for `N` points.
map_prepared(maps::OnlineMapMethods, kind::Symbol, N::Integer) =
    get!(() -> prepare_with_data(online_map_method(maps.target, maps.bindings, kind, Int(N), maps.data)),
         maps.prepared, (kind, Int(N)))

# The step-size search's arguments, in the order the entries call `search_model` and `search_frame`
# (`nuts_step_size_search_inputs(search; cached = false)` of the `:prewarmuphmc` rule), and what they read of its result.
const SEARCH_ARGUMENTS = (:normals, :position, :inverse_mass, :metric_directions, :metric_variances,
                          :control, :settings, :initial_step_size,
                          :acceptance_threshold, :max_iterations, :max_step_size, :min_step_size, :step_size_floor)
const SEARCH_FOUND = (:step_size, :search_iterations)

# ReactiveKernelMethods' step-size search with PreWarmupHMC's rule (Stan's heuristic) on `target`.
online_search_method(target) =
    nuts_step_size_search_method(; value_and_gradient = target, rule = :prewarmuphmc, metric = :lowrank)

# The search's portable entry (`nuts_step_size_search_kernel`, for a target written as graphs) for positions of length
# `d` and the chart record `fc`, without a cached log density and gradient: the search evaluates them at the start.
function online_search_kernel(target, d, fc, rank)
    K = nuts_step_size_search_kernel(online_search_method(target); cached = false, normals = zeros(d),
                                     position = zeros(d), control = fc, inverse_mass = ones(d), initial_step_size = 1.0,
                                     metric_directions = zeros(d, rank), metric_variances = ones(rank))
    K.have == SEARCH_ARGUMENTS || throw(ArgumentError(
        "the entries call the step-size search with $(SEARCH_ARGUMENTS), but it takes $(K.have)"))
    K
end

struct NativeSearch <: Function
    ws::Any
    oracle::Any
    frame::Any
end
function (s::NativeSearch)(args...)::Tuple{Float64,Int}
    found = transition!(s.ws, (nothing, nothing), s.oracle; inputs = args)
    (Float64(found[1]), Int(found[2]))
end

# The same search on a frame density's Julia function (`online_frame_function`), prepared natively (ReactiveKernelMethods'
# native route: the method resolved with its workspace as locals): `(normals, position, D, U, S, control vector,
# settings, step, ...) -> (step_size, search_iterations)`, in the order of `SEARCH_ARGUMENTS`. `L`: the control's length.
function online_native_search(@nospecialize(t::Target), frame, L::Integer, rank::Integer)
    d = dimension(t)
    m = online_search_method(online_joint_target(frame))
    inputs = nuts_step_size_search_inputs(m; cached = false)
    inputs == SEARCH_ARGUMENTS || throw(ArgumentError(
        "the entries call the step-size search with $(SEARCH_ARGUMENTS), but it takes $(inputs)"))
    program = resolve_method(m; valid = inputs, outputs = SEARCH_FOUND, locals = nuts_step_size_search_locals(m))
    prototypes = nuts_step_size_search_prototypes(m; normals = zeros(d), position = zeros(d), control = zeros(L),
                                                  inverse_mass = ones(d), initial_step_size = 1.0,
                                                  metric_directions = zeros(d, rank), metric_variances = ones(rank))
    ws = prepare_julia(program, prototypes; gradient = :eval)
    oracle = bind_julia_oracle(ws, NativeFrameOracle(frame))
    NativeSearch(ws, oracle, frame)
end

# A prepared method's outputs as a NamedTuple, the arrays copied out of its buffers; one output (a Symbol) bare.
outputs_of(out, names::Tuple) = NamedTuple{names}(map(k -> (v = getproperty(out, k); v isa AbstractArray ? copy(v) : v), names))
outputs_of(out, name::Symbol) = (v = getproperty(out, name); v isa AbstractArray ? copy(v) : v)
# The same as a tuple, in the order of `names`: what a binding gives the entries.
tuple_of(out, names::Tuple) = Tuple(outputs_of(out, names))

# Non-parametric native entry bindings: keep `Target`, `SegmentOnlineNUTS`, `OnlineStepMethods` and chart-family types
# out of `start`, `carried`, `step`, `group` and `coordinate` workspaces so one compiled driver serves all models.
struct NativeSearchCall <: Function
    search::Any
    L::Int
    charted::Bool
end
function (b::NativeSearchCall)(p, r, inverse_mass, U, S, fc, settings, e, threshold, rounds, most, least,
                               floor)::Tuple{Float64,Int}
    # one chart for the whole search, so its numbers are read once
    ctrl = b.charted ? bound_control(b.search.frame, fc.control, zeros(b.L)) : zeros(b.L)
    b.search(p, r, inverse_mass, U, S, ctrl, settings, e, threshold, rounds, most, least, floor)
end

struct NativeFrameVG <: Function
    frame::Any
end
function (b::NativeFrameVG)(q, fc)::Tuple{Float64,Vector{Float64}}
    v = b.frame(fc.control, q)
    (Float64(v[1]), v[2])
end

const BookSegmentTuple = Tuple{Float64,Vector{Bool},Vector{Bool},Bool,Float64,Vector{Float64},Vector{Float64}}
struct NativeBookSegment <: Function
    prepared::Any
end
function (b::NativeBookSegment)(lp_now, acceptance, log_step, S, LP, now, in_since, evidence, keep, forget, band,
                                bulk_band, target, gain, floor_log_step, learn_bulk)::BookSegmentTuple
    tuple_of(transition!(b.prepared; lp_now, acceptance, log_step, S, LP, now, in_since, evidence,
                         keep, forget, band, bulk_band, target, gain, floor_log_step, learn_bulk), SEGMENT_OUTPUTS)
end

const BookEndTuple = Tuple{Float64,Vector{Float64},Float64,Float64,Float64,Bool,Float64}
struct NativeBookEnd <: Function
    prepared::Any
end
function (b::NativeBookEnd)(transitions, most, was_most, n_in, taken, loss, in_since, ring, losses, mark, since,
                            last_move, held, held_since, flat_segments, flat_tol)::BookEndTuple
    tuple_of(transition!(b.prepared; transitions, most, was_most, n_in, taken, loss, in_since, ring, losses, mark,
                         since, last_move, held, held_since, flat_segments, flat_tol), END_OUTPUTS)
end

const BookPooledTuple = Tuple{Float64,Float64,Float64,Float64,Float64,Float64,Float64,Float64,
                              Vector{Float64},Vector{Float64},Vector{Float64},Vector{Float64},
                              Vector{Float64},Vector{Float64},Vector{Float64},Float64,Bool,
                              Vector{Float64},Float64,Float64,Bool,Vector{Float64}}
struct NativeBookPooled <: Function
    prepared::Any
end
function (b::NativeBookPooled)(ended, acceptance, step, count, metric_since, step_count, step_weight, inverse_step,
                               log_step, step_lag, step_since, own_reports, own_steps, own_metric_since, own_step_since,
                               own_start, completed, own_step, anchor, pool_settled, warming, arrived, member, own_gain,
                               tolerance, target, growth)::BookPooledTuple
    tuple_of(transition!(b.prepared; ended, acceptance, step, count, metric_since, step_count,
                         step_weight, inverse_step, log_step, step_lag, step_since, own_reports, own_steps,
                         own_metric_since, own_step_since, own_start, completed, own_step, anchor, pool_settled,
                         warming, arrived, member, own_gain, tolerance, target, growth), POOLED_OUTPUTS)
end

# The metric fit at a refit, the learning barrier's `metric_fit` binding: `online_metric_update` of the window's rows
# (`WX`, `WGX`, `WLP`, their segments `WS`) of weight `w`, mapped into the chart `fc` by `frame_rows` when `charted`,
# against the watched rows `NX`, `NGX`, `NLP` (already in that frame) and their mask `watched`, from the metric `D`, `U`,
# `S`. With `n` (a literal row count, or an expression of one) it reads only the window's rows of weight, gathered to `n`
# rows as a refit's are (`online_gathered_rows`); with `n = nothing`, the whole window. One expression for every
# target: the native binding runs it as a Julia function (`online_metric_fit_rows`), the closed one in a lazy branch a
# size (`closed_metric_fit`).
const METRIC_FIT_ARGUMENTS = (:WX, :WGX, :WLP, :w, :WS, :now, :NX, :NGX, :NLP, :watched, :D, :U, :S, :changed, :fc,
                              :charted)
const METRIC_FIT_OUTPUTS = (:D, :U, :S, :changed)
function metric_fit_expr(frame_rows, n)
    rows(M) = n === nothing ? M : :(online_gathered_rows($M, w, $n))
    entries(v) = n === nothing ? v : :(online_gathered_entries($v, w, $n))
    weights = n === nothing ? :w : :(online_gathered_weights(w, $n))
    X, GX, LP, stamps = rows(:WX), rows(:WGX), entries(:WLP), entries(:WS)
    rest = (:now, :NX, :NGX, :NLP, :watched, :D, :U, :S, :changed)
    :(charted ? online_metric_update_framed($frame_rows($X, $GX, $LP, fc), $weights, $stamps, $(rest...)) :
                online_metric_update($X, $GX, $LP, $weights, $stamps, $(rest...)))
end
@eval online_metric_fit_whole(frame_rows, $(METRIC_FIT_ARGUMENTS...)) = $(metric_fit_expr(:frame_rows, nothing))
@eval online_metric_fit_rows(frame_rows, n, $(METRIC_FIT_ARGUMENTS...)) = $(metric_fit_expr(:frame_rows, :n))

const MetricFitTuple = Tuple{Vector{Float64},Matrix{Float64},Vector{Float64},Bool}
struct NativeMetricFit <: Function
    frame_rows::Any
end
function (b::NativeMetricFit)(WX, WGX, WLP, w, WS, now, NX, NGX, NLP, watched, D, U, S, changed, fc,
                              charted)::MetricFitTuple
    N = length(w)
    n = online_refit_size(online_count_positive(w), N)
    n == N ? online_metric_fit_whole(b.frame_rows, WX, WGX, WLP, w, WS, now, NX, NGX, NLP, watched, D, U, S, changed,
                                     fc, charted) :
             online_metric_fit_rows(b.frame_rows, n, WX, WGX, WLP, w, WS, now, NX, NGX, NLP, watched, D, U, S, changed,
                                    fc, charted)
end

# The `metric_fit` binding as a pure kernel, for the closed `frame_rows` of a window of `N` rows: a lazy branch for each
# size of `online_refit_sizes(N)`, chosen by `online_refit_size` (the local `fit_rows`, computed once), the whole window
# last.
function closed_metric_fit(frame_rows::PureKernel, N::Integer)
    fname = RuntimeValue(:online_frame_rows_kernel, frame_rows.spec)
    call = metric_fit_expr(fname, nothing)
    for n in reverse(online_refit_sizes(N)[1:end-1])
        call = :(fit_rows == $n ? $(metric_fit_expr(fname, n)) : $call)
    end
    wants = Tuple(Symbol(:out_, o) for o in METRIC_FIT_OUTPUTS)
    closed_kernel(:online_metric_fit, METRIC_FIT_ARGUMENTS,
                  Any[:(fit_rows = online_refit_size(online_count_positive(w), $(Int(N)))), :(fit = $call),
                      (:($w = fit[$i]) for (i, w) in enumerate(wants))...]; want = wants)
end

"""
    online_native_bindings(t, nuts, chart, steps; vg_model, frame, L, rank) -> NamedTuple

The entries' bindings for a target given as Julia functions: the NUTS of `nuts` (a
`SegmentOnlineNUTS`) one leapfrog step a call (`advance_bindings`),
ReactiveKernelMethods' step-size search, the model and frame densities (`vg_model`, `frame`), the chart's bindings
`chart` (`online_chart_bindings`) and the bookkeeping of `steps` (`online_step_methods`), all run natively. `L` is the
control's length.
"""
function online_native_bindings(@nospecialize(t::Target), nuts, chart, steps; vg_model, frame, L::Integer,
                                rank::Integer)
    len = Int(L)
    # The entries' NUTS runs one leapfrog step a round (online_tree.jl), with the tree of TREE_RULE. Model coordinates
    # take a zero control, a chart its own.
    nuts isa SegmentOnlineNUTS && nuts.rule === TREE_RULE || throw(ArgumentError(
        "the entries run NUTS with the $(repr(TREE_RULE)) stopping rule: build `nuts` with " *
        "segment_online_nuts(t; rule = $(repr(TREE_RULE)))"))
    (; advance_model, advance_frame) = advance_bindings(advance_prepared(nuts, Int(rank)), nuts, zeros(len))
    search = online_native_search(t, frame, len, rank)
    (; variates = native_variates(),
       advance_model, advance_frame,
       search_model = NativeSearchCall(search, len, false),
       search_frame = NativeSearchCall(search, len, true),
       vg_model,
       vg_frame = NativeFrameVG(frame),
       chart.model_rows, chart.frame_rows, chart.sits, chart.model_points, chart.refit,
       metric_fit = NativeMetricFit(chart.frame_rows),
       book_segment = NativeBookSegment(steps.segment_prepared),
       book_end = NativeBookEnd(steps.ending_prepared),
       book_pooled = NativeBookPooled(steps.pooled_prepared))
end

# Keep the native target out of the layout plan. A closed model or caller-supplied bindings need no native setup.
struct NativeEntryBindings
    target::Target
    family::ChartFamily
    settings::OnlineSettings
    nuts::Any
    refit_tasks::Int
end

"""
    OnlineEntries

The resumable entries for one target, number of chains and settings (see online_entries.jl): `start` (cold start),
`carried` (carried-chart start), `draws` (a chart fitted from carried draws, for `carried`), `step`, `frame` (draws in
a chart's frame, `frame_draws`) and the daily update's `weigh` and `result`, compiled with `bindings` and prepared
natively (`start_prepared`, `carried_prepared`, ...), each with its constant inputs (`start_inputs`, ...); `inputs`
are the step entry's inputs that stay the same on every call but the seeds, `state0` the cold start's state of the
right shapes and `reports0` the empty reports. With the model's `layout`, `entry_inputs` is the entry that gives a
dataset's inputs from its runtime data (online_inputs.jl), compiled with `entry_inputs_bindings` and prepared natively
(`entry_inputs_prepared`, by ReactiveKernels for data of any size); `nothing` without one. With `groups = true`,
`groups` holds the group and coordinate entries; `nothing` without.

Each entry is compiled when it is first read and prepared when it is first run (or its prepared form first read), and
then kept, so entries hold only what their calls need: a compiled entry keeps an example of every value it computes
and a prepared one its own buffers for them, both as large as the chains' store and the learning window for some
(`ENTRY_KINDS` names the parts; `online_entries`' docstring gives the memory). With `prepare = false` (for emission
only) the prepared forms are `nothing`, but for `frame`'s, which `frame_draws` prepares as always.
"""
struct OnlineEntries
    binding_source::Any
    inputs::NamedTuple
    chains::Int
    rows::Int
    memory::NamedTuple
    entry_inputs::Any
    entry_inputs_prepared::Any
    entry_inputs_bindings::Any
    # what every entry is compiled from (`online_entries`' sizes, settings and records), and the parts built so far by
    # `(kind, part)`: `:inputs`, `:compiled` or `:prepared` of an entry kind, `:value` of `state0`, `reports0` and
    # `groups`, and `:binding` for the native functions shared by several entries
    plan::NamedTuple
    built::Dict{Tuple{Symbol,Symbol},Any}
    lock::ReentrantLock
end

default_refit_tasks(E::OnlineEntries) = (s = getfield(E, :binding_source); s isa NativeEntryBindings ? s.refit_tasks : 1)

# The entries' lazily built parts by the property that reads them: `(kind, part)`.
const DRAW_OUTPUTS = (:control, :X0, :numbers, :used)
const SCALED_DRAW_OUTPUTS = (DRAW_OUTPUTS..., :inverse_mass, :frame_sd, :metric_valid, :metric_usable)
const ENTRY_KINDS = (:start, :carried, :draws, :scaled_draws, :frame, :weigh, :result, :step)
const ENTRY_PARTS = merge(
    NamedTuple{ENTRY_KINDS}(map(k -> (k, :compiled), ENTRY_KINDS)),
    NamedTuple{map(k -> Symbol(k, :_prepared), ENTRY_KINDS)}(map(k -> (k, :prepared), ENTRY_KINDS)),
    NamedTuple{map(k -> Symbol(k, :_inputs), filter(!=(:step), ENTRY_KINDS))}(
        map(k -> (k, :inputs), filter(!=(:step), ENTRY_KINDS))),
    (; state0 = (:state0, :value), reports0 = (:reports0, :value), groups = (:groups, :value),
       bindings = (:bindings, :binding)))

function Base.getproperty(E::OnlineEntries, name::Symbol)
    part = get(ENTRY_PARTS, name, nothing)
    part === nothing ? getfield(E, name) : entry_part(E, part...)
end
Base.propertynames(::OnlineEntries, private::Bool = false) =
    (filter(n -> private || !(n in (:binding_source, :plan, :built, :lock)), fieldnames(OnlineEntries))...,
     keys(ENTRY_PARTS)...)

# One part of the entries, built on its first read under the entries' (reentrant) lock: a part may read another.
function entry_part(E::OnlineEntries, kind::Symbol, part::Symbol)
    built = getfield(E, :built)
    lock(getfield(E, :lock)) do
        haskey(built, (kind, part)) && return built[(kind, part)]
        value = build_entry_part(E, kind, Val(part))
        built[(kind, part)] = value
    end
end

# Whether an entry kind has been compiled (a compiled entry is kept, its prepared form too once made).
entry_built(E::OnlineEntries, kind::Symbol, part::Symbol = :compiled) =
    lock(() -> haskey(getfield(E, :built), (kind, part)), getfield(E, :lock))

# An exemplar of the state (`ONLINE_STATE`): its layout and cold-start defaults, for `d` coordinates, `C` chains,
# `J` effects, `p` shared values, a window of `N` rows, `F` flat segments, a chart's control of `L` numbers, a
# store of `K` kept draws a chain and a learning buffer of `learn_slots` columns a chain (`2 settings.segment`).
function online_state_exemplar(d, C, J, p, N, F, L, K, rank = 8; learn_slots::Integer = 10, max_depth::Integer = 10)
    k = min(d, rank)
    z, i, b, M = zeros(C), zeros(Int, C), fill(false, C), zeros(d, C)
    head = (; phase = 0, R = M, F = z, G = M, X = M, LP = z, GX = M, in_chart = fill(true, C), log_step = z, next_t = i, control = zeros(L),
       next_control = zeros(L), uncharted_centre = zeros(d), uncharted_var = ones(d), uncharted_rows = 0,
       inverse_mass = ones(d), metric_directions = zeros(d, k), metric_variances = ones(k),
       WX = zeros(N, d), WGX = zeros(N, d), WS = zeros(N), WLP = zeros(N), WC = zeros(N), wnext = 0,
       wfilled = 0, lp_now = fill(-Inf, C), learning_reference = zeros(C, 4 * p + 1), refit_at = 0.0, in_since = -1.0, ring = zeros(F), losses = 0.0, mark = 0.0, since = -1.0,
       last_move = -1.0, held = 0.0, held_since = 0.0, learned = false, transitions = 0, segments = 0, LX = fill(NaN, d, learn_slots * C),
       LGX = fill(NaN, d, learn_slots * C), LLP = fill(NaN, learn_slots * C), Lcount = i, Lacc = z, Lsteps = i,
       Ldiv = i, learned_at = 0, n_nuts = 0, n_first_step = 0,
       n_model_evaluations = 0, n_divergent = 0, n_kept_divergent = 0, n_kept_nuts = 0, step = z, pool_count = 0.0, metric_since = 0.0,
       step_count = 0.0, step_weight = 0.0, inverse_step = 0.0, pool_log_step = 0.0, step_lag = 0.0, step_since = 0.0,
       own_reports = z, own_steps = z, own_metric_since = z, own_step_since = z, own_start = z, completed = z,
       own_step = z, anchor = 0.0, pool_settled = false, warming = ones(C), pool_change = NaN, pool_error = NaN,
       settled_pooled = z,
       start = i, PR = M, PF = z, PG = M, Pacc = z, Pn = i, Pdiv = b)
    tail = (; ended_round = i, kept = i, kept_divergent = i, records = 0, first_batch = true, rounds = 0, pool_round = 0, counted = b, cut = 0, status = 0, KS = zeros(d, K * C),
       KF = zeros(K * C), kstored = i, kstride = 1, look_mark = 0.0, ess_bulk = NaN, ess_tail = NaN, rhat = NaN,
       low_mass = b, log_mass = fill(NaN, C), log_mass_se = fill(NaN, C), log_mass_ceiling = fill(NaN, C), stopped = false,
       metric_applied = 0)
    merge(head, tree_state_exemplar(d, C, L, k, max_depth), tail)
end

# An exemplar of the reports (`ONLINE_REPORTS`), for `d` coordinates and a kept draws' buffer of `B`.
online_trace_length(numbers) = length(ONLINE_TRACE_FIELDS) + numbers - 7
online_reports_exemplar(d, B, numbers = 7) =
    (; finished = false, progress = 0.0, learning = 0.0, trace = fill(NaN, online_trace_length(numbers)), kept_count = 0,
       kept_X = zeros(d, B), kept_chain = zeros(Int, B), kept_round = zeros(Int, B), kept_acc = zeros(B),
       kept_steps = zeros(Int, B), kept_div = fill(false, B), look_row = fill(NaN, 8))

# Exemplars of every value a helper or a binding computes in the entries, by the name the entries hold it under:
# they give the layouts (ReactiveKernelMethods infers none through a call). `fc` is the record of
# `online_frame_control`, `L` the chart's control's length, `n` the transitions of a segment, `D` the depth limit, `B`
# the kept draws' buffer, `K` the store's kept draws a chain.
# The daily update's weighing (online_daily.jl): the window's `N` rows as the exemplar's number of carried draws.
weigh_hints(d, N) =
    (; X = zeros(d, N), lw0 = zeros(N), lp0 = zeros(N), lp1 = zeros(N), ncarried = 0, ess_prev = 0.0, u = 0.0,
     carried = 0, lr = zeros(N), smoothed = (zeros(N), 0.0), lw_s = zeros(N), khat = 0.0, prior = zeros(N),
     share = 0.0, ess_raw = 0.0, gated = false, ess_carried = 0.0, enough = false,
     pruned = (zeros(N), 0, 0.0), lw = zeros(N), kept = 0, dropped_weight = 0.0, m = 0, count = zeros(N),
     moments = (zeros(d), zeros(d)), mean_c = zeros(d), sd_c = zeros(d))

# The weighing entry alone, for `d` model coordinates and up to `N` carried draws (as `online_entries` builds it, and for
# a host that weighs without the sampler's entries): `(; weigh, weigh_prepared, weigh_inputs, rows)`, which
# `daily_weigh` takes in place of the entries.
function weigh_inputs_of(d::Integer, N::Integer, ess_target::Real)
    daily = PreWarmupHMC.DailySettings()
    (; X = zeros(d, N), lw0 = zeros(N), lp0 = zeros(N), lp1 = zeros(N), ncarried = N, ess_prev = 0.0, u = 0.5,
     ess_target = Float64(ess_target), k_gate = daily.k_gate, gate_share = daily.gate_share, prune = daily.prune,
     chart_rows = daily.chart_rows)
end
function weigh_entry(d::Integer, N::Integer, ess_target::Real; prepare::Bool = true)
    weigh_inputs = weigh_inputs_of(d, N, ess_target)
    weigh = compile_state_transition(online_weigh_phase, online_daily_weigh!, weigh_inputs; hints = weigh_hints(d, N),
                                     outputs = DAILY_WEIGH_OUTPUTS)
    (; weigh, weigh_prepared = prepare ? prepare_julia(weigh) : nothing, weigh_inputs, rows = Int(N))
end

# The exemplars of every local value one entry computes, for compiling it: `kind` is an entry kind (`:start`,
# `:carried`, `:draws`, `:frame`, `:result`, `:step`) or `:groups` for the group and coordinate entries'. Only
# that kind's are made, since some are as large as the window or the chains' store.
function entry_hints(d, C, J, p, N, F, L, n, D, B, K, fc, kind::Symbol, rank, numbers::Integer)
    kind in (:start, :carried, :draws, :scaled_draws, :frame, :result, :step, :groups) || throw(ArgumentError("no entry $kind"))
    v = zeros(d)
    tapes(k, depth) = (zeros(d, k), fill(false, depth, k), zeros((1 << depth) - 1, k), zeros(depth, k))
    # the refit's control and its trace numbers (online_refit_numbers)
    refitted = (zeros(L), zeros(numbers))
    nC, bC, bn = n * C, fill(false, C), fill(false, n * C)
    # the learning buffer: `2n` rows a chain
    sC = 2n * C
    bs = fill(false, sC)
    frame(k) = (zeros(k, d), zeros(k), zeros(k, d))
    k_metric = min(d, rank)
    start() = merge(online_state_exemplar(d, C, J, p, N, F, L, K, rank; learn_slots = 2n, max_depth = D),
                    online_reports_exemplar(d, B, numbers),
                    (; starts = zeros(d, C), C = 0, dim = 0, fc, x0c = v, at = (0.0, v), chains_checked = 0,
                       initial = (v, v, zeros(d, k_metric), ones(k_metric), 0)))
    kind === :start && return start()
    kind === :carried && return merge(start(),
                                      (; carried_control = zeros(L), carried_log_step = zeros(C),
                                         cfc = fc, XT = zeros(C, d), GXT = zeros(C, d), inside = fill(false, C),
                                         sitting = fill(false, C), sits_c = false, finite_c = false, one_X = zeros(1, d),
                                         cinto = frame(C), cand_R = zeros(d, C), cand_F = zeros(C),
                                         cand_G = zeros(d, C), saved_mass = v, saved_valid = fill(false, d),
                                         metric = (v, 0), saved_metric_mass = v))
    # a chart from carried draws: the window's `N` rows as the exemplar's number of draws
    if kind in (:draws, :scaled_draws)
        fit = (; D = zeros(d, N), GD = zeros(d, N), logw = zeros(N), ndraws = 0, w = zeros(N),
                 used = 0, X0 = zeros(d, C), control = zeros(L), numbers = zeros(7), previous = fc,
                 DX = zeros(N, d), DG = zeros(N, d), DC = zeros(N), fit = refitted)
        kind === :draws && return fit
        valid = fill(false, d)
        return merge(fit, (; dim = d, inverse_mass = v, frame_sd = v, metric_valid = valid, metric_usable = 0,
                            anchor = 1, live = zeros(N, d), fc, holds = false, zero_lp = zeros(N), into = frame(N),
                            scales = (v, v, valid)))
    end
    # draws and their gradients in a chart's frame: the window's `N` rows
    kind === :frame && return (; D = zeros(d, N), GD = zeros(d, N), control = zeros(L), fc, DT = zeros(N, d),
                                 GDT = zeros(N, d), holds = false, R = zeros(d, N), G = zeros(d, N),
                                 zero_lp = zeros(N), into = frame(N))
    # the day's result (online_daily.jl): the window's `N` columns, the step's store of `K` draws a chain
    kind === :result && return (; X = zeros(d, N), lw = zeros(N), lpc = zeros(N), ncarried = 0, ess_c = 0.0,
                                  KS = zeros(d, K * C), kstride = 0, counted = fill(false, C), cut = 0, ess_f = 0.0,
                                  carried = 0, got = (zeros(d, N), zeros(N), zeros(N), 0, 0, 0, 0.0),
                                  X_next = zeros(d, N), lw_next = zeros(N), lp_next = zeros(N), n_next = 0, fresh = 0,
                                  fresh_wanted = 0, ess_next = 0.0)
    step = (;
        # search!
        dim = 0, C = 0, charted = false, fc, single_count = 0, no_depth = 0, longest = 0, e = 0.0, seed_c = Int64(0),
        first_c = 0, normals = tapes(1, 0), new_next_t = 0, p0 = v, r0 = v, search_rounds = 0, search_max = 0.0,
        search_min = 0.0, search_floor = 0.0, search_settings = online_search_settings(0.8), found = (0.0, 0),
        tries = 0, new_log_step = 0.0, holds_c = false, charted_c = false, mass_c = v, dirs_c = zeros(d, k_metric),
        # learn!
        threshold = 0.0, acceptance = zeros(C), steps_taken = zeros(Int, C), divergent = 0,
        NX = zeros(sC, d), NGX = zeros(sC, d), NLP = zeros(sC), rc = v, f_c = 0.0, gc = v,
        step_c = 0.0, new_R = v, new_F = 0.0, new_G = v, new_X = v, new_GX = v, new_LP = 0.0,
        new_lp_now = 0.0, edge = 0.0, t_now = 0.0,
        pushed = (zeros(N, d), zeros(N, d), zeros(N), zeros(N), 0, 0, zeros(N), zeros(Int, sC)), learn_dest = zeros(Int, sC), row_chains = zeros(sC), use = bs, evidence = true,
        book = (0.0, bC, bC, false, 0.0, zeros(N), zeros(C)), arrived = bC, inside = bC, most = false, was_most = false, most_since = 0.0, first_in = 0.0,
        w = zeros(N), next_log_step = zeros(C), watched = bs, learn_edge = 0.0,
        row = zeros(online_trace_length(numbers)), taken = false, scored = false, train_w = zeros(N), refit_now = false,
        metric_edge = 0.0, metric_rows = (zeros(N), bs),
        changed_frame = false, metric_changed = false, active_fc = fc,
        watched_frame = frame(sC), updated_metric = (v, zeros(d, k_metric), ones(k_metric), false),
        new_effect = 0.0, new_population = 0.0, previous = fc, fit = refitted,
        new_control = zeros(L), nfc = fc, XT = zeros(C, d),
        GXT = zeros(C, d), into = frame(C), fresh = frame(sC), losses_new = (0.0, 0.0), again = bC, searched = 0,
        fresh_old = frame(sC), losses_old = (0.0, 0.0), selected = (false, false, 0.0, 0.0),
        losses_diag = (0.0, 0.0), worst_new = (0.0, 0.0), worst_old = (0.0, 0.0),
        can_fit = false, window_rows = 0, refit_diagonal = false, uncharted = (v, v),
        moments = zeros(C, 4*p+1), stability = (false, false), shifted = false, stable_test = false,
        loss_now = 0.0, flat = 0.0, ending = (0.0, zeros(F), 0.0, 0.0, 0.0, false, 0.0), n_inside = 0, n_in = 0.0, learning_over = false,
        # learning in rounds: one ended transition's row, the buffer's counts
        slots = 0, one_R = zeros(1, d), one_G = zeros(1, d), one_F = zeros(1),
        mapped_one = (zeros(1, d), zeros(1, d), zeros(1)), LRX = zeros(1, d), LRGX = zeros(1, d), LRLP = zeros(1),
        new_count = 0, new_acc = 0.0, new_steps = 0, new_div = 0, learn_total = 0, per_chain = 0.0,
        # begin!, advance! (one leapfrog step of a tree, online_tree.jl) and land! (an ended transition across a refit)
        pin_control = zeros(L), pin_mass = v, all_U = zeros(d * k_metric), own_control = zeros(L),
        new_PR = v, new_PF = 0.0, new_PG = v, new_Pacc = 0.0, new_Pn = 0, new_Pdiv = false, pin_U = zeros(d * k_metric),
        no_steps = 0, t_c = 0, leaf_count = 0, leaf_variates = tapes(1, D), q_c = v, lp_c = 0.0, g_c = v, im_c = v,
        U_flat = zeros(d * k_metric), S_c = zeros(k_metric), U_c = zeros(d, k_metric), pinned_flag = 0.0,
        leaf_column = 0, pinned = zeros(L), pfc = fc, from_pinned = (zeros(1, d), zeros(1, d), zeros(1)),
        land_X = zeros(1, d), land_GX = zeros(1, d), land_LP = zeros(1), cfc = fc, lands = false, into_now = frame(1),
        tree_hints(d, k_metric, D)...,
        # chains outside the chart
        sitting = bC, sits_c = false, was_in = bC, joined = bC, jfc = fc, into_one = frame(1), member = zeros(C),
        new_own = 0.0, join_round = 0,
        # stream_start!, stream!, step!
        N = 0, bad_step = bC, buf = 0, kept_F = zeros(B), kept_G = zeros(d, B),
        pool = (zeros(C), 0.0, zeros(C), 0.0), first_round = 0, yielded = false, next_batch = 0,
        now_round = 0, next_round = 0, was_warming = zeros(C), done = bC, ended = bC, ended_mask = zeros(C),
        ended_acc = zeros(C), in_bulk_now = zeros(C),
        NamedTuple{POOLED_NAMES}((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, zeros(C), zeros(C), zeros(C), zeros(C), zeros(C),
                                  zeros(C), zeros(C), 0.0, false, zeros(C), 0.0, 0.0, false, zeros(C)))...,
        nobody_arrived = zeros(C), was_settled = false, before = zeros(C), after_round = 0,
        got = 0, new_kept_X = v, new_kept_F = 0.0, new_kept_G = v, new_kept_acc = 0.0, new_kept_steps = 0,
        new_kept_div = false, new_kept = 0, kd_add = (zeros(Int, C), 0), new_step = 0.0, warm_over = false, at_batch = false,
        one_X = zeros(1, d), one_GX = zeros(1, d), one_LP = zeros(1), kstamp = 0.0,
        kpushed = (zeros(N, d), zeros(N, d), zeros(N), zeros(N), 0, 0, zeros(N), zeros(Int, B)),
        firsts = (0, 0.0), which = (bC, 0, 0.0), ffc = fc, RT = zeros(C, d), fpoints = zeros(C, d), kw = zeros(N),
        kprev = fc, kfit = refitted, knew = zeros(L), knfc = fc, ktaken = false, everyone = bC,
        # the store and the look (online_ess.jl)
        store_columns = 0, stored_now = (zeros(Int, K * C), zeros(Int, C), 0), store_source = zeros(Int, K * C),
        due = (false, 0.0), reached = false, lwhich = (bC, 0, 0.0), masses = (zeros(C), zeros(C), zeros(C)),
        admitted = (bC, 0), everyone_counted = bC, everyone_drawn = bC,
        lcounted = bC, lcut = 0, lstored = 0, diag = (0.0, 0.0, 0.0, false),
        rhat_all = 0.0, awhich = (bC, 0), acounted = bC, acut = 0, astored = 0, adiag = (0.0, 0.0, 0.0, false),
        afinite = false, gradients = 0.0, z_agree = 0.0, need = 0.0, agreement = (0.0, false), z_cut = 0.0, reached_b = false,
        # chains in groups: a segment's chains and divergences, a group's stretch of the stream, the
        # coordinator's replay and merge
        chain_div = 0, seg_div = zeros(Int, C), slot = 0, acc_c = 0.0, acc_r = 0.0, step_r = 0.0,
        raw = 0.0, own_c = 0.0, own_now = 0.0, new_w = 0, new_n = 0,
        at = (zeros(C), zeros(C), zeros(C), false, zeros(Int, C)), r_used = zeros(Int, C),
        step_at = zeros(C), order_count = (zeros(Int, B), 0), order = zeros(Int, B), all_ran = false,
        span = 0, r = 0,
        # every point: its chain count, checked
        chains_checked = 0)
    # each point takes the hints of its locals: a name it holds as a parameter takes its input's layout
    hints_for(params) = NamedTuple(k => v for (k, v) in pairs(step) if !(k in params))
    kind === :step ? hints_for(STEP_PARAMS) :
    (; group = hints_for(GROUP_PARAMS), coord = hints_for(COORD_PARAMS))
end

# An exemplar of what a group leaves for the barrier (`GROUP_OUT`), for `d` coordinates, `C` chains and batches of `W`
# rounds (`n` is no longer read: a group's learning rows go to the state's learning buffer).
function online_group_out_exemplar(d, C, n, W)
    sizes = (; d, C, W)
    map(((T, axes),) -> zeros(T, map(axis -> prod(k -> sizes[k], axis), axes)), GROUP_OUT_SIZES)
end
# Each one's element type and, for every axis, the sizes it is the product of.
const GROUP_OUT_SIZES = let per_chain = ((:C,),), per_round = ((:C, :W),), points = ((:d,), (:C, :W))
    (; r_round = (Int, per_round), r_acc = (Float64, per_round), r_step = (Float64, per_round), r_n = (Int, per_chain),
     g_X = (Float64, points), g_F = (Float64, per_round), g_G = (Float64, points), g_round = (Int, per_round),
     g_acc = (Float64, per_round), g_steps = (Int, per_round), g_div = (Bool, per_round), g_n = (Int, per_chain),
     w_div = (Int, per_chain), ran = (Bool, per_chain))
end

# Layout-only `Target` for compiling closed bindings / entries from a model record carrying `(names, effects, form)`
# without triggering native Enzyme preparation on a full `Target(built, plan; cells)`.
function layout_only_target(model::NamedTuple)
    uncalled(args...) = error("layout-only target carries no native closures; pass closed bindings")
    Target(model.names, model.effects, model.form, uncalled, uncalled, uncalled;
           coupled = get(model, :coupled, falses(length(model.effects))),
           centres = PreWarmupHMC.centre_width(model) == 0 ? nothing :
               (; width = PreWarmupHMC.centre_width(model), declared = PreWarmupHMC.centre_declared(model),
                  maximum = PreWarmupHMC.centre_maximum(model), candidates = PreWarmupHMC.centre_candidate_names(model),
                  cells = PreWarmupHMC.centre_cells(model),
                  sites = PreWarmupHMC.centre_sites(model), counts = PreWarmupHMC.centre_counts(model),
                  levels = model_chart_levels(model), values! = uncalled, pullback! = uncalled))
end

# The positions of each level's effects (`centre_levels`) under the model's exemplar data: one level of every effect
# unless the model's `chart_levels` kernel says otherwise.
model_chart_levels(model::NamedTuple) = PreWarmupHMC.centre_level_count(model) == 1 ? [collect(1:length(model.effects))] :
    collect(Vector{Int}, model.chart_levels.prepared(get(model, :data, NamedTuple())))

function PreWarmupHMC.online_entries(@nospecialize(t::Target); chains::Integer,
                                     settings::OnlineSettings = PreWarmupHMC.default_settings(t; chains),
                                     max_depth::Integer = settings.max_depth, rows::Union{Nothing,Integer} = nothing,
                                     memory_limit_bytes = nothing,
                                     family::ChartFamily = PreWarmupHMC.default_family(t), nuts = nothing,
                                     bindings = nothing, data::NamedTuple = NamedTuple(), layout = nothing,
                                     prepare::Bool = true, groups::Bool = false, refit_tasks::Integer = 1)
    refit_tasks >= 1 || throw(ArgumentError("refit_tasks must be at least 1, got $refit_tasks"))
    family = PreWarmupHMC.configured_family(t, family)
    settings.ending === :evidence || throw(ArgumentError("the entries run the warm-up with ending = :evidence"))
    settings.learn in (:bulk, :band) || throw(ArgumentError("settings.learn is $(repr(settings.learn)); :bulk or :band"))
    settings.ess > 0 || throw(ArgumentError("the stream ends when the bulk and tail ESS reach settings.ess > 0"))
    settings.look > 0 || throw(ArgumentError("the stream looks every settings.look > 0 kept draws of the median chain"))
    settings.metric_rank >= 0 || throw(ArgumentError("metric_rank must be nonnegative"))
    K = Int(settings.capacity)
    (K >= 16 && iseven(K)) ||
        throw(ArgumentError("the store holds settings.capacity kept draws a chain, an even number of at least 16"))
    memory = checked_chart_memory(t; chains, settings, family, max_depth, rows, groups, memory_limit_bytes, refit_tasks)
    C, N, F = Int(chains), memory.rows, Int(settings.flat_segments)
    # a thinned store holds at least half its capacity a chain: fewer draws than the ESS asked for could never show it
    C * K >= 2 * settings.ess || throw(ArgumentError("$C chains of at most $K stored kept draws cannot show an ESS of " *
                                                     "$(settings.ess): raise settings.capacity"))
    J, p, d = length(t.effects), length(t.shared), dimension(t)
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    sized = online_inputs_record(effects, shared, form, family, settings)
    default_control = sized.default_control
    L = length(default_control)
    if bindings === nothing
        N >= 0 && F >= 0 || throw(ArgumentError("rows and settings.flat_segments must be nonnegative"))
        nuts isa SegmentOnlineNUTS && nuts.control_length != L && throw(ArgumentError(
            "`nuts` runs on a chart control of $(nuts.control_length) numbers, but $(family)'s is $L: build it with " *
            "segment_online_nuts(t; family) for the same family"))
        nuts isa SegmentOnlineNUTS && nuts.rule !== TREE_RULE && throw(ArgumentError(
            "`nuts` stops by the $(repr(nuts.rule)) rule, but the entries' trees are $(repr(TREE_RULE))'s: build it " *
            "with segment_online_nuts(t; rule = $(repr(TREE_RULE)))"))
        bindings = NativeEntryBindings(t, family, settings, nuts, Int(refit_tasks))
    end
    # the kept draws of a call: up to one a chain in every round of a batch, since the stream yields only at its barriers
    buffer = C * Int(settings.rounds_per_batch)
    fc = online_frame_control(default_control, effects, shared, form, data)
    inputs = (; n_seg = Int(settings.segment), max_depth = Int(max_depth), effects, shared, form, default_control,
              sized.band, sized.bulk_band,
              learn_bulk = settings.learn === :bulk, keep = Float64(settings.keep),
              forget = Float64(settings.forget), target = PreWarmupHMC.online_target(settings.target), gain = ONLINE_GAIN,
              floor_log_step = log(1e-290), flat_segments = F, flat_tol = Float64(settings.flat_tol),
              cap = Int(settings.cap), sized.min_rows, levels = Int(settings.levels),
              refit_growth = Float64(settings.refit_growth),
              tolerance = Float64(settings.tolerance),
              growth = POOLED_STEP_GROWTH, own_gain = POOLED_OWN_GAIN, ess_target = Float64(settings.ess),
              rhat_below = Float64(settings.rhat), look_every = Float64(settings.look),
              rounds_per_batch = Int(settings.rounds_per_batch), buffer, sized.log_first_step,
              ess_carried = 0.0, mean_c = zeros(d), sd_c = ones(d), agree = PreWarmupHMC.DailySettings().agree,
              max_admitted_log_mass_gap = PreWarmupHMC.LOG_MASS_GAP, min_counted = cld(C, 2), defer_thinned = false, stop = false, data)
    entry_inputs, entry_inputs_bindings, entry_inputs_prepared = nothing, nothing, nothing
    if layout !== nothing
        entry_inputs, entry_inputs_bindings = online_inputs_entry(layout, family, settings, data)
        if prepare
            entry_inputs_prepared = online_inputs_prepared(entry_inputs, entry_inputs_bindings)
            got = entry_inputs_prepared(data, Float64(settings.bulk))
            all(k -> isequal(got[k], sized[k]), ONLINE_INPUTS) || throw(ArgumentError(
                "the model's `layout` on the exemplar data gives $(NamedTuple{ONLINE_INPUTS}(got)), but the target's " *
                "inputs are $sized"))
        end
    end
    # Every entry is compiled and prepared from this on its first use (`build_entry_part`), so entries hold only what
    # their calls need.
    plan = (; d, C, J, p, N, F, L, K, buffer, settings.metric_rank, n_seg = Int(settings.segment), max_depth = Int(max_depth),
            rounds_per_batch = Int(settings.rounds_per_batch), levels = Int(settings.levels),
            ess = Float64(settings.ess), effects, shared, form, default_control, min_rows = sized.min_rows, fc, data,
            prepare, groups, numbers = online_refit_numbers(t, family), family, names = copy(t.names))
    OnlineEntries(bindings, inputs, C, N, memory, entry_inputs, entry_inputs_prepared, entry_inputs_bindings, plan,
                  Dict{Tuple{Symbol,Symbol},Any}(), ReentrantLock())
end

# The exemplars of the values one entry computes (`entry_hints`), for the entries' sizes: made for its compilation and
# dropped after it, since a compiled entry keeps its own examples.
plan_hints(q, kind) = entry_hints(q.d, q.C, q.J, q.p, q.N, q.F, q.L, q.n_seg, q.max_depth, q.buffer, q.K, q.fc, kind, q.metric_rank, q.numbers)

# The state of the right shapes, in the order of `ONLINE_STATE`, without running the cold start: what the step and group
# entries are compiled for. The cold start returns a state of exactly this layout.
plan_state(q) = (s = online_state_exemplar(q.d, q.C, q.J, q.p, q.N, q.F, q.L, q.K, q.metric_rank;
                                           learn_slots = 2 * q.n_seg, max_depth = q.max_depth);
                 NamedTuple{ONLINE_STATE}(map(k -> s[k], ONLINE_STATE)))

# An entry's constant inputs.
function build_entry_part(E::OnlineEntries, kind::Symbol, ::Val{:inputs})
    q = getfield(E, :plan)
    (; d, C, N, L, K, F, buffer, effects, shared, form, default_control, data) = q
    kind === :start ? (; X0 = zeros(d, C), rows = N, default_control, effects, shared, form, flat_segments = F,
                        trace_length = online_trace_length(q.numbers), buffer, learn_slots = 2 * q.n_seg, capacity = K,
                        q.metric_rank, fit_initial = true, q.max_depth, data) :
    kind === :carried ? (; X0 = zeros(d, C), control = zeros(L), log_step = zeros(C), saved_mass = ones(d),
                          saved_valid = fill(false, d), rows = N, default_control,
                          effects, shared, form, flat_segments = F, trace_length = online_trace_length(q.numbers), buffer,
                          learn_slots = 2 * q.n_seg, capacity = K, q.metric_rank, q.max_depth, getfield(E, :inputs).bulk_band, data) :
    kind in (:draws, :scaled_draws) ? (; D = zeros(d, N), GD = zeros(d, N), logw = zeros(N), ndraws = N, chains = C, default_control,
                        effects, shared, form, q.min_rows, levels = q.levels, data) :
    kind === :frame ? (; D = zeros(d, N), GD = zeros(d, N), control = zeros(L), effects, shared, form, data) :
    kind === :weigh ? weigh_inputs_of(d, N, q.ess) :
    kind === :result ? (; X = zeros(d, N), lw = fill(-Inf, N), lpc = zeros(N), ncarried = 0, ess_c = 0.0,
                         KS = zeros(d, K * C), kstride = 1, counted = fill(false, C), cut = 0, ess_f = 0.0) :
    kind === :step ? merge((; seeds = collect(Int64, 1:C)), getfield(E, :inputs), plan_state(q),
                           online_reports_exemplar(d, buffer, q.numbers)) :
    throw(ArgumentError("no entry $kind"))
end

# Native bindings are shared by entries. Only the step, groups and an explicit E.bindings need the entire set.
# A caller's bindings (including closed kernels) pass through unchanged, even if supplied for just one entry.
function build_entry_part(E::OnlineEntries, kind::Symbol, ::Val{:binding})
    source = getfield(E, :binding_source)
    source isa NativeEntryBindings || return source
    t, family, settings = source.target, source.family, source.settings
    q = getfield(E, :plan)
    kind === :refit && return (; refit = online_chart_refit(t, family; rows = q.N, settings, data = q.data,
                                                            tasks = source.refit_tasks))
    kind === :maps && return online_chart_maps(t, family; data = q.data, kept = few_kept_maps(q.C, q.n_seg))
    # Both starts evaluate only in the model's own coordinates. This native density ignores its second input.
    kind === :density && return (; vg_model = online_bindings(t).density)
    kind === :bindings || throw(ArgumentError("no binding $kind"))
    vg_model = entry_part(E, :density, :binding).vg_model
    chart = merge(entry_part(E, :maps, :binding), entry_part(E, :refit, :binding))
    # Use the default segment's prepared frame. A supplied segment may belong to another target.
    nuts = source.nuts === nothing ? PreWarmupHMC.segment_online_nuts(t; max_depth = q.max_depth, family) : source.nuts
    frame = source.nuts === nothing ? nuts.frame : online_frame_function(t, family)
    steps = PreWarmupHMC.online_step_methods(q.d, q.C, q.N; settings)
    online_native_bindings(t, nuts, chart, steps; vg_model, frame, L = q.L, rank = min(q.d, q.metric_rank))
end

function frame_bindings(E::OnlineEntries)
    b = entry_part(E, :maps, :binding)
    (; b.frame_rows, b.sits)
end

# An entry compiled with just the bindings it calls.
function build_entry_part(E::OnlineEntries, kind::Symbol, ::Val{:compiled})
    q = getfield(E, :plan)
    hints = kind === :weigh ? weigh_hints(q.d, q.N) : plan_hints(q, kind)
    inputs = entry_part(E, kind, :inputs)
    state = (ONLINE_STATE..., ONLINE_REPORTS...)
    kind === :start ? compile_state_transition(online_start_phase, online_start!, inputs;
                                               bindings = (; vg_model = entry_part(E, :density, :binding).vg_model), hints,
                                               outputs = state) :
    kind === :carried ? compile_state_transition(online_carried_phase, online_carried_start!, inputs;
                                                 bindings = (; vg_model = entry_part(E, :density, :binding).vg_model,
                                                             frame_bindings(E)...),
                                                 hints, outputs = state) :
    kind === :draws ? compile_state_transition(online_draws_phase, online_draws_fit!, inputs;
                                               bindings = (; refit = entry_part(E, :refit, :binding).refit), hints,
                                               outputs = DRAW_OUTPUTS) :
    kind === :scaled_draws ? compile_state_transition(online_draws_phase, online_scaled_draws_fit!, inputs;
                              bindings = (; refit = entry_part(E, :refit, :binding).refit, frame_bindings(E)...),
                              hints, outputs = SCALED_DRAW_OUTPUTS) :
    kind === :frame ? compile_state_transition(online_frame_phase, online_frame_map!, inputs;
                                               bindings = frame_bindings(E),
                                               hints, outputs = (:R, :G, :holds)) :
    kind === :weigh ? compile_state_transition(online_weigh_phase, online_daily_weigh!, inputs;
                                               hints, outputs = DAILY_WEIGH_OUTPUTS) :
    kind === :result ? compile_state_transition(online_result_phase, online_daily_result!, inputs;
                                                hints, outputs = DAILY_RESULT_OUTPUTS) :
    kind === :step ? compile_state_transition(online_step_point, :step!, inputs; bindings = E.bindings, hints,
                                              outputs = state) :
    throw(ArgumentError("no entry $kind"))
end

# An entry prepared natively; `nothing` for entries built with `prepare = false`, but for `frame`, which `frame_draws`
# prepares whenever it is called.
function build_entry_part(E::OnlineEntries, kind::Symbol, ::Val{:prepared})
    getfield(E, :plan).prepare || kind === :frame || return nothing
    entry = entry_part(E, kind, :compiled)
    kind in (:weigh, :result) ? prepare_julia(entry) : prepare_with_data(entry)
end

# A prepared entry `online_entries` returns, refused where the entries only emit.
runnable(prepared) = prepared
runnable(::Nothing) = throw(ArgumentError("these entries were built with `prepare = false` (for emission only); " *
                                          "rebuild with `prepare = true` to run natively"))

# The cold start's state at the origin: run on the prepared start entry, or its layout with `prepare = false`; the
# empty reports, the numbers the cold start returns in them, made without it.
function build_entry_part(E::OnlineEntries, kind::Symbol, ::Val{:value})
    q = getfield(E, :plan)
    kind === :reports0 && return online_reports_exemplar(q.d, q.buffer, q.numbers)
    if kind === :state0
        q.prepare || return plan_state(q)
        return outputs_of(transition!(entry_part(E, :start, :prepared); X0 = zeros(q.d, q.C), q.data), ONLINE_STATE)
    end
    kind === :barrier && return placed_entries(E)
    if kind === :placed
        q.prepare || runnable(nothing)
        entries = entry_part(E, :barrier, :value)
        return (; history = prepare_julia(entries.history),
                coordinate = prepare_julia(entries.coordinate; data = (:data, HISTORY_FIELDS...)))
    end
    if kind === :slices
        return group_slices(entry_part(E, :step, :inputs), E.bindings, q)
    end
    kind === :groups || throw(ArgumentError("no part $kind"))
    q.groups || return nothing
    G = entry_part(E, :slices, :value)
    coordinate = compile_state_transition(online_coord_point, :coordinate!,
        merge(entry_part(E, :step, :inputs), G.out0); bindings = E.bindings, hints = plan_hints(q, :groups).coord,
        outputs = (ONLINE_STATE..., :ran, ONLINE_REPORTS...))
    (; G.group, coordinate, G.per_chain, G.steppers,
     coordinate_prepared = q.prepare ? prepare_with_data(coordinate) : nothing, G.out0, G.group_inputs)
end

# Either coordinator can follow these group stretches. Preparing the chart
# driver should never build the full-state coordinator's workspaces as well.
function group_slices(step_inputs, bindings, q)
    out0 = online_group_out_exemplar(q.d, q.C, q.n_seg, q.rounds_per_batch)
    group_bindings = NamedTuple{GROUP_BINDINGS}(map(k -> bindings[k], GROUP_BINDINGS))
    group_of(C) = online_group_entry(step_inputs, group_bindings, q, C)
    group, group_inputs = group_of(q.C)
    (; group, per_chain = (; inputs = GROUP_SLICED, outputs = GROUP_OUTPUTS),
     steppers = GroupSteppers(C -> prepare_with_data(C == q.C ? group : first(group_of(C))), Dict{Int,Any}(),
                              ReentrantLock(), bindings.advance_frame), out0, group_inputs)
end

# The group entry prepared natively, by the number of chains it steps: a preparation fixes every input's axes. Each is
# made when a group of its size first runs, and then kept. The preparations, and the model's native functions that all
# of them call, work in buffers of their own, so `lock` is held while a group runs. `leaf` is their `advance_frame`.
struct GroupSteppers
    prepare::Any
    prepared::Dict{Int,Any}
    lock::ReentrantLock
    leaf::Any
end
with_stepper(f, s::GroupSteppers, C::Int) =
    lock(() -> f(get!(() -> s.prepare(C), s.prepared, C)), s.lock)

# The group entry compiled for a group of `C` chains with the bindings `group_bindings` (`GROUP_BINDINGS`), and the
# inputs it is compiled for: the step's inputs `step_inputs` and the state of the entries' plan `q` for `C` chains.
function online_group_entry(step_inputs, group_bindings, q, C::Integer)
    sized = merge(q, (; C))
    record = merge(plan_state(sized), online_group_out_exemplar(q.d, C, q.n_seg, q.rounds_per_batch))
    inputs = NamedTuple{(GROUP_FIXED..., GROUP_OUTPUTS...)}(map((GROUP_FIXED..., GROUP_OUTPUTS...)) do k
        k === :seeds ? collect(eltype(step_inputs.seeds), 1:C) : k in GROUP_SLICED ? record[k] : step_inputs[k]
    end)
    entry = compile_state_transition(online_group_point, :group!, inputs; bindings = group_bindings,
                                     hints = plan_hints(sized, :groups).group, outputs = GROUP_OUTPUTS)
    entry, inputs
end

# Steps groups of the chains of entries `E` with the native functions of another `Target` of the same model (a
# replicate: `t.replicate()`), so that groups on several workers can run at once. The groups of one `E` share its native
# functions and run one after another (`online_group`); each worker has its own model, NUTS and chart buffers. A worker
# holds only the group entry, prepared for each size of group it steps: the window, the store and the coordinator stay
# with `E`, so a worker costs what a group's chains cost, not what the entries do. Its groups give `online_group`'s
# parts bit for bit. Used by the chart route of WarmupHMC's quorum sampler (`PreWarmupHMCWarmupHMCExt`).
struct GroupWorker
    steppers::GroupSteppers
end

function group_worker(E::OnlineEntries, @nospecialize(t::Target))
    source = getfield(E, :binding_source)
    q = getfield(E, :plan)
    source isa NativeEntryBindings && source.nuts === nothing || throw(ArgumentError(
        "a group worker builds its own native functions: it needs entries built from a Target, without `bindings` " *
        "or `nuts`"))
    q.groups && q.prepare || throw(ArgumentError(
        "a group worker steps the groups of entries built with `groups = true` and `prepare = true`"))
    dimension(t) == q.d && t.effects == q.effects && t.shared == q.shared && t.form == q.form ||
        throw(ArgumentError("a group worker's target must be a replicate of the entries' target: the same " *
                            "coordinates, effects, shared values and forms"))
    family = source.family
    # as the entries' own bindings (`build_entry_part(E, :bindings, Val(:binding))`), with `t`'s native functions
    nuts = PreWarmupHMC.segment_online_nuts(t; max_depth = q.max_depth, family)
    (; advance_model, advance_frame) = advance_bindings(advance_prepared(nuts, min(q.d, q.metric_rank)), nuts, zeros(q.L))
    maps = online_chart_maps(t, family; data = q.data, kept = few_kept_maps(q.C, q.n_seg))
    bindings = (; variates = native_variates(), advance_model, advance_frame, maps.model_rows, maps.frame_rows, maps.sits)
    step_inputs = entry_part(E, :step, :inputs)
    GroupWorker(GroupSteppers(C -> prepare_with_data(first(online_group_entry(step_inputs, bindings, q, C))),
                              Dict{Int,Any}(), ReentrantLock(), advance_frame))
end

# One group's step on `steppers` (`E`'s own, or a worker's): the inputs cut from `record` for `chains` as
# `online_group_inputs` cuts them, the outputs `GROUP_OUTPUTS`.
function group_step(steppers::GroupSteppers, E::OnlineEntries, seeds, record::NamedTuple, chains; data)
    inputs = online_group_inputs(E, seeds, record, chains; data)
    with_stepper(steppers, length(inputs.seeds)) do prepared
        outputs_of(owning_charts(() -> transition!(prepared; inputs...), steppers.leaf), GROUP_OUTPUTS)
    end
end

# `online_group` on a worker, for `E`'s record.
function worker_group(w::GroupWorker, E::OnlineEntries, seeds::AbstractVector{<:Integer}, record::NamedTuple,
                      chains::AbstractVector{<:Integer}; data::NamedTuple = E.inputs.data)
    online_grouped(E)
    group_step(w.steppers, E, seeds, record, chains; data)
end

# Prepares the worker's group entry for groups of `C` chains, so that its first stretch does not.
prepare_group!(w::GroupWorker, C::Integer) = (with_stepper(_ -> nothing, w.steppers, Int(C)); w)
prepare_group!(E::OnlineEntries, C::Integer) = (with_stepper(_ -> nothing, entry_part(E, :slices, :value).steppers, Int(C)); E)

function PreWarmupHMC.online_entries(model::NamedTuple; chains::Integer,
                                     settings::OnlineSettings = PreWarmupHMC.default_settings(model; chains),
                                     max_depth::Integer = settings.max_depth, rows::Union{Nothing,Integer} = nothing,
                                     memory_limit_bytes = nothing,
                                     family::ChartFamily = PreWarmupHMC.default_family(model), bindings = nothing,
                                     data::NamedTuple = get(model, :data, NamedTuple()), prepare::Bool = true,
                                     groups::Bool = false, refit_tasks::Integer = 1)
    refit_tasks >= 1 || throw(ArgumentError("refit_tasks must be at least 1, got $refit_tasks"))
    t = layout_only_target(model)
    # Freeze the budget before preparing any exemplars in the closed bindings.
    limit = chart_budget(memory_limit_bytes)
    closed = bindings === nothing ?
        PreWarmupHMC.online_closed_bindings(t, model; chains, settings, max_depth, rows, family, data,
                                             memory_limit_bytes = limit, groups, refit_tasks) : bindings
    PreWarmupHMC.online_entries(t; chains, settings, max_depth, rows, family, memory_limit_bytes = limit, bindings = closed, data,
                                layout = get(model, :layout, nothing), prepare, groups, refit_tasks)
end

"""
    online_start(E, X0; metric = nothing, data = E.start_inputs.data) -> state

The start entry: every chain's log density and gradient at its starting point (columns of `X0`, model coordinates)
under `data`, with the initial metric fitted from the finite columns and their gradients.
Pass `metric = stage.metric` to use the first stage's completed draws, including when
some lanes are still travelling. Use the same `metric_rank` in both stages.
"""
function PreWarmupHMC.online_start(E::OnlineEntries, X0::AbstractMatrix; metric = nothing,
                                  data::NamedTuple = E.start_inputs.data)
    runnable(E.start_prepared)
    seed = metric === nothing ? nothing : online_metric_seed(metric, size(X0, 1), E.start_inputs.metric_rank)
    state = outputs_of(transition!(E.start_prepared; X0 = collect(Float64, X0), fit_initial = seed === nothing, data),
                       (ONLINE_STATE..., ONLINE_REPORTS...))
    seed === nothing ? state : merge(state, seed)
end

"""
    carried_start(E, X0, control, log_step = fill(NaN, E.chains); data = E.carried_inputs.data) -> state
    carried_start(E, X0, chart, log_step = fill(NaN, E.chains); data = E.carried_inputs.data) -> state

The carried start entry: validates `control` (or `Chart`, or `nothing` for fallback) on `X0` under `data`, maps the
chains into the carried frame without extra model gradients, and returns a `phase = 2` state ready for
[`online_step`](@ref) (or falls back cleanly to the cold `phase = 0` state on any failure).
"""
function PreWarmupHMC.carried_start(E::OnlineEntries, X0::AbstractMatrix, control::AbstractVector,
                                    log_step::AbstractVector = fill(NaN, E.chains);
                                    data::NamedTuple = E.carried_inputs.data)
    start_with_metric(E, X0, control, log_step, E.carried_inputs.saved_mass, E.carried_inputs.saved_valid, data)
end

function PreWarmupHMC.carried_start(E::OnlineEntries, fit::NamedTuple, log_step = fill(NaN, E.chains);
                                    data::NamedTuple = E.carried_inputs.data)
    haskey(fit, :inverse_mass) || return PreWarmupHMC.carried_start(E, fit.X0, fit.control, log_step; data)
    steps = log_step isa Real ? fill(Float64(log_step), E.chains) : log_step
    start_with_metric(E, fit.X0, fit.control, steps, fit.inverse_mass, fit.metric_valid, data)
end

function start_with_metric(E, X0, control, log_step, saved_mass, saved_valid, data)
    runnable(E.carried_prepared)
    # The emitted entry starts cold from a control of another length; natively its prepared shape cannot take one.
    L = length(E.carried_inputs.control)
    length(control) == L || throw(DimensionMismatch(
        "a carried control of $(length(control)) numbers, but these entries' chart takes $L: a chart for a model of " *
        "another dimension does not fit this one. Fit this model's chart from the carried draws (`draws_start`), or " *
        "pass `nothing` to start cold"))
    length(saved_mass) == length(saved_valid) == size(E.carried_inputs.X0, 1) ||
        throw(DimensionMismatch("the saved metric must have one mass and one validity flag per coordinate"))
    outputs_of(transition!(E.carried_prepared; X0 = collect(Float64, X0), control = collect(Float64, control),
                           log_step = collect(Float64, log_step), saved_mass, saved_valid, data),
               (ONLINE_STATE..., ONLINE_REPORTS...))
end
PreWarmupHMC.carried_start(E::OnlineEntries, X0::AbstractMatrix, control::AbstractVector, log_step::Real;
                           data::NamedTuple = E.carried_inputs.data) =
    PreWarmupHMC.carried_start(E, X0, control, fill(Float64(log_step), E.chains); data)
function PreWarmupHMC.carried_start(E::OnlineEntries, X0::AbstractMatrix, chart::Chart, log_step = fill(NaN, E.chains);
                                    data::NamedTuple = E.carried_inputs.data)
    control = vcat(1.0, chart_vector(chart))
    length(control) == length(E.carried_inputs.control) || throw(ArgumentError(
        "a `Chart` is the effects chart's (`EffectChartFamily`); these entries take a control of " *
        "$(length(E.carried_inputs.control)) numbers"))
    PreWarmupHMC.carried_start(E, X0, control, log_step; data)
end
PreWarmupHMC.carried_start(E::OnlineEntries, X0::AbstractMatrix, ::Nothing, log_step = fill(NaN, E.chains);
                           data::NamedTuple = E.carried_inputs.data) =
    PreWarmupHMC.carried_start(E, X0, zeros(length(E.carried_inputs.control)), log_step; data)

function PreWarmupHMC.draws_chart(E::OnlineEntries, D::AbstractMatrix, GD::AbstractMatrix,
                                  logw::AbstractVector = zeros(size(D, 2));
                                  metric = :unit, data::NamedTuple = E.draws_inputs.data,
                                  tasks::Integer = default_refit_tasks(E))
    tasks >= 1 || throw(ArgumentError("tasks must be at least 1, got $tasks"))
    diagonal = PreWarmupHMC.draws_metric(metric) === :diagonal
    prepared = diagonal ? E.scaled_draws_prepared : E.draws_prepared
    runnable(prepared)
    size(GD) == size(D) || throw(DimensionMismatch("the gradients GD are $(size(GD)), the draws D $(size(D))"))
    length(logw) == size(D, 2) || throw(DimensionMismatch("$(length(logw)) log weights for $(size(D, 2)) draws"))
    d, M, N = size(E.draws_inputs.D, 1), size(D, 2), E.rows
    size(D, 1) == d || throw(DimensionMismatch("the draws have $(size(D, 1)) coordinates, the model $d"))
    M > 0 || throw(ArgumentError("no draws to fit a chart from or to start chains at"))
    M <= N || throw(ArgumentError("$M draws, but the draws entry takes at most the learning window's $N rows: pass a " *
                                  "subset, for instance the columns `round.(Int, range(1, $M; length = $N))`"))
    # the window's shape: the draws first, then padding that weighs 0
    Dp, GDp, lw = zeros(d, N), zeros(d, N), zeros(N)
    Dp[:, 1:M] .= D
    GDp[:, 1:M] .= GD
    lw[1:M] .= logw
    out = task_local_storage(:prewarmuphmc_refit_tasks, Int(tasks)) do
        transition!(prepared; D = Dp, GD = GDp, logw = lw, ndraws = M, data)
    end
    outputs_of(out, diagonal ? SCALED_DRAW_OUTPUTS : DRAW_OUTPUTS)
end

function PreWarmupHMC.daily_weigh(E::Union{OnlineEntries,NamedTuple}, X::AbstractMatrix, lw0::AbstractVector,
                                   lp0::AbstractVector,
                                   lp1::AbstractVector; ess_prev::Real, u::Real = 0.5,
                                   daily::PreWarmupHMC.DailySettings = PreWarmupHMC.DailySettings(),
                                   ess_target::Real = E.weigh_inputs.ess_target)
    runnable(E.weigh_prepared)
    d, M, N = size(E.weigh_inputs.X, 1), size(X, 2), E.rows
    size(X, 1) == d || throw(DimensionMismatch("the carried draws have $(size(X, 1)) coordinates, the model $d"))
    length(lw0) == length(lp0) == length(lp1) == M || throw(DimensionMismatch(
        "$M carried draws, but $(length(lw0)) log weights, $(length(lp0)) values of lp0 and $(length(lp1)) of lp1"))
    M > 0 || throw(ArgumentError("no carried draws to weigh"))
    M <= N || throw(ArgumentError("$M carried draws, but the weighing entry takes at most the learning window's $N " *
                                  "rows: carry fewer (the result's pruning and thinning keep about 2 ESS fresh draws)"))
    0 <= u < 1 || throw(ArgumentError("the resampling offset u is $u; it is in [0, 1)"))
    # the window's shape: the carried draws first, then padding the entry ignores
    Xp, a, b, c = zeros(d, N), zeros(N), zeros(N), zeros(N)
    Xp[:, 1:M] .= X
    a[1:M] .= lw0
    b[1:M] .= lp0
    c[1:M] .= lp1
    out = outputs_of(transition!(E.weigh_prepared; X = Xp, lw0 = a, lp0 = b, lp1 = c, ncarried = M,
                                 ess_prev = Float64(ess_prev), u = Float64(u), ess_target = Float64(ess_target),
                                 daily.k_gate, daily.gate_share, daily.prune, daily.chart_rows), DAILY_WEIGH_OUTPUTS)
    merge(out, (; lw = out.lw[1:M], count = out.count[1:M]))
end

function PreWarmupHMC.daily_result(E::OnlineEntries, X::AbstractMatrix, lp1::AbstractVector, weighed::NamedTuple,
                                    state::Union{NamedTuple,Nothing} = nothing)
    runnable(E.result_prepared)
    d, M, N = size(E.result_inputs.X, 1), size(X, 2), E.rows
    size(X, 1) == d || throw(DimensionMismatch("the carried draws have $(size(X, 1)) coordinates, the model $d"))
    length(lp1) == length(weighed.lw) == M || throw(DimensionMismatch(
        "$M carried draws, but $(length(lp1)) values of lp1 and $(length(weighed.lw)) weights from the weighing"))
    M <= N || throw(ArgumentError("$M carried draws, but the result entry takes at most the window's $N rows"))
    state === nothing && !weighed.enough && throw(ArgumentError(
        "the carried draws count for $(weighed.ess_carried) of the target ESS$(weighed.gated ? " (gated)" : ""): run the " *
        "step entry to the shortfall and pass its final state"))
    Xp, lw, lpc = zeros(d, N), fill(-Inf, N), zeros(N)
    Xp[:, 1:M] .= X
    lw[1:M] .= weighed.lw
    lpc[1:M] .= lp1
    fresh = state === nothing ?
        (; KS = E.result_inputs.KS, kstride = 1, counted = E.result_inputs.counted, cut = 0, ess_f = 0.0) :
        (; KS = state.KS, kstride = Int(state.kstride), counted = collect(Bool, state.counted), cut = Int(state.cut),
           ess_f = (b = Float64(state.ess_bulk); t = Float64(state.ess_tail);
                    isfinite(b) && isfinite(t) ? min(b, t) : throw(ArgumentError(
                        "the fresh run's last look has bulk ESS $b and tail ESS $t; it ended before a look at kept draws"))))
    out = outputs_of(transition!(E.result_prepared; X = Xp, lw, lpc, ncarried = M,
                                 ess_c = Float64(weighed.ess_carried), fresh...), DAILY_RESULT_OUTPUTS)
    n = out.n_next
    sampling = state === nothing ? 0 : online_finished_gradients(state)
    # a day the carried draws are enough fits no chart: its rows cost no gradient
    cost = (; weighing_evaluations = M, chart_gradients = state === nothing ? 0 : count(>(0), weighed.count),
            sampling_gradients = sampling)
    (; X = out.X_next[:, 1:n], lw = out.lw_next[1:n], lp = out.lp_next[1:n], ess = out.ess_next, fresh = out.fresh,
     fresh_wanted = out.fresh_wanted, cost)
end

function PreWarmupHMC.draws_start(E::OnlineEntries, D::AbstractMatrix, GD::AbstractMatrix,
                                  logw::AbstractVector = zeros(size(D, 2));
                                  metric = :diagonal, log_step = fill(NaN, E.chains), data::NamedTuple = E.draws_inputs.data,
                                  tasks::Integer = default_refit_tasks(E))
    fit = PreWarmupHMC.draws_chart(E, D, GD, logw; metric, data, tasks)
    PreWarmupHMC.carried_start(E, fit, log_step; data)
end

function map_frame_draws(E::OnlineEntries, control::AbstractVector, D::AbstractMatrix,
                         GD::Union{AbstractMatrix,Nothing}, data::NamedTuple)
    L = length(E.frame_inputs.control)
    length(control) == L || throw(DimensionMismatch(
        "a control of $(length(control)) numbers, but these entries' chart takes $L: a chart of another family, or " *
        "for a model of another dimension"))
    control[1] == 0 && throw(ArgumentError(
        "the control's flag is 0: it holds no chart (as `draws_chart` returns from fewer usable draws than the " *
        "family's refit needs), so there is no frame to map the draws into"))
    d, N = size(E.frame_inputs.D)
    size(D, 1) == d || throw(DimensionMismatch("the draws have $(size(D, 1)) coordinates, the model $d"))
    M = size(D, 2)
    M > 0 || throw(ArgumentError("no draws to map"))
    if GD !== nothing
        size(GD) == size(D) || throw(DimensionMismatch("the gradients GD are $(size(GD)), the draws D $(size(D))"))
    end
    prepared = E.frame_prepared
    c = collect(Float64, control)
    R, holds = fill(NaN, d, M), true
    G = GD === nothing ? nothing : fill(NaN, d, M)
    zero_GD = GD === nothing ? zeros(d, N) : nothing
    # the window's shape, a batch at a time: the batch's draws first, then copies of its last
    for lo in 1:N:M
        hi = min(lo + N - 1, M)
        len = hi - lo + 1
        Dp = repeat(Float64.(D[:, hi]), 1, N)
        Dp[:, 1:len] .= D[:, lo:hi]
        GDp = if GD === nothing
            zero_GD
        else
            gp = repeat(Float64.(GD[:, hi]), 1, N)
            gp[:, 1:len] .= GD[:, lo:hi]
            gp
        end
        out = outputs_of(transition!(prepared; D = Dp, GD = GDp, control = c, data), (:R, :G, :holds))
        holds &= out.holds
        holds || break
        R[:, lo:hi] .= out.R[:, 1:len]
        if G !== nothing
            G[:, lo:hi] .= out.G[:, 1:len]
        end
    end
    if !holds
        fill!(R, NaN)
        G !== nothing && fill!(G, NaN)
    end
    R, G, holds
end

function PreWarmupHMC.frame_draws(E::OnlineEntries, control::AbstractVector, D::AbstractMatrix;
                                  data::NamedTuple = E.frame_inputs.data)
    R, _, holds = map_frame_draws(E, control, D, nothing, data)
    (; R, holds, condition = holds ? PreWarmupHMC.draws_condition(R) : NaN,
     diagonal_condition = PreWarmupHMC.diagonal_condition(D))
end

function PreWarmupHMC.frame_draws(E::OnlineEntries, control::AbstractVector, D::AbstractMatrix, GD::AbstractMatrix;
                                  data::NamedTuple = E.frame_inputs.data)
    R, G, holds = map_frame_draws(E, control, D, GD, data)
    loss = holds ? PreWarmupHMC.frame_loss(R, G) : fill(NaN, size(R, 1))
    (; R, G, holds, loss)
end

function PreWarmupHMC.frame_draws(E::OnlineEntries, fit::NamedTuple, D::AbstractMatrix, GD::AbstractMatrix;
                                  data::NamedTuple = E.frame_inputs.data)
    haskey(fit, :control) || throw(ArgumentError("expected a chart fit with a `control` field"))
    d = size(E.frame_inputs.D, 1)
    metric = PreWarmupHMC.resolve_frame_loss_metric(d, fit)
    R, G, holds = map_frame_draws(E, fit.control, D, GD, data)
    loss = holds ? online_metric_column_loss(R, G, metric...) : fill(NaN, d)
    (; R, G, holds, loss)
end

"""
    online_step(E, seeds, state; stop = false, defer_thinned = false, data = E.inputs.data, carried = nothing,
                max_admitted_log_mass_gap = 25.0, min_counted = cld(E.chains, 2)) -> (state, reports)

The step entry: from `state` to the next report point, with the chains' `seeds` and runtime model `data`.
"""
function PreWarmupHMC.online_step(E::OnlineEntries, seeds::AbstractVector{<:Integer}, state::NamedTuple;
                                  stop::Bool = false, defer_thinned::Bool = false,
                                  data::NamedTuple = E.inputs.data, carried = nothing, masses...)
    runnable(E.step_prepared)
    # a state from `online_start` or with a call's reports carries its reports; one without takes the empty ones
    record = merge(E.reports0, state)
    names = (ONLINE_STATE..., ONLINE_REPORTS...)
    rule = (; online_carried_rule(E, carried)..., online_mass_rule(E; masses...)...)
    out = owning_charts(E.bindings.advance_frame) do
        transition!(E.step_prepared; seeds = collect(Int64, seeds), defer_thinned, stop, data, rule...,
                    NamedTuple{names}(map(k -> record[k], names))...)
    end
    outputs_of(out, ONLINE_STATE), outputs_of(out, ONLINE_REPORTS)
end

# The daily update's carried draws (rule B), or none: the standard end.
function online_carried_rule(E::OnlineEntries, carried)
    d = length(E.inputs.mean_c)
    rule = carried === nothing ? (; ess_carried = 0.0, mean_c = zeros(d), sd_c = ones(d), agree = E.inputs.agree) :
           (; ess_carried = Float64(carried.ess_carried), mean_c = collect(Float64, carried.mean_c),
              sd_c = collect(Float64, carried.sd_c), agree = Float64(get(carried, :agree, E.inputs.agree)))
    length(rule.mean_c) == length(rule.sd_c) == d || throw(DimensionMismatch(
        "the carried estimate has $(length(rule.mean_c)) means and $(length(rule.sd_c)) standard deviations, the model $d coordinates"))
    rule
end

# Which counted chains a look may leave out for their mass (online_mass.jl).
function online_mass_rule(E::OnlineEntries; max_admitted_log_mass_gap::Real = E.inputs.max_admitted_log_mass_gap,
                          min_counted::Integer = E.inputs.min_counted)
    1 <= min_counted <= E.chains || throw(ArgumentError("min_counted must be in 1:$(E.chains), got $min_counted"))
    (; max_admitted_log_mass_gap = PreWarmupHMC.checked_log_mass_gap(max_admitted_log_mass_gap),
       min_counted = Int(min_counted))
end

# Joining needs just the layout, even when native execution was disabled.
function online_grouped(E::OnlineEntries; prepared = true)
    q = getfield(E, :plan)
    q.groups || throw(ArgumentError(
        "these entries were built without the group entries; rebuild them with `groups = true`"))
    prepared && !q.prepare && runnable(nothing)
    entry_part(E, :slices, :value)
end

# The chains of a group, as the caller names them (their numbers, or a mask over all chains), as their numbers.
function group_chains(E::OnlineEntries, chains::AbstractVector{<:Integer})
    if eltype(chains) === Bool
        length(chains) == E.chains ||
            throw(DimensionMismatch("the mask has $(length(chains)) entries for $(E.chains) chains"))
        return findall(chains)
    end
    all(in(1:E.chains), chains) && allunique(chains) ||
        throw(ArgumentError("a group is distinct chains of 1:$(E.chains), got $chains"))
    collect(Int, chains)
end

# The columns (a vector's entries) that the blocks of `chains` take in an array of `C` blocks, one a chain, along its last
# axis.
function chain_columns(A::AbstractArray, C::Integer, chains)
    width, rest = divrem(size(A, ndims(A)), C)
    rest == 0 || throw(DimensionMismatch("an array of size $(size(A)) holds no equal blocks for $C chains"))
    [(c - 1) * width + j for c in chains for j in 1:width]
end
chain_blocks(A::AbstractVector, C::Integer, chains) = A[chain_columns(A, C, chains)]
chain_blocks(A::AbstractMatrix, C::Integer, chains) = A[:, chain_columns(A, C, chains)]

function PreWarmupHMC.online_group(E::OnlineEntries, seeds::AbstractVector{<:Integer}, record::NamedTuple,
                                   chains::AbstractVector{<:Integer}; data::NamedTuple = E.inputs.data)
    group_step(online_grouped(E).steppers, E, seeds, record, chains; data)
end

# Every input of the group entry for the chains `chains` of `record`, as any host passes them: the blocks of those chains
# (`GROUP_SLICED`), and what every group shares.
function online_group_inputs(E::OnlineEntries, seeds, record::NamedTuple, chains::AbstractVector{<:Integer};
                             data::NamedTuple = E.inputs.data)
    mine = group_chains(E, chains)
    isempty(mine) && throw(ArgumentError("a group needs at least one chain"))
    r = merge(entry_part(E, :slices, :value).out0, record, (; seeds = collect(Int64, seeds), data))
    names = (GROUP_FIXED..., GROUP_OUTPUTS...)
    NamedTuple{names}(map(names) do k
        k in GROUP_SLICED ? chain_blocks(r[k], E.chains, mine) :
        k !== :data && haskey(E.inputs, k) ? E.inputs[k] : r[k]
    end)
end

function PreWarmupHMC.online_join(E::OnlineEntries, record::NamedTuple, parts, groups)
    length(parts) == length(groups) ||
        throw(DimensionMismatch("$(length(parts)) parts for $(length(groups)) groups"))
    chains = map(g -> group_chains(E, g), groups)
    allunique(Iterators.flatten(chains)) || throw(ArgumentError("a chain is in more than one of the groups $chains"))
    # With a full partition each block will be overwritten. Only a partial
    # join needs the original blocks for chains that have not run yet.
    complete = sum(length, chains; init = 0) == E.chains
    r = merge(online_grouped(E; prepared = false).out0, record)
    merge(r, NamedTuple{GROUP_OUTPUTS}(map(GROUP_OUTPUTS) do k
        A = complete ? similar(r[k]) : copy(r[k])
        for (part, mine) in zip(parts, chains)
            block = part[k]
            columns = chain_columns(A, E.chains, mine)
            size(block) == (size(A)[1:end-1]..., length(columns)) || throw(DimensionMismatch(
                "a part's `$k` has size $(size(block)) for $(length(mine)) of $(E.chains) chains, whose array has $(size(A))"))
            A isa AbstractVector ? (A[columns] = block) : (A[:, columns] = block)
        end
        A
    end))
end

function history_entry(inputs)
    ins = NamedTuple{HISTORY_INPUTS}(merge(inputs, (; rows = length(inputs.WS), store_columns = size(inputs.KS, 2))))
    B, L = length(ins.kept_chain), length(ins.LLP)
    hints = (; B, C = length(ins.kept), chains_checked = 0, kept_count = 0, order = zeros(Int, B), learn_dest = zeros(Int, L),
             learn_stamp = 0.0, stream_dest = zeros(Int, B), store_dest = zeros(Int, B), compact = fill(false, B),
             read_window = false, read_store = false, due = (false, 0.0),
             all_ran = false, total = 0, natural = Int[], learning_rows = (zeros(Int, L), 0, 0),
             first_round = 0, next_batch = 0, order_count = (zeros(Int, B), 0), stream_rows = (zeros(Int, B), 0, 0),
             writes = (zeros(Int, B), fill(false, B), zeros(Int, length(ins.kept)), 0))
    compile_state_transition(online_history_point, :history!, ins; hints, outputs = HISTORY_RESULTS)
end

function placed_entries(E)
    q = getfield(E, :plan)
    G = entry_part(E, :slices, :value)
    inputs = merge(entry_part(E, :step, :inputs), G.out0)
    history = history_entry(inputs)
    hints = plan_hints(q, :groups).coord
    extra = (; hints.learn_dest, hints.order)
    coordinate = compile_state_transition(online_placed_point, :coordinate!, merge(inputs, extra);
        bindings = E.bindings, hints = Base.structdiff(hints, extra), outputs = (PLACED_STATE..., :ran, ONLINE_REPORTS...))
    (; G.group, history, coordinate, G.out0, G.per_chain, history_fields = HISTORY_FIELDS,
     group_bindings = NamedTuple{GROUP_BINDINGS}(E.bindings))
end

function PreWarmupHMC.online_barrier_entries(E::OnlineEntries)
    online_grouped(E; prepared = false)
    entry_part(E, :barrier, :value)
end

# One group covering every chain needs neither slicing nor a join. Use the
# same group entry even when no extra workers were requested.
function all_chains(E::OnlineEntries, seeds, record; data = E.inputs.data)
    G = entry_part(E, :slices, :value)
    inputs = NamedTuple{(GROUP_FIXED..., GROUP_OUTPUTS...)}(merge(G.out0, record, E.inputs, (; seeds = collect(Int64, seeds), data)))
    with_stepper(G.steppers, E.chains) do prepared
        owning_charts(() -> transition!(prepared; inputs...), G.steppers.leaf)
    end
end

# The driver owns the histories throughout a run. It applies the batch in
# completion order, including repeated writes to the same slot on wrap.
function apply_window!(s, dest, X, G, LP, stamp, chain, count, order)
    for i in 1:count
        j = dest[i]
        j == 0 && continue
        b = order[i]
        for k in axes(X, 1)
            s.WX[j, k] = X[k, b]
            s.WGX[j, k] = G[k, b]
        end
        s.WS[j] = stamp
        s.WLP[j] = LP[b]
        s.WC[j] = chain[i]
    end
end

function apply_history!(s, writes)
    if writes.learn_stamp > 0
        L, C = length(s.LLP), length(s.kept)
        apply_window!(s, writes.learn_dest, s.LX, s.LGX, s.LLP, writes.learn_stamp,
                      online_row_chains(div(L, C), C), L, 1:L)
    elseif writes.kept_count > 0
        apply_window!(s, writes.stream_dest, s.g_X, s.g_G, s.g_F, 1.0, writes.kept_chain,
                      writes.kept_count, writes.order)
        online_store_apply!(s.KS, s.KF, s.kstored, writes.store_dest, writes.compact, s.g_X, s.g_F, writes.order,
                            writes.kept_chain, writes.kept_count)
    end
    nothing
end

# RKM borrows the histories as data and consequently allows their axes
# to vary. Reject an incompatible checkpoint before the first write.
function check_histories(E, r)
    q = getfield(E, :plan)
    size(r.KS) == (q.d, q.K * q.C) && size(r.KF) == (q.K * q.C,) ||
        throw(DimensionMismatch("saved-draw store does not fit the entries' dimension, capacity and chains"))
    size(r.WX) == size(r.WGX) == (q.N, q.d) && size(r.WS) == size(r.WLP) == size(r.WC) == (q.N,) ||
        throw(DimensionMismatch("rolling window does not fit the entries' dimension and row count"))
    if entry_built(E, :state0, :value) && any(k -> r[k] === E.state0[k], HISTORY_FIELDS)
        throw(ArgumentError("the entries own E.state0; start with online_start or a private copy"))
    end
    nothing
end

function reset_window!(r, phase)
    if r.phase < 3 && phase == 3
        # The stream starts with an empty window. Clear it once, after
        # learning's final refit, including slots which are no longer live.
        for k in (:WX, :WGX, :WS, :WLP, :WC)
            fill!(r[k], 0.0)
        end
    end
    nothing
end

# Consume the caller's histories and borrow the other arrays from RKM's
# alternating buffers. Read each report and serialize any checkpoint
# before stepping again.
function coordinate_owned!(E::OnlineEntries, seeds, record; stop = false, defer_thinned = false,
                           data = E.inputs.data, carried = nothing, masses...)
    G = entry_part(E, :slices, :value)
    prepared = entry_part(E, :placed, :value)
    r = merge(E.reports0, G.out0, record)
    check_histories(E, r)
    length(seeds) == E.chains || throw(DimensionMismatch("expected $(E.chains) seeds"))
    rule = (; online_carried_rule(E, carried)..., online_mass_rule(E; masses...)...)
    inputs = NamedTuple{HISTORY_INPUTS}(merge(E.inputs, r, (; stop, rows = length(r.WS), store_columns = size(r.KS, 2))))
    writes = transition!(prepared.history; inputs...)
    apply_history!(r, writes)
    names = (ONLINE_STATE..., GROUP_OUT..., ONLINE_REPORTS..., :learn_dest, :order)
    updated = NamedTuple{names}(merge(r, writes))
    out = transition!(prepared.coordinate; seeds = collect(Int64, seeds), defer_thinned, stop, data, rule..., updated...)
    reset_window!(r, out.phase)
    merge(r, out), NamedTuple{ONLINE_REPORTS}(out)
end

function PreWarmupHMC.online_coordinate!(E::OnlineEntries, seeds::AbstractVector{<:Integer}, record::NamedTuple;
                                         kwargs...)
    online_grouped(E)
    coordinate_owned!(E, seeds, record; kwargs...)
end

function PreWarmupHMC.online_step!(E::OnlineEntries, seeds::AbstractVector{<:Integer}, state::NamedTuple;
                                   stop::Bool = false, defer_thinned::Bool = false,
                                   data::NamedTuple = E.inputs.data, carried = nothing, masses...)
    getfield(E, :plan).prepare || runnable(nothing)
    length(seeds) == E.chains || throw(DimensionMismatch("expected $(E.chains) seeds"))
    if !stop && state.phase != 4
        if state.phase == 0 || state.phase == 2
            state, _ = coordinate_owned!(E, seeds, state; data, carried, masses...)
        end
        state = merge(state, all_chains(E, seeds, state; data))
    end
    record, reports = coordinate_owned!(E, seeds, state; stop, defer_thinned, data, carried, masses...)
    NamedTuple{ONLINE_STATE}(record), reports
end

function PreWarmupHMC.online_coordinate(E::OnlineEntries, seeds::AbstractVector{<:Integer}, record::NamedTuple;
                                        stop::Bool = false, defer_thinned::Bool = false,
                                        data::NamedTuple = E.inputs.data, carried = nothing, masses...)
    G = online_grouped(E)
    r = merge(E.reports0, G.out0, record)
    names = (ONLINE_STATE..., GROUP_OUT..., ONLINE_REPORTS...)
    out = transition!(E.groups.coordinate_prepared; seeds = collect(Int64, seeds), defer_thinned, stop, data,
                      online_carried_rule(E, carried)..., online_mass_rule(E; masses...)..., NamedTuple{names}(map(k -> r[k], names))...)
    reports = outputs_of(out, ONLINE_REPORTS)
    merge(r, outputs_of(out, (ONLINE_STATE..., :ran)), reports), reports
end

"""
    online_entry_inputs(t, settings; data = NamedTuple(), family = default_family(t)) -> (; start, carried, step)
    online_entry_inputs(model, settings; data = model.data, family = default_family(model)) -> (; start, carried, step)
    online_entry_inputs(E; data = E.inputs.data, bulk = E.entry_inputs.inputs.bulk) -> (; start, carried, step)

The dataset- and dimension-dependent fixed inputs of `online_start`, `carried_start` and `online_step` (`effects`,
`shared`, `form`, `default_control`, `data`, plus `band`, `bulk_band`, `min_rows`, `log_first_step` for `step`), the
chart family's `default_control` and `min_rows`: for a target `t` its own; for a model record with a `layout` (as from
`online_rkppl_model`) the inputs entry's (online_inputs.jl) under `data` and `settings.bulk`, as for entries `E` built
with one under `data` and `bulk` (by default the settings' `bulk` the entries were built with); for a model record
without, its `effects` and `form`.
"""
function PreWarmupHMC.online_entry_inputs(@nospecialize(t::Target), settings::OnlineSettings;
                                          data::NamedTuple = NamedTuple(),
                                          family::ChartFamily = PreWarmupHMC.default_family(t))
    family = PreWarmupHMC.configured_family(t, family)
    online_entry_inputs_of(online_inputs_record(t.effects, t.shared, t.form, family, settings), data)
end
function PreWarmupHMC.online_entry_inputs(model::NamedTuple, settings::OnlineSettings;
                                          data::NamedTuple = get(model, :data, NamedTuple()),
                                          family::ChartFamily = PreWarmupHMC.default_family(model))
    family = PreWarmupHMC.configured_family(model, family)
    layout = get(model, :layout, nothing)
    if layout === nothing
        # online_rkppl_model leaves `layout` empty where a cell owns part of an entry that moves with the data
        hasproperty(model, :layout) && !isequal(data, get(model, :data, NamedTuple())) && throw(ArgumentError(
            "this model has no layout for runtime data (a cell owns part of a ReactiveKernelsPPL layout entry whose " *
            "place depends on the data): build the model on this dataset's plan for its inputs"))
        return PreWarmupHMC.online_entry_inputs(layout_only_target(model), settings; data, family)
    end
    entry, bindings = online_inputs_entry(layout, family, settings, data)
    online_entry_inputs_of(online_inputs_prepared(entry, bindings)(data, Float64(settings.bulk)), data)
end
function PreWarmupHMC.online_entry_inputs(E::OnlineEntries; data::NamedTuple = E.inputs.data,
                                          bulk::Real = E.entry_inputs === nothing ? NaN : E.entry_inputs.inputs.bulk)
    E.entry_inputs === nothing && throw(ArgumentError(
        "these entries were built without the model's `layout`, so they have no inputs entry; build them from a model " *
        "record with one (`online_rkppl_model`) or pass `layout` to `online_entries`"))
    prepared = E.entry_inputs_prepared === nothing ? online_inputs_prepared(E.entry_inputs, E.entry_inputs_bindings) :
               E.entry_inputs_prepared
    online_entry_inputs_of(prepared(data, Float64(bulk)), data)
end

# ------------------------------------------------------------------------------------------------ closed bindings

# A method resolved as one ReactiveKernels kernel, bound as a pure kernel that takes `have` in order and gives its
# outputs as one record.
function closed(method, bindings, have, outputs)
    Tuple(method.program.inputs) == have ||
        throw(ArgumentError("the entries call this method with $(have), but it takes $(Tuple(method.program.inputs))"))
    tupled(ReactiveKernelMethods.resolved_kernel(method; bindings, outputs), have, outputs)
end

# A kernel whose one result is a record of `outputs` (a resolved method's), as a pure kernel giving them as a tuple
# in that order (the entries read a binding's result by position); one output stays bare.
tupled(K, have, outputs) = closed_call(:online_closed, K, have, outputs)
tupled(K, have, ::Symbol) = PureKernel(K; have, want = :result)

# A kernel whose one result is a record of `outputs` (as `tupled` makes it), called with the entries' record
# (`online_frame_control`) in the place of its argument `control`, which takes the chart family's own record: that is
# `unpack(control, FRAME_FIELDS...)` of the entries' record, made once per call.
unpacking(K, have, outputs, unpack) =
    closed_call(:online_unpacking, K, have, outputs; args = map(h -> h === :control ? :family_control : h, have),
                before = (:(family_control = $unpack(control.control, $((:(control.$f) for f in FRAME_FIELDS)...))),))

# The one-step NUTS `K` (`ADVANCE_ARGUMENTS`) as the entries call it (`LEAF_ARGUMENTS`): its `control` is made from chain
# `chain`'s column of the pinned ones by `record`, the entries' own (`online_frame_control`) or the family's `unpack`.
leaf_kernel(K, record) =
    closed_call(:online_leaf, K, LEAF_ARGUMENTS, ADVANCE_RESULT; args = ADVANCE_ARGUMENTS,
                before = (:(pinned_control = online_column(pinned, chain)),
                          :(control = $record(pinned_control, $(FRAME_FIELDS...)))))

# Adapt a model kernel `k` to accept a trailing `data` input when the caller passed a legacy data-free kernel
# (`has_data == false` and `k.have` omits `:data`).
function adapt_data_kernel(k::PureKernel, expected_have::Tuple, has_data::Bool, role::Symbol)
    k.have == expected_have && return k
    short_have = expected_have[1:end-1]
    if k.have == short_have
        has_data && throw(ArgumentError(
            "`model.$role` takes $(k.have), which has no trailing `:data` input, but `data` is non-empty"))
        wants = k.want isa Symbol ? (k.want,) : k.want
        sub = RuntimeValue(Symbol(:online_legacy_kernel_, role),
                           ReactiveKernels.extract(k.spec; have = short_have, want = wants))
        outputs = k.want isa Symbol ? k.want : Expr(:tuple, k.want...)
        return closed_kernel(Symbol(:online_legacy_wrap_, role), expected_have,
                             Any[:($outputs = $sub($(short_have...)))]; k.want)
    end
    throw(ArgumentError("`model.$role` must have inputs $(expected_have)" *
                        (has_data ? "" : " (or data-free $(short_have))") * ", got $(k.have)"))
end

# The model's density `(x, data) -> (lp, gx)` as a target `(position, control) -> (logdensity, gradient)` reading
# `control.data` (so callers do not need to duplicate `model.target` beside `model.density`).
function closed_model_target(density::PureKernel)
    density.have == (:x, :data) || throw(ArgumentError(
        "`model.density` must have inputs `(:x, :data)`, got $(density.have)"))
    density.want isa Tuple && length(density.want) == 2 || throw(ArgumentError(
        "`model.density` must return two outputs `(lp, gx)`, got $(density.want)"))
    sub = RuntimeValue(:online_density_kernel,
                       ReactiveKernels.extract(density.spec; have = (:x, :data), want = density.want))
    closed_kernel(:online_model_target, (:position, :control),
                  Any[:((logdensity, gradient) = $sub(position, control.data))]; want = (:logdensity, :gradient))
end

# The frame density of `frame` (a chart family's frame method, its inputs the position and then fields of the family's
# record, by name) as a target `(position, control) -> (logdensity, gradient)` whose control is that record
# (`online_effect_record`, `few_record`), the runtime `data` among its fields.
function closed_frame_target(frame, bindings)
    K = ReactiveKernelMethods.resolved_kernel(frame; bindings, outputs = (:f, :g))
    fields = Tuple(frame.program.inputs)[2:end]               # after the position, the chart record's fields by name
    closed_call(:online_frame_target, K, (:position, :control), (:f, :g); want = (:logdensity, :gradient),
                args = (:position, (:(control.$f) for f in fields)...))
end

"""
    online_closed_bindings(t, model; chains, settings, max_depth, rows, family = default_family(t),
                           data = get(model, :data, NamedTuple())) -> NamedTuple
    online_closed_bindings(model; chains, settings, max_depth, rows, family = default_family(model),
                           data = get(model, :data, NamedTuple())) -> NamedTuple

The entries' bindings as ReactiveKernels kernels throughout, for a target whose model is written as graphs: `model`
holds `density`, `prior`, `pullback`, `prior_rows` and `pullback_rows` as pure kernels taking a trailing `data` record
(or omitting `data` when `data === NamedTuple()`; see bench/online_cpp_check.jl), plus optionally `target` (a pure
kernel `(position, control) -> (logdensity, gradient)`; when omitted, derived from `density(position, control.data)`).
The chart's bindings are the chart family's (`online_closed_chart_bindings`, given the model's kernels as they take
`data`); pass the same `family` to `online_entries`. With these the entries emit to portable C++.
"""
function PreWarmupHMC.online_closed_bindings(@nospecialize(t::Target), model; chains::Integer,
                                             settings::OnlineSettings = PreWarmupHMC.default_settings(t; chains),
                                             max_depth::Integer = settings.max_depth, rows::Union{Nothing,Integer} = nothing,
                                             memory_limit_bytes = nothing, groups::Bool = false, refit_tasks::Integer = 1,
                                             family::ChartFamily = PreWarmupHMC.default_family(t),
                                             data::NamedTuple = get(model, :data, NamedTuple()))
    family = PreWarmupHMC.configured_family(t, family)
    memory = checked_chart_memory(t; chains, settings, family, max_depth, rows, groups, memory_limit_bytes, refit_tasks)
    C, N, F = Int(chains), memory.rows, Int(settings.flat_segments)
    J, p, d = length(t.effects), length(t.shared), dimension(t)
    effects, shared, form = collect(Int, t.effects), collect(Int, t.shared), collect(Float64, t.form)
    has_data = !isempty(data)
    density = adapt_data_kernel(model.density, (:x, :data), has_data, :density)
    prior = adapt_data_kernel(model.prior, (:q, :data), has_data, :prior)
    pullback = adapt_data_kernel(model.pullback, (:q, :cmu, :cls, :clambda, :data), has_data, :pullback)
    prior_rows = adapt_data_kernel(model.prior_rows, (:X, :data), has_data, :prior_rows)
    pullback_rows = adapt_data_kernel(model.pullback_rows, (:X, :CMU, :CLS, :CL, :data), has_data, :pullback_rows)
    kernels = (; density, prior, pullback, prior_rows, pullback_rows, few_feature_kernels(t, model, has_data)...)
    chart = online_closed_chart_bindings(t, family, kernels; rows = N, settings, data)
    steps = PreWarmupHMC.online_step_methods(d, C, N; settings, prepare = false)
    vg_model = hasproperty(model, :target) ? model.target : closed_model_target(density)
    # the entries' record, which the model's target takes (reading only its `data`), and the family's, which the
    # frame's takes
    fc = online_frame_control(online_default_control(t, family), effects, shared, form, data)
    unpack = called(chart.unpack)
    # The one-step NUTS's portable entry (ReactiveKernelMethods' `nuts_advance_kernel`, online_tree.jl): one leapfrog
    # step of a chain's tree a call. Its result is one record; the entries read it as a tuple, so `tupled` wraps the
    # kernel's specification.
    settings.metric_rank >= 0 || throw(ArgumentError("metric_rank must be nonnegative"))
    rank = min(d, settings.metric_rank)
    function advance(target, control)
        K = nuts_advance_kernel(; value_and_gradient = target, rule = TREE_RULE, metric = :lowrank,
                                variates = nuts_variates(0, 1, 1, d, max_depth), position = zeros(d), logdensity = 0.0,
                                gradient = zeros(d), step_size = 0.1, inverse_mass = ones(d), control,
                                max_depth = Int(max_depth), divergence_threshold = 1000.0,
                                metric_directions = zeros(d, rank), metric_variances = ones(rank))
        K.have == ADVANCE_ARGUMENTS || throw(ArgumentError(
            "the entries' leapfrog step (`leaf_kernel`) calls the one-step NUTS with $(ADVANCE_ARGUMENTS), but it takes $(K.have)"))
        K.spec
    end
    # The step-size search's portable entry (`nuts_step_size_search_kernel`), its result read as a tuple likewise.
    search(target, control) = online_search_kernel(target, d, control, rank).spec
    variates = nuts_variates_kernel()
    (; variates,
       advance_model = leaf_kernel(advance(vg_model, fc), :online_frame_control),
       advance_frame = leaf_kernel(advance(chart.vg_frame, chart.record), unpack),
       search_model = tupled(search(vg_model, fc), SEARCH_ARGUMENTS, SEARCH_FOUND),
       search_frame = unpacking(search(chart.vg_frame, chart.record), SEARCH_ARGUMENTS, SEARCH_FOUND, unpack),
       vg_model, vg_frame = unpacking(chart.vg_frame.spec, (:position, :control), (:logdensity, :gradient), unpack),
       chart.model_rows, chart.frame_rows, chart.sits, chart.model_points, chart.refit,
       metric_fit = closed_metric_fit(chart.frame_rows, N),
       book_segment = closed(steps.segment, NamedTuple(), (:lp_now, :acceptance, :log_step, :S, :LP, :now, :in_since,
                             :evidence, :keep, :forget, :band, :bulk_band, :target, :gain, :floor_log_step,
                             :learn_bulk), SEGMENT_OUTPUTS),
       book_end = closed(steps.ending, NamedTuple(), (:transitions, :most, :was_most, :n_in, :taken, :loss, :in_since,
                         :ring, :losses, :mark, :since, :last_move, :held, :held_since, :flat_segments, :flat_tol),
                         END_OUTPUTS),
       book_pooled = closed(steps.pooled, NamedTuple(), (:ended, :acceptance, :step, :count, :metric_since,
                            :step_count, :step_weight, :inverse_step, :log_step, :step_lag, :step_since, :own_reports,
                            :own_steps, :own_metric_since, :own_step_since, :own_start, :completed, :own_step, :anchor,
                            :pool_settled, :warming, :arrived, :member, :own_gain, :tolerance, :target, :growth), POOLED_OUTPUTS))
end

PreWarmupHMC.online_closed_bindings(model::NamedTuple; chains::Integer,
                                    settings::OnlineSettings = PreWarmupHMC.default_settings(model; chains),
                                    max_depth::Integer = settings.max_depth, rows::Union{Nothing,Integer} = nothing,
                                    memory_limit_bytes = nothing, groups::Bool = false, refit_tasks::Integer = 1,
                                    family::ChartFamily = PreWarmupHMC.default_family(model),
                                    data::NamedTuple = get(model, :data, NamedTuple())) =
    PreWarmupHMC.online_closed_bindings(layout_only_target(model), model; chains, settings, max_depth, rows, family,
                                        data, memory_limit_bytes, groups, refit_tasks)
