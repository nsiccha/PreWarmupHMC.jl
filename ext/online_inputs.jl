# The entry that gives a dataset's inputs (`online_inputs`): what `online_start`, `carried_start` and `online_step`
# take that follows from the dataset, computed from its runtime `data` and the settings' `bulk` alone, so that one
# compiled C++ or WebAssembly module serves a series whose dimension and cells differ from the exemplar's it was
# emitted with, at any `bulk`. It is a free update (as the start entry, online_entries.jl) whose result is the record
# `ONLINE_INPUTS`, with two bindings:
#
#   layout(data) -> (effects, shared, form)     where the effects and the shared values are under `data`, and each
#                                                effect's form: the model record's `layout` (online_rkppl_model derives
#                                                it from ReactiveKernelsPPL's layout)
#   sizes(J, p, bulk) -> (default_control, min_rows, band, bulk_band, log_first_step)
#                                                the chart family's rule (`online_chart_rule`, online_family.jl), the
#                                                family's numbers written into it, and `online_sized`
#                                                (`online_sizes_kernel`)
#
# `online_entry_inputs` gives the same numbers natively from the same @traceable functions: for a model record with a
# layout or for entries it runs this kernel itself.

const ONLINE_INPUTS = (:effects, :shared, :form, :default_control, :band, :bulk_band, :min_rows, :log_first_step)

# The step's numbers from the target's dimension `d` and the settings' `bulk`: the band of the log density a chain has
# arrived within (`arrival_band`, src/online/stepsize.jl), the bulk's (`bulk sqrt(d / 2)`, `in_bulk`) and the first
# step size's log (`log(8 d^-1/4)`, src/online/warmup.jl). The power is a Float64's: ReactiveKernels translates no
# integer one, and Julia's value is the same.
@traceable function online_sized(d, bulk)
    x = 1.0 * d
    (50.0 + 10.0 * d, bulk * sqrt(d / 2), log(8.0 * x^-0.25))
end

@kernel online_inputs_phase(data) = begin
    given = 1
end

@kernel online_inputs!(s, bulk) = begin
    data = s.data
    lay = layout(data)
    effects = lay[1]
    shared = lay[2]
    form = lay[3]
    J = length(effects)
    p = length(shared)
    sz = sizes(J, p, bulk)
    default_control = sz[1]
    min_rows = sz[2]
    band = sz[3]
    bulk_band = sz[4]
    log_first_step = sz[5]
    return effects, shared, form, default_control, band, bulk_band, min_rows, log_first_step
end

# The binding `sizes` of the inputs entry for a chart family, the family's numbers written into the kernel; the
# settings' `bulk` is its input.
function online_sizes_kernel(family::ChartFamily)
    rule, constants = online_chart_rule(family)
    name = gensym(:online_sizes)
    Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $name(J, p, bulk) = begin
        rules = $(nameof(rule))(J, p, $(constants...))
        default_control = rules[1]
        min_rows = rules[2]
        sized = online_sized(J + p, bulk)
        band = sized[1]
        bulk_band = sized[2]
        log_first_step = sized[3]
    end))
    PureKernel(getfield(@__MODULE__, name); have = (:J, :p, :bulk),
               want = (:default_control, :min_rows, :band, :bulk_band, :log_first_step))
end

# The inputs entry for a model's `layout` (a pure kernel `data -> (effects, shared, form)`) and a chart family,
# compiled on the exemplar `data` and the settings' `bulk` (`entry.inputs`, the inputs a call leaves out), and its
# bindings.
function online_inputs_entry(layout::PureKernel, family::ChartFamily, settings::OnlineSettings, data::NamedTuple)
    layout.have == (:data,) && layout.want == (:effects, :shared, :form) || throw(ArgumentError(
        "a model's `layout` is a pure kernel `data -> (effects, shared, form)`; got $(layout.have) -> $(layout.want)"))
    bindings = (; layout, sizes = online_sizes_kernel(family))
    # the locals' exemplars, the exemplar's own (no size is written into the entry)
    r = online_inputs_record(Base.invokelatest(layout.prepared, data)..., family, settings)
    hints = (; lay = (r.effects, r.shared, r.form), r.effects, r.shared, r.form, J = 0, p = 0,
               sz = (r.default_control, r.min_rows, r.band, r.bulk_band, r.log_first_step), r.default_control,
               r.min_rows, r.band, r.bulk_band, r.log_first_step)
    entry = compile_state_transition(online_inputs_phase, online_inputs!, (; data, bulk = Float64(settings.bulk));
                                     bindings, hints, outputs = ONLINE_INPUTS)
    entry, bindings
end

# The inputs entry natively, as the kernel it emits: `prepared(data, bulk)` gives the record `ONLINE_INPUTS` for any
# `data` and `bulk`.
online_inputs_prepared(entry, bindings) =
    ReactiveKernels.prepare(ReactiveKernelMethods.resolved_kernel(entry; bindings))

# The three entries' inputs (`online_entry_inputs`) from the record `ONLINE_INPUTS` and the runtime data.
function online_entry_inputs_of(r, data::NamedTuple)
    start = (; r.default_control, r.effects, r.shared, r.form, data)
    step = (; r.effects, r.shared, r.form, r.default_control, r.band, r.bulk_band, r.min_rows, r.log_first_step, data)
    (; start, carried = merge((; r.bulk_band), start), step)
end

# The record `ONLINE_INPUTS` natively from a layout, by the same @traceable functions as the entry's.
function online_inputs_record(effects, shared, form, family::ChartFamily, settings::OnlineSettings)
    J, p = length(effects), length(shared)
    default_control, min_rows = online_chart_sizes(family, J, p)
    band, bulk_band, log_first_step = online_sized(J + p, Float64(settings.bulk))
    (; effects = collect(Int, effects), shared = collect(Int, shared), form = collect(Float64, form), default_control,
       band, bulk_band, min_rows, log_first_step)
end
