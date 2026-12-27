# The browser module of the resumable entries (`online_wasm_sources`): which entries it has with which bindings, the
# inputs that stay the same from call to call, and what a page needs to read the outputs.

using ReactiveKernelMethods: packed_layout, wasm_sources, resolved_kernel

# The parts of a chart's control in packing order with their shapes, as `packed_layout` takes them, from `control`, any
# control of the family for `J` effects and `p` shared values.
online_control_parts(::EffectChartFamily, control, J, p) =
    (; flag = (), d = (J,), beta = (J, p), rho = (J,), m = (p,), L = (p, p))
# `few_control_pack_features`' order. The two header numbers are there only for a chart with centre features.
function online_control_parts(::FewChartFamily, control, J, p)
    F = few_width_of(control, J, p)
    header = F == 0 ? (;) : (; feature_flag = (), feature_count = ())
    (; flag = (), header..., dl = (J,), UF = (J, few_directions_of(control, J, p)), e = (J,),
     B = (few_slope_rows(J, p), few_predictors(J, p)), DF = (J, F), m = (p,), Lp = (p, few_factor_columns(p)))
end

function online_control_layout(E::OnlineEntries)
    (; family, default_control, J, p) = getfield(E, :plan)
    layout = packed_layout(online_control_parts(family, default_control, J, p))
    layout.length == length(default_control) || error("the layout of $(nameof(typeof(family)))'s control has " *
        "$(layout.length) numbers, the control $(length(default_control))")
    layout
end

# A learning segment's row of the trace: its named numbers, then the refit's picks among the centre candidates.
function online_trace_layout(E::OnlineEntries)
    picks = getfield(E, :plan).numbers - 7
    fields = NamedTuple{Symbol.(ONLINE_TRACE_FIELDS)}(map(_ -> (), ONLINE_TRACE_FIELDS))
    packed_layout(picks == 0 ? fields : (; fields..., centre_picks = (picks,)))
end

# The module's entries: `(name, compiled entry, its bindings)`.
function online_module_entries(E::OnlineEntries; staged = false)
    b = E.bindings
    entries = Any[(:online_start, E.start, (; b.vg_model)),
                  (:carried_start, E.carried, (; b.vg_model, b.frame_rows, b.sits))]
    staged || push!(entries, (:online_step, E.step, b))
    E.entry_inputs === nothing || push!(entries, (:online_inputs, E.entry_inputs, E.entry_inputs_bindings))
    g = staged ? PreWarmupHMC.online_barrier_entries(E) : E.groups
    if g !== nothing
        push!(entries, (:online_group, g.group, NamedTuple{GROUP_BINDINGS}(b)))
        staged && push!(entries, (:online_history, g.history, (;)))
        push!(entries, (:online_coordinate, g.coordinate, b))
    end
    entries
end

# What the entries take besides a run's starting points, seeds and data, and the state they pass on.
function online_module_inputs(E::OnlineEntries; staged = false)
    fixed = Base.structdiff(merge(E.start_inputs, E.inputs), NamedTuple{(:X0, :data)})
    inputs = (; fixed..., E.carried_inputs.saved_mass, E.carried_inputs.saved_valid)
    E.entry_inputs === nothing || (inputs = (; inputs..., E.entry_inputs.inputs.bulk))
    g = staged ? PreWarmupHMC.online_barrier_entries(E) : E.groups
    g === nothing ? inputs : (; inputs..., group0 = g.out0)
end

function online_module_meta(E::OnlineEntries; staged = false)
    (; family, names) = getfield(E, :plan)
    meta = (; coordinates = names, chart_family = string(nameof(typeof(family))), control = online_control_layout(E),
            trace = online_trace_layout(E))
    E.entry_inputs === nothing || (meta = (; meta..., E.entry_inputs.inputs.bulk))
    g = staged ? PreWarmupHMC.online_barrier_entries(E) : E.groups
    g === nothing && return meta
    extra = staged ? (; g.history_fields, history_inputs = HISTORY_INPUTS) : (;)
    kind(T) = T === Bool ? "bool" : T <: Integer ? "int" : "float"
    out = [(; name, type = kind(T), dims = axes) for (name, (T, axes)) in pairs(GROUP_OUT_SIZES)]
    (; meta..., groups = (; inputs = keys(g.group.inputs), g.per_chain, fixed = GROUP_FIXED,
                          step_fixed = STEP_FIXED, chains = GROUP_CHAINS, out, state = ONLINE_STATE,
                          reports = ONLINE_REPORTS, extra...))
end

function PreWarmupHMC.online_wasm_sources(dir::AbstractString, E::OnlineEntries; entries = (),
                                          inputs::NamedTuple = (;), meta::NamedTuple = (;), staged::Bool = false)
    own = map(online_module_entries(E; staged)) do (name, entry, bindings)
        ReactiveKernels.cpp_entry(resolved_kernel(entry; bindings); want = :result, name)
    end
    bundle = wasm_sources(dir, [own; collect(entries)]; inputs = merge(online_module_inputs(E; staged), inputs),
                          meta = merge(online_module_meta(E; staged), meta))
    staged || return bundle
    history = joinpath(dir, "history.mjs")
    cp(joinpath(dirname(@__DIR__), "js", "history.mjs"), history; force = true)
    merge(bundle, (; paths = (; bundle.paths..., history)))
end
