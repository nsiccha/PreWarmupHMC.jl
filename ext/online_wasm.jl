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
function online_module_entries(E::OnlineEntries)
    b = E.bindings
    entries = Any[(:online_start, E.start, (; b.vg_model)),
                  (:carried_start, E.carried, (; b.vg_model, b.frame_rows, b.sits)),
                  (:online_step, E.step, b)]
    E.entry_inputs === nothing || push!(entries, (:online_inputs, E.entry_inputs, E.entry_inputs_bindings))
    g = E.groups
    g === nothing || push!(entries, (:online_group, g.group, NamedTuple{GROUP_BINDINGS}(map(k -> b[k], GROUP_BINDINGS))),
                           (:online_coordinate, g.coordinate, b))
    entries
end

# What the entries take besides a run's starting points, seeds and data, and the state they pass on.
function online_module_inputs(E::OnlineEntries)
    fixed = Base.structdiff(merge(E.start_inputs, E.inputs), NamedTuple{(:X0, :data)})
    inputs = (; fixed..., E.carried_inputs.saved_mass, E.carried_inputs.saved_valid)
    E.entry_inputs === nothing || (inputs = (; inputs..., E.entry_inputs.inputs.bulk))
    E.groups === nothing ? inputs : (; inputs..., group0 = E.groups.out0)
end

function online_module_meta(E::OnlineEntries)
    (; family, names) = getfield(E, :plan)
    meta = (; coordinates = names, chart_family = string(nameof(typeof(family))), control = online_control_layout(E),
            trace = online_trace_layout(E))
    E.entry_inputs === nothing || (meta = (; meta..., E.entry_inputs.inputs.bulk))
    E.groups === nothing && return meta
    kind(T) = T === Bool ? "bool" : T <: Integer ? "int" : "float"
    out = [(; name, type = kind(T), dims = axes) for (name, (T, axes)) in pairs(GROUP_OUT_SIZES)]
    (; meta..., groups = (; inputs = keys(E.groups.group.inputs), E.groups.per_chain, fixed = GROUP_FIXED,
                          step_fixed = STEP_FIXED, chains = GROUP_CHAINS, out, state = ONLINE_STATE,
                          reports = ONLINE_REPORTS))
end

function PreWarmupHMC.online_wasm_sources(dir::AbstractString, E::OnlineEntries; entries = (),
                                          inputs::NamedTuple = (;), meta::NamedTuple = (;))
    own = map(online_module_entries(E)) do (name, entry, bindings)
        ReactiveKernels.cpp_entry(resolved_kernel(entry; bindings); want = :result, name)
    end
    wasm_sources(dir, [own; collect(entries)]; inputs = merge(online_module_inputs(E), inputs),
                 meta = merge(online_module_meta(E), meta))
end
