# Closed runtime-data model kernels for `@rkppl` models: builds `density`, `prior`, `pullback`, `prior_rows`,
# `pullback_rows` (each taking a trailing opaque `data::NamedTuple` record matching ReactiveKernelsPPL's C++ boundary)
# and the exemplar `data` record directly from `(built, plan; cells, noise_log_scale)` via `ReactiveKernelsPPL.entry_data`
# and `ReactiveKernelsPPL.entry_kernel` (ReactiveKernelsPPL >= 0.1.380 / ReactiveKernels >= 0.1.587), without baking
# dataset values or runtime cell lengths into emitted C++/WebAssembly.

import ReactiveKernelsPPL
using PreWarmupHMC: centre_column_positions
using ADTypes: AutoEnzyme

@traceable function online_zero_pullback(q)
    zeros(length(q))
end

@traceable function online_zero_pullback_rows(X)
    zeros(size(X, 1), size(X, 2))
end

@traceable function _online_rkppl_plate_length(v)
    n = 0
    for m in 1:length(v)
        n = n + length(v[m])
    end
    n
end

@traceable function _online_rkppl_flatten_plate(v, n)
    out = zeros(n)
    pos = 0
    for m in 1:length(v)
        elem = v[m]
        for k in 1:length(elem)
            pos = pos + 1
            out[pos] = elem[k]
        end
    end
    out
end

@traceable function _online_rkppl_dot_plate(c, offset, v)
    h = 0.0
    pos = offset
    for m in 1:length(v)
        elem = v[m]
        for k in 1:length(elem)
            pos = pos + 1
            h = h + c[pos] * elem[k]
        end
    end
    h
end

function PreWarmupHMC.online_rkppl_data(plan)
    ReactiveKernelsPPL.entry_data(plan)
end

function PreWarmupHMC.online_rkppl_data(model_or_built::NamedTuple, plan)
    d = ReactiveKernelsPPL.entry_data(plan)
    if hasproperty(model_or_built, :data)
        want_keys = keys(model_or_built.data)
        keys(d) == want_keys || throw(ArgumentError(
            "`plan` has runtime data fields $(keys(d)), which differ from the model's $(want_keys)"))
    end
    if hasproperty(model_or_built, :centre_columns)
        layout = ReactiveKernelsPPL.assign_layout(plan)
        metadata = PreWarmupHMC.centre_metadata(layout)
        for column in model_or_built.centre_columns
            PreWarmupHMC.centre_column_rows(layout, metadata, column.site, column.width, column.plate)
        end
    end
    d
end

# Pick a record-input port name that does not collide with any port already in `spec`.
function _rkppl_record_name(spec)
    ports = getfield(spec, :ports)
    for cand in (:data, :__rkppl_data, :__online_rkppl_data)
        haskey(ports, cand) || return cand
    end
    gensym(:rkppl_data)
end

# A bound model whose graph the closed kernels are cut from. `record` names the cuts' data input; it is `nothing` for a
# model without data, which `entry_kernel` has no record for: its cuts take the draw alone.
struct ModelGraph
    built::NamedTuple
    plan::ReactiveKernelsPPL.StructuralPlan
    record::Union{Nothing,Symbol}
end
ModelGraph(built, plan, data::NamedTuple) =
    ModelGraph(built, plan, isempty(data) ? nothing : _rkppl_record_name(built.spec))

# The graph from the packed draw (and the data record) to the model values `wants`, and the call of a kernel with those
# inputs at the draw `q`, in a body that holds the record as `data`.
_rkppl_cut(g::ModelGraph, wants::Tuple) = g.record === nothing ?
    ReactiveKernels.extract(g.built.spec; have = (:unconstrained,), want = wants) :
    ReactiveKernelsPPL.entry_kernel(g.built, g.plan; want = wants, record = g.record)
_rkppl_call(g::ModelGraph, kernel::RuntimeValue, q::Symbol) =
    g.record === nothing ? :($kernel($q)) : :($kernel($q, data))

# The statement of such a body that reads the model values `wants` at the draw `q` into the locals `names`.
function _rkppl_read(g::ModelGraph, label::Symbol, wants::Tuple, names, q::Symbol)
    lhs = length(names) == 1 ? only(names) : Expr(:tuple, names...)
    :($lhs = $(_rkppl_call(g, RuntimeValue(label, _rkppl_cut(g, wants)), q)))
end

# Runtime packed length specification for one cell's `owned` coordinates in `built.layout`.
# Returns a vector of `Int` or `(lo, hi)` pieces whose sum is the cell's runtime length, appending any
# graph-port symbols referenced by `entry.positions` to `size_ports`.
function _rkppl_cell_length_pieces(built, owned::Vector{Int}, size_ports::Vector{Symbol})
    matched = Any[]
    covered = Int[]
    owned_set = Set(owned)
    for e in built.layout.entries
        e.size <= 0 && continue
        rng = e.offset:(e.offset + e.size - 1)
        if any(in(owned_set), rng)
            push!(matched, e)
            append!(covered, rng)
        end
    end
    if !isempty(matched) && sort(covered) == sort(owned)
        pieces = Any[]
        for e in matched
            if e.positions === nothing
                push!(pieces, Int(e.size))
            else
                lo, hi = e.positions
                lo_ok = !(lo isa Symbol) || haskey(built.spec.ports, lo)
                hi_ok = !(hi isa Symbol) || haskey(built.spec.ports, hi)
                if lo_ok && hi_ok
                    lo isa Symbol && !(lo in size_ports) && push!(size_ports, lo)
                    hi isa Symbol && !(hi in size_ports) && push!(size_ports, hi)
                    push!(pieces, (lo, hi))
                else
                    push!(pieces, Int(e.size))
                end
            end
        end
        return pieces
    end
    Any[length(owned)]
end

# The sum of `terms` as an expression: `0` for none (a model without cells), the term itself for one.
_rkppl_sum_expr(terms) = isempty(terms) ? 0 : length(terms) == 1 ? only(terms) : Expr(:call, :+, terms...)

# Julia expression computing a cell's runtime length from `arg_map::Dict{Symbol,Symbol}` (mapping port symbols in
# `prior_wants` to the `@traceable` helper's argument symbols).
function _rkppl_length_expr(pieces, arg_map::Dict{Symbol,Symbol})
    terms = Any[]
    for piece in pieces
        if piece isa Int
            push!(terms, piece)
        else
            lo, hi = piece
            lo_ex = lo isa Symbol ? arg_map[lo] : lo
            hi_ex = hi isa Symbol ? arg_map[hi] : hi
            push!(terms, :(max(0, $hi_ex - $lo_ex + 1)))
        end
    end
    _rkppl_sum_expr(terms)
end

function _rkppl_cell_len_expr(rec, ep_kind::Dict{Symbol,Symbol}, arg_map::Dict{Symbol,Symbol})
    if all(p -> p isa Int, rec.pieces)
        ep = (rec.loc isa Symbol && ep_kind[rec.loc] !== :scalar) ? rec.loc :
             (rec.ls isa Symbol && ep_kind[rec.ls] !== :scalar) ? rec.ls : nothing
        if ep !== nothing
            return ep_kind[ep] === :plate ?
                :(_online_rkppl_plate_length($(arg_map[ep]))) :
                :(length($(arg_map[ep])))
        end
    end
    _rkppl_length_expr(rec.pieces, arg_map)
end

function _rkppl_bind_flat!(body, local_sym::Symbol, arg::Symbol, kind::Symbol, lsym, idx_sym::Symbol)
    kind === :scalar && return arg
    kind === :vector && return :($arg[$idx_sym])
    flat_ex = kind === :array ? :(vec($arg)) : :(_online_rkppl_flatten_plate($arg, $lsym))
    push!(body, :($local_sym = $flat_ex))
    :($local_sym[$idx_sym])
end

function _rkppl_endpoint_bind!(body, local_sym::Symbol, ep, ep_kind::Dict{Symbol,Symbol},
                               arg_map::Dict{Symbol,Symbol}, lsym, idx_sym::Symbol)
    ep isa Float64 && return ep
    _rkppl_bind_flat!(body, local_sym, arg_map[ep], ep_kind[ep], lsym, idx_sym)
end

# The runs `(lo, hi)` that hold a cell's coordinates `owned` in the model's runtime layout, in their order, each end an
# `Int` or the name of a position ReactiveKernelsPPL reads from the data (`LayoutEntry.positions`); `nothing` where the
# layout cannot place them under other data: a position the graph does not read, or a cell that owns part of an entry
# whose place depends on the data.
function _rkppl_cell_runs(built, owned::Vector{Int})
    entries = [e for e in built.layout.entries if e.size > 0]
    read(x) = !(x isa Symbol) || haskey(built.spec.ports, x)
    runs = Tuple{Any,Any}[]
    i = 1
    while i <= length(owned)
        k = findfirst(e -> e.offset == owned[i], entries)
        k === nothing && break
        e = entries[k]
        last_i = i + e.size - 1
        (last_i <= length(owned) && owned[i:last_i] == e.offset:(e.offset + e.size - 1)) || break
        if e.positions === nothing
            push!(runs, (e.offset, e.offset + e.size - 1))
        else
            all(read, e.positions) || return nothing
            push!(runs, e.positions)
        end
        i = last_i + 1
    end
    i > length(owned) && return runs
    # part of an entry: the coordinates as they are, if every entry they are in stays in place
    stays(e) = e.positions === nothing || all(x -> x isa Integer, e.positions)
    all(stays, (e for e in entries if any(c -> e.offset <= c < e.offset + e.size, owned))) || return nothing
    runs = Tuple{Any,Any}[]
    for c in owned
        !isempty(runs) && runs[end][2] == c - 1 ? (runs[end] = (runs[end][1], c)) : push!(runs, (c, c))
    end
    runs
end

# The model's layout as a pure kernel `data -> (effects, shared, form)` (the inputs entry's binding, online_inputs.jl):
# the cells' coordinates from their `runs` (`_rkppl_cell_runs`), each with its cell's `target` as its form, the shared
# values the rest of `1:total`. The positions it reads come from ReactiveKernelsPPL's `entry_kernel` (no draw: an empty
# `unconstrained`). Also its @traceable function, natively.
function _rkppl_layout_kernel(graph::ModelGraph, cell_runs, targets, total)
    reads = Symbol[]
    note(x) = (x isa Symbol && !(x in reads) && push!(reads, x); x)
    foreach(runs -> foreach(r -> (note(r[1]); note(r[2])), runs), cell_runs)
    note(total)
    args = Dict(r => Symbol(:_p_, i) for (i, r) in enumerate(reads))
    ex(x) = x isa Symbol ? args[x] : Int(x)
    counts = Any[:(max(0, $(ex(hi)) - $(ex(lo)) + 1)) for runs in cell_runs for (lo, hi) in runs]
    body = Any[]
    isempty(reads) || push!(body, :(u = zeros(0)),
        _rkppl_read(graph, :online_rkppl_layout_cut, Tuple(reads), [args[r] for r in reads], :u))
    push!(body, :(d = $(ex(total))), :(n = $(_rkppl_sum_expr(counts))),
          :(effects = fill(0, n)), :(form = zeros(n)), :(taken = fill(0, d)), :(o = 0))
    for (runs, target) in zip(cell_runs, targets), (lo, hi) in runs
        push!(body, :(for k in $(ex(lo)):$(ex(hi))
            o = o + 1
            effects[o] = k
            form[o] = $(Float64(target))
            taken[k] = 1
        end))
    end
    push!(body, :(shared = fill(0, d - n)), :(s = 0), :(for i in 1:d
        if taken[i] == 0
            s = s + 1
            shared[s] = i
        end
    end), :((effects, shared, form)))
    fn = runtime_function(:online_rkppl_layout_fn, (:data,), body)
    closed_kernel(:online_rkppl_layout, (:data,),
                  Any[:(lay = $fn(data)), :(effects = lay[1]), :(shared = lay[2]), :(form = lay[3])];
                  want = (:effects, :shared, :form)), fn.value
end

function PreWarmupHMC.online_rkppl_model(built::NamedTuple, plan; cells::Union{Nothing,NamedTuple},
                                         noise_log_scale::Union{Nothing,Symbol} = nothing,
                                         backend = AutoEnzyme())
    R = ReactiveKernelsPPL
    bp = plan isa R.StructuralPlan ? plan : R.bind_data(plan)
    data = R.entry_data(bp)
    raw_names = keys(R.entry_data(bp; derived = false))
    derived_names = Tuple(k for k in keys(data) if !(k in raw_names))
    graph = ModelGraph(built, bp, data)

    # The coordinates, the cells and their endpoints, validated as a `Target`'s are.
    cells = something(cells, (;))
    analysis = PreWarmupHMC.target_analysis(built, bp, cells, noise_log_scale)
    (; names, effects, form, coupled, wanted) = analysis
    shared = setdiff(1:length(names), effects)
    ep_kind = Dict{Symbol,Symbol}(w => PreWarmupHMC._endpoint_kind(v) for (w, v) in zip(wanted, analysis.exemplar))
    endpoint(e) = e isa Int ? wanted[e] : e
    size_ports = Symbol[]
    cell_records = [begin
        owned = effects[block]
        (; site, owned, target = form[first(block)], pieces = _rkppl_cell_length_pieces(built, owned, size_ports),
           loc = endpoint(location), ls = endpoint(log_scale))
    end for (site, block, location, log_scale) in
        zip(keys(cells), analysis.blocks, analysis.locations, analysis.log_scales)]
    # The layout under any runtime data (the inputs entry's binding), checked against the exemplar's.
    cell_runs = [_rkppl_cell_runs(built, rec.owned) for rec in cell_records]
    total = built.layout.packed_total
    layout_kernel = nothing
    if all(!isnothing, cell_runs) && (!(total isa Symbol) || haskey(built.spec.ports, total))
        layout_kernel, layout_fn =
            _rkppl_layout_kernel(graph, cell_runs, [rec.target for rec in cell_records], total)
        got = layout_fn(data)
        got == (effects, shared, form) || error(
            "online_rkppl_model: the runtime layout it derived from ReactiveKernelsPPL's gives $got on the exemplar's " *
            "data, not the model's (effects, shared, form) = $((effects, shared, form)); please report this")
    end

    # 1. Closed runtime-data density kernel via AD over RKPPL's public `entry_kernel`.
    # The kernel calls the ADValueAndGradientKernel const by its bare name (ReactiveKernels >= 0.1.587).
    lp_port = R.workflow_wants(:sampler)
    vg_kernel = RuntimeValue(:online_rkppl_vg, ReactiveKernels.ad_value_and_gradient_kernel(
        _rkppl_cut(graph, (lp_port,)), backend; active = :unconstrained, want = lp_port))
    density = closed_kernel(:online_rkppl_density, (:x, :data),
                            Any[:(res = $(_rkppl_call(graph, vg_kernel, :x))), :(lp = res[1]), :(gx = res[2])];
                            want = (:lp, :gx))

    # 2. Closed runtime-data prior & prior_rows kernels.
    prior_wants = Tuple(unique(Symbol[wanted..., size_ports...]))
    arg_syms = [Symbol(:_a_, i) for i in eachindex(prior_wants)]
    arg_map = Dict{Symbol,Symbol}(w => a for (w, a) in zip(prior_wants, arg_syms))

    # Constant endpoints and static cell lengths need no graph evaluation.
    reads = isempty(prior_wants) ? Any[] :
            Any[_rkppl_read(graph, :online_rkppl_prior_cut, prior_wants, arg_syms, :q)]

    pack_body = Any[]
    len_syms = [Symbol(:_len_, idx) for idx in eachindex(cell_records)]
    for (idx, rec) in enumerate(cell_records)
        push!(pack_body, :($(len_syms[idx]) = $(_rkppl_cell_len_expr(rec, ep_kind, arg_map))))
    end
    total_J_ex = _rkppl_sum_expr(len_syms)
    push!(pack_body, :(J = $total_J_ex))
    push!(pack_body, :(mu = zeros(J)))
    push!(pack_body, :(ls = zeros(J)))
    push!(pack_body, :(offset = 0))
    for (idx, rec) in enumerate(cell_records)
        lsym = len_syms[idx]
        loc_ex = _rkppl_endpoint_bind!(pack_body, Symbol(:_loc_, idx), rec.loc, ep_kind, arg_map, lsym, :k)
        ls_ex = rec.ls === rec.loc ? loc_ex :
            _rkppl_endpoint_bind!(pack_body, Symbol(:_ls_, idx), rec.ls, ep_kind, arg_map, lsym, :k)
        push!(pack_body, :(for k in 1:$lsym
            mu[offset + k] = $loc_ex
            ls[offset + k] = $ls_ex
        end))
        push!(pack_body, :(offset = offset + $lsym))
    end
    lam_ex = noise_log_scale === nothing ? 0.0 : :(1.0 * $(arg_map[noise_log_scale]))
    push!(pack_body, :((mu, ls, $lam_ex)))

    pack_args = isempty(prior_wants) ? [:q] : arg_syms
    pack_fn = runtime_function(:online_rkppl_pack_prior, pack_args, pack_body)
    prior = closed_kernel(:online_rkppl_prior, (:q, :data),
                          Any[reads..., :(pr = $pack_fn($(pack_args...))), :(mu = pr[1]), :(ls = pr[2]),
                              :(lambda = pr[3])]; want = (:mu, :ls, :lambda))
    prior_kernel = RuntimeValue(:online_rkppl_prior, prior.spec)

    prior_rows_fn = runtime_function(:online_rkppl_prior_rows_fn, (:X, :data), quote
        N = size(X, 1)
        d = size(X, 2)
        q0 = zeros(d)
        if N >= 1
            for i in 1:d
                q0[i] = X[1, i]
            end
        end
        p0 = $prior_kernel(q0, data)
        J = length(p0[1])
        MU = zeros(N, J)
        LS = zeros(N, J)
        LAMBDA = zeros(N)
        for b in 1:N
            q = zeros(d)
            for i in 1:d
                q[i] = X[b, i]
            end
            pr = $prior_kernel(q, data)
            mu = pr[1]
            ls = pr[2]
            for j in 1:J
                MU[b, j] = mu[j]
                LS[b, j] = ls[j]
            end
            LAMBDA[b] = pr[3]
        end
        (MU, LS, LAMBDA)
    end)
    prior_rows = closed_kernel(:online_rkppl_prior_rows, (:X, :data),
                               Any[:(pr = $prior_rows_fn(X, data)), :(MU = pr[1]), :(LS = pr[2]),
                                   :(LAMBDA = pr[3])];
                               want = (:MU, :LS, :LAMBDA))

    # 3. Closed runtime-data pullback & pullback_rows kernels.
    if isempty(wanted)
        # Constant endpoints and no noise_log_scale: exact zero pullback with zero AD cost.
        pb_body = Any[:(out = online_zero_pullback(q))]
        pb_rows_body = Any[:(OUT = online_zero_pullback_rows(X))]
    else
        inner_body = Any[noise_log_scale === nothing ? :(h = 0.0) : :(h = clambda * $(arg_map[noise_log_scale])), :(offset = 0)]
        for (idx, rec) in enumerate(cell_records)
            lsym = len_syms[idx]
            push!(inner_body, :($lsym = $(_rkppl_cell_len_expr(rec, ep_kind, arg_map))))
            terms = Any[]
            for (cot_sym, ep, local_sym) in ((:cmu, rec.loc, Symbol(:_loc_, idx)), (:cls, rec.ls, Symbol(:_ls_, idx)))
                ep isa Symbol || continue
                kind = ep_kind[ep]
                if kind === :plate
                    push!(inner_body, :(h = h + _online_rkppl_dot_plate($cot_sym, offset, $(arg_map[ep]))))
                else
                    val_ex = _rkppl_bind_flat!(inner_body, local_sym, arg_map[ep], kind, lsym, :k)
                    push!(terms, :($cot_sym[offset + k] * $val_ex))
                end
            end
            if !isempty(terms)
                term_sum = _rkppl_sum_expr(terms)
                push!(inner_body, :(for k in 1:$lsym
                    h = h + $term_sum
                end))
            end
            push!(inner_body, :(offset = offset + $lsym))
        end
        push!(inner_body, :h)
        inner_fn = runtime_function(:online_rkppl_inner_fn, (:cmu, :cls, :clambda, arg_syms...), inner_body)
        inner_kernel = runtime_kernel(:online_rkppl_h_kernel, (:q, :cmu, :cls, :clambda, :data),
                                      Any[reads..., :(h = $inner_fn(cmu, cls, clambda, $(arg_syms...)))])
        pullback_vg = RuntimeValue(:online_rkppl_pb_vg, ReactiveKernels.ad_value_and_gradient_kernel(
            inner_kernel.value, backend; active = :q, want = :h))
        pb_body = Any[:(res = $pullback_vg(q, cmu, cls, clambda, data)), :(out = res[2])]
        pb_rows_fn = runtime_function(:online_rkppl_pb_rows_fn, (:X, :CMU, :CLS, :CL, :data), quote
            N = size(X, 1)
            d = size(X, 2)
            J = size(CMU, 2)
            OUT = zeros(N, d)
            for b in 1:N
                q = zeros(d)
                for i in 1:d
                    q[i] = X[b, i]
                end
                cmu = zeros(J)
                cls = zeros(J)
                for j in 1:J
                    cmu[j] = CMU[b, j]
                    cls[j] = CLS[b, j]
                end
                res = $pullback_vg(q, cmu, cls, CL[b], data)
                g = res[2]
                for i in 1:d
                    OUT[b, i] = g[i]
                end
            end
            OUT
        end)
        pb_rows_body = Any[:(OUT = $pb_rows_fn(X, CMU, CLS, CL, data))]
    end
    pullback = closed_kernel(:online_rkppl_pullback, (:q, :cmu, :cls, :clambda, :data), pb_body; want = :out)
    pullback_rows = closed_kernel(:online_rkppl_pullback_rows, (:X, :CMU, :CLS, :CL, :data), pb_rows_body; want = :OUT)

    centres = _rkppl_centres(graph, analysis.centre, cell_records, size_ports, backend)
    columns = [(; site = cell_records[g.index].site, g.width, plate = g.port !== nothing)
               for g in analysis.centre.groups if g.column == 1]
    checks = isempty(columns) ? (;) : (; centre_columns = columns)
    (; density, prior, pullback, prior_rows, pullback_rows, centres..., checks...,
       data, data_names = raw_names, derived_names,
       names, effects, shared, form, coupled, layout = layout_kernel)
end

# Unselected candidates still occupy slots in F. A zero coefficient (or
# pullback seed) must contribute zero even for an infinite model bound.
@traceable online_feature_term(weight, value) = weight == 0.0 ? 0.0 : weight * value

@traceable function online_feature_inner(F, C)
    out = 0.0
    for k in 1:size(F, 2)
        for j in 1:size(F, 1)
            out = out + online_feature_term(C[j, k], F[j, k])
        end
    end
    out
end

@traceable function _rkppl_column_rows(dims)
    rows = fill(0, length(dims))
    for m in 1:length(dims)
        rows[m] = dims[m][1]
    end
    rows
end

# Generate the same runtime indices for feature scatter, candidate ownership
# and level positions. The prior and the density still use the unsplit sites.
function _rkppl_centre_indices(records, groups, args)
    body = Any[]
    lengths = [Symbol(:_length_, i) for i in eachindex(records)]
    offsets = [Symbol(:_offset_, i) for i in eachindex(records)]
    for (i, rec) in enumerate(records)
        push!(body, :($(lengths[i]) = $(_rkppl_length_expr(rec.pieces, args))),
              :($(offsets[i]) = $(i == 1 ? 0 : :($(offsets[i-1]) + $(lengths[i-1])))))
    end
    lens, indices = Any[], Expr[]
    for (c, g) in enumerate(groups)
        offset, n = offsets[g.index], lengths[g.index]
        if g.column == 0
            push!(lens, n)
            push!(indices, :($offset + j))
        else
            rows = Symbol(:_rows_, g.index)
            if g.column == 1
                source = g.port === nothing ? :(fill(div($n, $(g.width)), 1)) :
                         :(_rkppl_column_rows($(args[g.port])))
                push!(body, :($rows = $source))
            end
            idx = Symbol(:_positions_, c)
            push!(body, :($idx = centre_column_positions($offset, $rows, $(g.width), $(g.column))))
            push!(lens, :(length($idx)))
            push!(indices, :($idx[j]))
        end
    end
    (; body, lens, indices, total = _rkppl_sum_expr(lengths))
end

# The model graph supplies the basis and its derivative. Slots are reused
# between cells, with zero padding, rather than forming an all-cell basis: the declared features first (slot k a
# cell's k-th), then one slot for each centre candidate any cell names (Target's layout, target_centres).
function _rkppl_centres(graph::ModelGraph, centre_plan, records, size_ports, backend)
    (; layout, slots, wanted, exemplar, groups, blocks) = centre_plan
    ports = unique([size_ports; Symbol[g.port for g in groups if g.port !== nothing]])
    (; width, declared, counts) = layout
    pool, names = layout.candidates, wanted
    wants = Tuple(unique([names; ports]))
    arg_syms = [Symbol(:_f_, i) for i in eachindex(wants)]
    args = Dict(w => a for (w, a) in zip(wants, arg_syms))
    levels = layout.levels
    if width == 0
        features_kernel = runtime_kernel(:centre_features, (:q, :data), Any[:(features = zeros(0, 0))])
        pb_body = Any[:(out = online_zero_pullback(q))]
    else
        index = _rkppl_centre_indices(records, groups, args)
        (; lens, indices, total) = index
        body = copy(index.body)
        push!(body, :(F = zeros($total, $width)))
        for i in eachindex(groups)
            for (k, at, logged) in slots[i]
                arg = args[names[at]]
                kind = PreWarmupHMC._endpoint_kind(exemplar[at])
                val = _rkppl_bind_flat!(body, Symbol(:_cf_, i, :_, k), arg, kind, lens[i], :j)
                logged && (val = :(log($val)))
                push!(body, :(for j in 1:$(lens[i])
                    F[$(indices[i]), $k] = $val
                end))
            end
        end
        push!(body, :F)
        pack_fn = runtime_function(:pack_features, arg_syms, body)
        read = _rkppl_read(graph, :feature_cut, wants, arg_syms, :q)
        features_kernel = runtime_kernel(:centre_features, (:q, :data),
                                         Any[read, :(features = $pack_fn($(arg_syms...)))])
        inner_kernel = runtime_kernel(:feature_inner, (:q, :C, :data),
                                      Any[:(F = $features_kernel(q, data)), :(h = online_feature_inner(F, C))])
        vg_kernel = RuntimeValue(:feature_vg, ReactiveKernels.ad_value_and_gradient_kernel(
            inner_kernel.value, backend; active = :q, want = :h))
        pb_body = Any[:(result = $vg_kernel(q, C, data)), :(out = result[2])]
        if !isempty(pool)
            # Each effect's cell (its position among the cells) where the cell names candidates, else 0, from the cells'
            # lengths under the data (read at the first row, as every row has the same).
            cells_body = copy(index.body)
            push!(cells_body, :(out = zeros($total)))
            for i in eachindex(groups)
                length(slots[i]) > counts[i] && push!(cells_body, :(for j in 1:$(lens[i])
                    out[$(indices[i])] = $(Float64(i))
                end))
            end
            push!(cells_body, :(counts = zeros($(length(groups)))))
            for i in eachindex(groups)
                push!(cells_body, :(counts[$i] = $(counts[i])))
            end
            push!(cells_body, :((out, counts)))
            cells_fn = runtime_function(:candidate_cells_fn, arg_syms, cells_body)
            candidate_cells = closed_kernel(:candidate_cells, (:X, :data),
                                            Any[:(q = few_row(X, 1)), read, :(out = $cells_fn($(arg_syms...)))];
                                            want = :out)
        end
    end
    pullback_kernel = runtime_kernel(:feature_pullback, (:q, :C, :data), pb_body)
    rows_fn = runtime_function(:feature_rows_fn, (:X, :data), quote
        N = size(X, 1)
        d = size(X, 2)
        q = zeros(d)
        if N > 0
            q = few_row(X, 1)
        end
        F0 = $features_kernel(q, data)
        J = size(F0, 1)
        out = zeros(N, J * $width)
        for b in 1:N
            F = $features_kernel(few_row(X, b), data)
            for k in 1:$width
                for j in 1:J
                    out[b, (k - 1) * J + j] = F[j, k]
                end
            end
        end
        out
    end)
    pb_rows_fn = runtime_function(:feature_pb_rows_fn, (:X, :C, :data), quote
        N = size(X, 1)
        d = size(X, 2)
        J = div(size(C, 2), max(1, $width))
        out = zeros(N, d)
        for b in 1:N
            cot = zeros(J, $width)
            for k in 1:$width
                for j in 1:J
                    cot[j, k] = C[b, (k - 1) * J + j]
                end
            end
            g = $pullback_kernel(few_row(X, b), cot, data)
            for i in 1:d
                out[b, i] = g[i]
            end
        end
        out
    end)
    cells_part = isempty(pool) ? (;) :
        (; centre_declared = declared, centre_maximum = layout.maximum, centre_candidates = pool, centre_cells = layout.cells,
           centre_sites = layout.sites, centre_counts = counts, candidate_cells)
    chart = (; centre_width = width, cells_part...,
       features = PureKernel(features_kernel.value; have = (:q, :data), want = :features),
       feature_pullback = PureKernel(pullback_kernel.value; have = (:q, :C, :data), want = :out),
       feature_rows = closed_kernel(:feature_rows, (:X, :data), Any[:(out = $rows_fn(X, data))]; want = :out),
       feature_pullback_rows = closed_kernel(:feature_pullback_rows, (:X, :C, :data),
                                             Any[:(out = $pb_rows_fn(X, C, data))]; want = :out))
    maximum(levels; init = 1) == 1 && return chart
    kernel, fn = _rkppl_chart_levels(graph, records, groups, levels, ports)
    got = fn(ReactiveKernelsPPL.entry_data(graph.plan))
    expected = Tuple(PreWarmupHMC.centre_level_positions(levels, blocks))
    got == expected || error("online_rkppl_model: the chart's levels it derived from ReactiveKernelsPPL's layout give " *
                             "$got on the exemplar's data, not the cells' $expected; please report this")
    merge(chart, (; centre_levels = maximum(levels), chart_levels = kernel))
end

# The positions of each level's effects among the effects (`centre_levels`, src/target.jl), under the runtime data: a
# pure kernel `data -> levels`, a tuple with one vector a level, and its @traceable function. The cells' lengths come
# from the layout's runtime ports, as in the prior and the features.
function _rkppl_chart_levels(graph::ModelGraph, records, groups, levels, ports)
    L = maximum(levels)
    ports = Tuple(ports)
    args = Dict(w => Symbol(:_s_, i) for (i, w) in enumerate(ports))
    body = Any[]
    isempty(ports) || push!(body, :(u = zeros(0)),
        _rkppl_read(graph, :online_rkppl_levels_cut, ports, [args[w] for w in ports], :u))
    index = _rkppl_centre_indices(records, groups, args)
    append!(body, index.body)
    (; lens, indices) = index
    outs = [Symbol(:_level_, l) for l in 1:L]
    for (l, members) in enumerate(PreWarmupHMC.centre_level_members(levels))
        n = _rkppl_sum_expr(lens[members])
        push!(body, :($(outs[l]) = fill(0, $n)), :(k = 0))
        for i in members
            push!(body, :(for j in 1:$(lens[i])
                k = k + 1
                $(outs[l])[k] = $(indices[i])
            end))
        end
    end
    push!(body, Expr(:tuple, outs...))
    fn = runtime_function(:online_rkppl_levels_fn, (:data,), body)
    closed_kernel(:online_rkppl_levels, (:data,), Any[:(levels = $fn(data))]; want = :levels), fn.value
end
