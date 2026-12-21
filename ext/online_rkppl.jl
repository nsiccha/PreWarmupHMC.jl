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
function _rkppl_layout_kernel(built, bp, cell_runs, targets, total, has_data::Bool, rec_name::Symbol)
    reads = Symbol[]
    note(x) = (x isa Symbol && !(x in reads) && push!(reads, x); x)
    foreach(runs -> foreach(r -> (note(r[1]); note(r[2])), runs), cell_runs)
    note(total)
    args = Dict(r => Symbol(:_p_, i) for (i, r) in enumerate(reads))
    ex(x) = x isa Symbol ? args[x] : Int(x)
    counts = Any[:(max(0, $(ex(hi)) - $(ex(lo)) + 1)) for runs in cell_runs for (lo, hi) in runs]
    body = Any[]
    if !isempty(reads)
        cut = has_data ? ReactiveKernelsPPL.entry_kernel(built, bp; want = Tuple(reads), record = rec_name) :
              ReactiveKernels.extract(built.spec; have = (:unconstrained,), want = Tuple(reads))
        cut_sym = gensym(:online_rkppl_layout_cut)
        Core.eval(@__MODULE__, :(const $cut_sym = $cut))
        push!(body, :(u = zeros(0)))
        call = has_data ? :($cut_sym(u, data)) : :($cut_sym(u))
        if length(reads) == 1
            push!(body, :($(args[only(reads)]) = $call))
        else
            push!(body, :(v = $call))
            append!(body, [:($(args[r]) = v[$i]) for (i, r) in enumerate(reads)])
        end
    end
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
    fn, kname = gensym(:online_rkppl_layout_fn), gensym(:online_rkppl_layout)
    Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $fn(data)
        $(body...)
    end))
    Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $kname(data) = begin
        lay = $fn(data)
        effects = lay[1]
        shared = lay[2]
        form = lay[3]
    end))
    PureKernel(getfield(@__MODULE__, kname); have = (:data,), want = (:effects, :shared, :form)),
        getfield(@__MODULE__, fn)
end

function PreWarmupHMC.online_rkppl_model(built::NamedTuple, plan; cells::Union{Nothing,NamedTuple},
                                         noise_log_scale::Union{Nothing,Symbol} = nothing,
                                         backend = AutoEnzyme())
    cells = something(cells, (;))
    R = ReactiveKernelsPPL
    bp = plan isa R.StructuralPlan ? plan : R.bind_data(plan)
    data = R.entry_data(bp)
    raw_names = keys(R.entry_data(bp; derived = false))
    derived_names = Tuple(k for k in keys(data) if !(k in raw_names))
    has_data = !isempty(data)
    rec_name = _rkppl_record_name(built.spec)

    layout = built.layout
    d = layout.total
    names = String.(R.coordinate_names(layout))
    catalogue = R.density_factors(built, bp)

    wanted = Symbol[]
    record_wanted(v::Real) = Float64(v)
    function record_wanted(v::Symbol)
        v in wanted || push!(wanted, v)
        v
    end

    effects, form, coupled = Int[], Float64[], Bool[]
    cell_records = Any[]
    size_ports = Symbol[]
    for (site, cell) in pairs(cells)
        for key in (:location, :log_scale, :target)
            haskey(cell, key) || throw(ArgumentError("cell $site needs `$key`"))
        end
        target_val = Float64(cell.target)
        (target_val == 0.0 || target_val == 1.0) || throw(ArgumentError(
            "a cell's target is 1.0 (centered) or 0.0 (noncentered); got $(cell.target) for cell $site"))
        owned = collect(Int, R.factor_coordinates(R.select_factors(catalogue; kind = :prior, site)))
        isempty(owned) && throw(ArgumentError(
            "cell $site: the model has no prior statement for a parameter of that name"))
        pieces = _rkppl_cell_length_pieces(built, owned, size_ports)
        append!(effects, owned)
        append!(form, fill(target_val, length(owned)))
        append!(coupled, fill(PreWarmupHMC.cell_coupled(site, cell), length(owned)))
        loc_ep = record_wanted(cell.location)
        ls_ep = record_wanted(cell.log_scale)
        push!(cell_records, (; site, count = length(owned), owned, target = target_val, pieces, loc = loc_ep,
                               ls = ls_ep))
    end
    allunique(effects) || throw(ArgumentError("cells must own disjoint coordinates"))
    shared = setdiff(1:d, effects)
    # The layout under any runtime data (the inputs entry's binding), checked against the exemplar's.
    cell_runs = [_rkppl_cell_runs(built, rec.owned) for rec in cell_records]
    total = layout.packed_total
    layout_kernel = nothing
    if all(!isnothing, cell_runs) && (!(total isa Symbol) || haskey(built.spec.ports, total))
        layout_kernel, layout_fn = _rkppl_layout_kernel(built, bp, cell_runs, [rec.target for rec in cell_records],
                                                        total, has_data, rec_name)
        got = Base.invokelatest(layout_fn, data)
        got == (effects, shared, form) || error(
            "online_rkppl_model: the runtime layout it derived from ReactiveKernelsPPL's gives $got on the exemplar's " *
            "data, not the model's (effects, shared, form) = $((effects, shared, form)); please report this")
    end
    noise_ep = noise_log_scale === nothing ? nothing : record_wanted(noise_log_scale)

    # Validate shapes of queried endpoints once via forward query (zero Enzyme compilation).
    ep_kind = Dict{Symbol,Symbol}()
    if !isempty(wanted)
        u0 = zeros(d)
        selection = Tuple(wanted)
        query = R.prepare_query(built, bp, selection)
        raw_ex = Base.invokelatest(query, u0)
        exemplars = length(wanted) == 1 ? (raw_ex,) : raw_ex
        ex_map = Dict{Symbol,Any}(w => ex for (w, ex) in zip(wanted, exemplars))
        for rec in cell_records
            member_dims = nothing
            dims_loaded = false
            for ep in (rec.loc, rec.ls)
                ep isa Symbol || continue
                v = ex_map[ep]
                if v isa AbstractVector{<:AbstractArray{<:Real}} && !dims_loaded
                    member_dims = PreWarmupHMC._cell_member_dims(built, bp, rec.owned, u0)
                    dims_loaded = true
                end
                ep_kind[ep] = PreWarmupHMC._validate_cell_endpoint(v, ep, rec.site, rec.count, member_dims)
            end
        end
        if noise_ep !== nothing
            v = ex_map[noise_ep]
            v isa Real || throw(ArgumentError(
                "`noise_log_scale` must name a scalar model value; `$noise_ep` has type $(typeof(v))"))
            ep_kind[noise_ep] = :scalar
        end
        PreWarmupHMC._check_prior_reads(query, u0, effects, names)
    end
    site_blocks = accumulate((r, rec) -> last(r) .+ (1:rec.count), cell_records; init = 0:0)
    centre_plan = PreWarmupHMC.centre_layout(built, bp, cells, site_blocks, effects)

    # 1. Closed runtime-data density kernel via AD over RKPPL's public `entry_kernel`.
    # The kernel calls the ADValueAndGradientKernel const by its bare name (ReactiveKernels >= 0.1.587).
    lp_port = R.workflow_wants(:sampler)
    vg_sym = gensym(:online_rkppl_vg)
    dens_k_sym = gensym(:online_rkppl_density)
    if has_data
        lp_spec = R.entry_kernel(built, bp; want = :sampler, record = rec_name)
        vg_kernel = ReactiveKernels.ad_value_and_gradient_kernel(
            lp_spec, backend; active = :unconstrained, want = lp_port)
        Core.eval(@__MODULE__, :(const $vg_sym = $vg_kernel))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $dens_k_sym(x, data) = begin
            res = $vg_sym(x, data)
            lp = res[1]
            gx = res[2]
        end))
    else
        lp_spec = ReactiveKernels.extract(built.spec; have = (:unconstrained,), want = (lp_port,))
        vg_kernel = ReactiveKernels.ad_value_and_gradient_kernel(
            lp_spec, backend; active = :unconstrained, want = lp_port)
        Core.eval(@__MODULE__, :(const $vg_sym = $vg_kernel))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $dens_k_sym(x, data) = begin
            res = $vg_sym(x)
            lp = res[1]
            gx = res[2]
        end))
    end
    density = PureKernel(getfield(@__MODULE__, dens_k_sym); have = (:x, :data), want = (:lp, :gx))

    # 2. Closed runtime-data prior & prior_rows kernels.
    prior_wants = Tuple(unique(Symbol[wanted..., size_ports...]))
    arg_syms = [Symbol(:_a_, i) for i in eachindex(prior_wants)]
    arg_map = Dict{Symbol,Symbol}(w => a for (w, a) in zip(prior_wants, arg_syms))

    prior_k_sym = gensym(:online_rkppl_prior)
    prior_rows_fn_sym = gensym(:online_rkppl_prior_rows_fn)
    prior_rows_k_sym = gensym(:online_rkppl_prior_rows)
    prior_cut_sym = gensym(:online_rkppl_prior_cut)

    pack_fn_sym = gensym(:online_rkppl_pack_prior)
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
    lam_ex = noise_ep === nothing ? 0.0 : :(1.0 * $(arg_map[noise_ep]))
    push!(pack_body, :((mu, ls, $lam_ex)))

    if isempty(prior_wants)
        # Constant endpoints and static cell lengths: no graph evaluation needed.
        Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $pack_fn_sym(q)
            $(pack_body...)
        end))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $prior_k_sym(q, data) = begin
            pr = $pack_fn_sym(q)
            mu = pr[1]
            ls = pr[2]
            lambda = pr[3]
        end))
    else
        prior_cut = has_data ?
            R.entry_kernel(built, bp; want = prior_wants, record = rec_name) :
            ReactiveKernels.extract(built.spec; have = (:unconstrained,), want = prior_wants)
        Core.eval(@__MODULE__, :(const $prior_cut_sym = $prior_cut))
        Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $pack_fn_sym($(arg_syms...))
            $(pack_body...)
        end))
        lhs = length(prior_wants) == 1 ? arg_syms[1] : Expr(:tuple, arg_syms...)
        cut_call = has_data ? :($prior_cut_sym(q, data)) : :($prior_cut_sym(q))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $prior_k_sym(q, data) = begin
            $lhs = $cut_call
            pr = $pack_fn_sym($(arg_syms...))
            mu = pr[1]
            ls = pr[2]
            lambda = pr[3]
        end))
    end
    prior_spec = getfield(@__MODULE__, prior_k_sym)
    prior = PureKernel(prior_spec; have = (:q, :data), want = (:mu, :ls, :lambda))

    Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $prior_rows_fn_sym(X, data)
        N = size(X, 1)
        d = size(X, 2)
        q0 = zeros(d)
        if N >= 1
            for i in 1:d
                q0[i] = X[1, i]
            end
        end
        p0 = $prior_spec(q0, data)
        J = length(p0[1])
        MU = zeros(N, J)
        LS = zeros(N, J)
        LAMBDA = zeros(N)
        for b in 1:N
            q = zeros(d)
            for i in 1:d
                q[i] = X[b, i]
            end
            pr = $prior_spec(q, data)
            mu = pr[1]
            ls = pr[2]
            for j in 1:J
                MU[b, j] = mu[j]
                LS[b, j] = ls[j]
            end
            LAMBDA[b] = pr[3]
        end
        (MU, LS, LAMBDA)
    end))
    Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $prior_rows_k_sym(X, data) = begin
        pr = $prior_rows_fn_sym(X, data)
        MU = pr[1]
        LS = pr[2]
        LAMBDA = pr[3]
    end))
    prior_rows = PureKernel(getfield(@__MODULE__, prior_rows_k_sym); have = (:X, :data), want = (:MU, :LS, :LAMBDA))

    # 3. Closed runtime-data pullback & pullback_rows kernels.
    pb_k_sym = gensym(:online_rkppl_pullback)
    pb_rows_k_sym = gensym(:online_rkppl_pullback_rows)
    if isempty(wanted)
        # Constant endpoints and no noise_log_scale: exact zero pullback with zero AD cost.
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $pb_k_sym(q, cmu, cls, clambda, data) = begin
            out = online_zero_pullback(q)
        end))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $pb_rows_k_sym(X, CMU, CLS, CL, data) = begin
            OUT = online_zero_pullback_rows(X)
        end))
    else
        inner_fn_sym = gensym(:online_rkppl_inner_fn)
        h_k_sym = gensym(:online_rkppl_h_kernel)
        pb_vg_sym = gensym(:online_rkppl_pb_vg)
        pb_rows_fn_sym = gensym(:online_rkppl_pb_rows_fn)
        inner_body = Any[noise_ep === nothing ? :(h = 0.0) : :(h = clambda * $(arg_map[noise_ep])), :(offset = 0)]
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
        Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $inner_fn_sym(cmu, cls, clambda, $(arg_syms...))
            $(inner_body...)
        end))
        lhs = length(prior_wants) == 1 ? arg_syms[1] : Expr(:tuple, arg_syms...)
        cut_call = has_data ? :($prior_cut_sym(q, data)) : :($prior_cut_sym(q))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $h_k_sym(q, cmu, cls, clambda, data) = begin
            $lhs = $cut_call
            h = $inner_fn_sym(cmu, cls, clambda, $(arg_syms...))
        end))
        pb_vg = ReactiveKernels.ad_value_and_gradient_kernel(
            getfield(@__MODULE__, h_k_sym), backend; active = :q, want = :h)
        Core.eval(@__MODULE__, :(const $pb_vg_sym = $pb_vg))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $pb_k_sym(q, cmu, cls, clambda, data) = begin
            res = $pb_vg_sym(q, cmu, cls, clambda, data)
            out = res[2]
        end))
        Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $pb_rows_fn_sym(X, CMU, CLS, CL, data)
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
                res = $pb_vg_sym(q, cmu, cls, CL[b], data)
                g = res[2]
                for i in 1:d
                    OUT[b, i] = g[i]
                end
            end
            OUT
        end))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $pb_rows_k_sym(X, CMU, CLS, CL, data) = begin
            OUT = $pb_rows_fn_sym(X, CMU, CLS, CL, data)
        end))
    end
    pullback = PureKernel(getfield(@__MODULE__, pb_k_sym); have = (:q, :cmu, :cls, :clambda, :data), want = :out)
    pullback_rows = PureKernel(getfield(@__MODULE__, pb_rows_k_sym);
                               have = (:X, :CMU, :CLS, :CL, :data), want = :OUT)

    centres = _rkppl_centres(built, bp, centre_plan, cell_records, size_ports, has_data, rec_name, backend)
    columns = [(; site = cell_records[g.index].site, g.width, plate = g.port !== nothing)
               for g in centre_plan.groups if g.column == 1]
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
function _rkppl_centres(built, bp, centre_plan, records, size_ports, has_data, rec_name, backend)
    R = ReactiveKernelsPPL
    (; layout, slots, wanted, exemplar, groups, blocks) = centre_plan
    ports = unique([size_ports; Symbol[g.port for g in groups if g.port !== nothing]])
    (; width, declared, counts) = layout
    pool, names = layout.candidates, wanted
    wants = Tuple(unique([names; ports]))
    arg_syms = [Symbol(:_f_, i) for i in eachindex(wants)]
    args = Dict(w => a for (w, a) in zip(wants, arg_syms))
    levels = layout.levels
    spec_name, pack_name, cut_name = gensym(:centre_features), gensym(:pack_features), gensym(:feature_cut)
    if width == 0
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $spec_name(q, data) = begin
            features = zeros(0, 0)
        end))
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
        Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $pack_name($(arg_syms...))
            $(body...)
        end))
        cut = has_data ? R.entry_kernel(built, bp; want = wants, record = rec_name) :
            ReactiveKernels.extract(built.spec; have = (:unconstrained,), want = wants)
        Core.eval(@__MODULE__, :(const $cut_name = $cut))
        lhs = length(wants) == 1 ? only(arg_syms) : Expr(:tuple, arg_syms...)
        call = has_data ? :($cut_name(q, data)) : :($cut_name(q))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $spec_name(q, data) = begin
            $lhs = $call
            features = $pack_name($(arg_syms...))
        end))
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
            cells_fn, cells_name = gensym(:candidate_cells_fn), gensym(:candidate_cells)
            Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $cells_fn($(arg_syms...))
                $(cells_body...)
            end))
            Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $cells_name(X, data) = begin
                q = few_row(X, 1)
                $lhs = $call
                out = $cells_fn($(arg_syms...))
            end))
            candidate_cells = PureKernel(getfield(@__MODULE__, cells_name); have = (:X, :data), want = :out)
        end
    end
    spec = getfield(@__MODULE__, spec_name)
    features = PureKernel(spec; have = (:q, :data), want = :features)
    pb_name, h_name, vg_name = gensym(:feature_pullback), gensym(:feature_inner), gensym(:feature_vg)
    if width == 0
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $pb_name(q, C, data) = begin
            out = online_zero_pullback(q)
        end))
    else
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $h_name(q, C, data) = begin
            F = $spec_name(q, data)
            h = online_feature_inner(F, C)
        end))
        vg = ReactiveKernels.ad_value_and_gradient_kernel(getfield(@__MODULE__, h_name), backend;
                                                         active = :q, want = :h)
        Core.eval(@__MODULE__, :(const $vg_name = $vg))
        Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $pb_name(q, C, data) = begin
            result = $vg_name(q, C, data)
            out = result[2]
        end))
    end
    rows_name, rows_fn = gensym(:feature_rows), gensym(:feature_rows_fn)
    pb_rows_name, pb_rows_fn = gensym(:feature_pullback_rows), gensym(:feature_pb_rows_fn)
    Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $rows_fn(X, data)
        N = size(X, 1)
        d = size(X, 2)
        q = zeros(d)
        if N > 0
            q = few_row(X, 1)
        end
        F0 = $spec_name(q, data)
        J = size(F0, 1)
        out = zeros(N, J * $width)
        for b in 1:N
            F = $spec_name(few_row(X, b), data)
            for k in 1:$width
                for j in 1:J
                    out[b, (k - 1) * J + j] = F[j, k]
                end
            end
        end
        out
    end))
    Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $rows_name(X, data) = begin
        out = $rows_fn(X, data)
    end))
    Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $pb_rows_fn(X, C, data)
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
            g = $pb_name(few_row(X, b), cot, data)
            for i in 1:d
                out[b, i] = g[i]
            end
        end
        out
    end))
    Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $pb_rows_name(X, C, data) = begin
        out = $pb_rows_fn(X, C, data)
    end))
    cells_part = isempty(pool) ? (;) :
        (; centre_declared = declared, centre_maximum = layout.maximum, centre_candidates = pool, centre_cells = layout.cells,
           centre_sites = layout.sites, centre_counts = counts, candidate_cells)
    chart = (; centre_width = width, cells_part..., features,
       feature_pullback = PureKernel(getfield(@__MODULE__, pb_name); have = (:q, :C, :data), want = :out),
       feature_rows = PureKernel(getfield(@__MODULE__, rows_name); have = (:X, :data), want = :out),
       feature_pullback_rows = PureKernel(getfield(@__MODULE__, pb_rows_name); have = (:X, :C, :data), want = :out))
    maximum(levels; init = 1) == 1 && return chart
    kernel, fn = _rkppl_chart_levels(built, bp, records, groups, levels, ports, has_data, rec_name)
    got = Base.invokelatest(fn, R.entry_data(bp))
    expected = Tuple(PreWarmupHMC.centre_level_positions(levels, blocks))
    got == expected || error("online_rkppl_model: the chart's levels it derived from ReactiveKernelsPPL's layout give " *
                             "$got on the exemplar's data, not the cells' $expected; please report this")
    merge(chart, (; centre_levels = maximum(levels), chart_levels = kernel))
end

# The positions of each level's effects among the effects (`centre_levels`, src/target.jl), under the runtime data: a
# pure kernel `data -> levels`, a tuple with one vector a level, and its @traceable function. The cells' lengths come
# from the layout's runtime ports, as in the prior and the features.
function _rkppl_chart_levels(built, bp, records, groups, levels, ports, has_data, rec_name)
    R = ReactiveKernelsPPL
    L = maximum(levels)
    ports = Tuple(ports)
    args = Dict(w => Symbol(:_s_, i) for (i, w) in enumerate(ports))
    body = Any[]
    if !isempty(ports)
        cut = has_data ? R.entry_kernel(built, bp; want = ports, record = rec_name) :
              ReactiveKernels.extract(built.spec; have = (:unconstrained,), want = ports)
        cut_sym = gensym(:online_rkppl_levels_cut)
        Core.eval(@__MODULE__, :(const $cut_sym = $cut))
        push!(body, :(u = zeros(0)))
        call = has_data ? :($cut_sym(u, data)) : :($cut_sym(u))
        lhs = length(ports) == 1 ? args[only(ports)] : Expr(:tuple, (args[w] for w in ports)...)
        push!(body, :($lhs = $call))
    end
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
    fn, kname = gensym(:online_rkppl_levels_fn), gensym(:online_rkppl_levels)
    Core.eval(@__MODULE__, :(ReactiveKernels.@traceable function $fn(data)
        $(body...)
    end))
    Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $kname(data) = begin
        levels = $fn(data)
    end))
    PureKernel(getfield(@__MODULE__, kname); have = (:data,), want = :levels), getfield(@__MODULE__, fn)
end
