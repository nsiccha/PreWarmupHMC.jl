# A large candidate pool is read one point at a time. Neither the window
# nor the reverse pass needs a rows × effects × pool array. The control's
# second half indexes the original query, including the declared terms.
@traceable function few_stream_start(Z, T, KL, counts, declared, slots, W)
    J = size(Z, 2)
    h = min(W, max(declared, slots))
    cap = min(slots, W - declared)
    (zeros(J), zeros(J, KL), zeros(J), zeros(J, size(T, 2)), zeros(0), zeros(J, 2 * h), zeros(length(counts) * cap))
end

@traceable function few_stream_values(F, DF)
    J = size(DF, 1)
    h = div(size(DF, 2), 2)
    out = zeros(J, h)
    for k in 1:h
        for j in 1:J
            v = DF[j, h + k]
            if (v >= 1.0) & (v <= size(F, 2))
                out[j, k] = F[j, Int(v)]
            end
        end
    end
    out
end

@traceable function few_stream_seeds(C, DF, W)
    J = size(DF, 1)
    h = div(size(DF, 2), 2)
    out = zeros(J, W)
    for k in 1:h
        for j in 1:J
            v = DF[j, h + k]
            if (v >= 1.0) & (v <= W)
                out[j, Int(v)] = C[j, k]
            end
        end
    end
    out
end

# IDs in model order with trailing zero padding. Validate them before
# accepting a chart, including integer range and the slopes of empty slots.
@traceable function few_stream_valid(control, J, p, F, L, W)
    valid = few_control_valid_levels(control, J, p, F, L)
    h = div(F, 2)
    start = length(control) - few_factor_length(p) - p - J * F
    if valid
        for j in 1:J
            previous = 0.0
            for k in 1:h
                i = start + (k - 1) * J + j
                v = control[i + h * J]
                if v == 0.0
                    valid = valid & (control[i] == 0.0)
                    previous = 1.0 * W
                else
                    valid = valid & (v > previous) & (v <= W) & (v == floor(v))
                    previous = v
                end
            end
        end
    end
    valid
end

# Map each level back to the full control. A padded column with no
# observations must not acquire a slope from roundoff in the solve.
@traceable function few_stream_put(acc, fit, ids, F, picks, idx, offset)
    n = length(idx)
    h = div(size(acc[6], 2), 2)
    DF = zeros(n, 2 * h)
    for k in 1:size(ids, 2)
        for j in 1:n
            used = false
            for b in 1:size(F, 1)
                used = used | (F[b, (k - 1) * n + j] != 0.0)
            end
            DF[j, k] = ifelse(used, fit[6][j, k], 0.0)
            DF[j, h + k] = ids[j, k]
        end
    end
    out = few_level_put(acc, (fit[1], fit[2], fit[3], fit[4], fit[5], DF), idx, offset, zeros(0, 0))
    (out[1], out[2], out[3], out[4], out[5], out[6], acc[7] .+ picks)
end

# The rows of a compact chart hold one number an effect, never one a slot: `rows` gives each effect's location `e` plus
# its slopes times its slots' values, and `reverse_rows` takes the cotangents of those locations. The row functions of
# few_chart.jl and few_family.jl read a location as one feature of slope 1 with no intercept (`few_row_terms`).
#
# For a native method these calls reference ordinary Julia functions.
# Closed entries bind the same names to the model's point kernels (`few_closed_stream`).
function few_stream_definitions(names, features, pullback, width; native = false)
    score = native ? :few_native_pick_panel : :few_pick_panel
    effects_fit = native ? :few_native_effects : :few_effects_fit_features
    (; panel, pick, gather, fit, point, rows, back, reverse_rows) = names
    (
    :(function $panel(X, idx, offset, width, data)
        n = length(idx)
        out = zeros(size(X, 1), 8 * n)
        for b in 1:size(X, 1)
            F = $features(few_row(X, b), data)
            for k in 1:width
                for j in 1:n
                    out[b, (k - 1) * n + j] = F[idx[j], offset + k]
                end
            end
        end
        out
    end),
    few_pick_definition(pick, panel, score, native ? :(few_panel_reader(X, idx, data)) : :data),
    :(function $gather(X, idx, ids, data)
        n = length(idx)
        h = size(ids, 2)
        out = zeros(size(X, 1), n * h)
        if h > 0
            for b in 1:size(X, 1)
                F = $features(few_row(X, b), data)
                for k in 1:h
                    for j in 1:n
                        slot = Int(ids[j, k])
                        if slot > 0
                            out[b, (k - 1) * n + j] = F[idx[j], slot]
                        end
                    end
                end
            end
        end
        out
    end),
    :(function $fit(acc, X, Z0, G0, S0, T, w, Kb, idx, offset, chains, cells, counts, declared, slots, W, ridge, omega, data)
        n = length(idx)
        K = min(Kb, n)
        Z = few_level_columns(Z0, idx)
        G = few_level_columns(G0, idx)
        S = few_level_columns(S0, idx)
        local_cells = zeros(n)
        ids = zeros(n, declared)
        for j in 1:n
            local_cells[j] = cells[idx[j]]
            for k in 1:declared
                ids[j, k] = 1.0 * k
            end
        end
        Fd = $gather(X, idx, ids, data)
        base = $effects_fit(Z, G, S, T, Fd, w, omega, K, ridge)
        Yc = few_centre_target(Z, G, S, base[1], base[2])
        P = W - declared
        picks = $pick(T, Fd, Yc, S, base[1], base[2], w, chains, local_cells, counts, declared, slots, P, X, idx, data)
        picked = false
        for i in 1:length(picks)
            picked = picked | (picks[i] > 0.0)
        end
        if picked
            act = few_active_slots(local_cells, counts, declared, W, picks, min(slots, P))
            selected = few_gather_features(zeros(0, 0), act, div(size(acc[6], 2), 2))[2]
            F = $gather(X, idx, selected, data)
            final = $effects_fit(Z, G, S, T, F, w, omega, K, ridge)
            result = few_stream_put(acc, final, selected, F, picks, idx, offset)
        else
            result = few_stream_put(acc, base, ids, Fd, picks, idx, offset)
        end
        result
    end),
    :(function $point(q, DF, data)
        if size(DF, 2) == 0
            values = zeros(0, 0)
        else
            values = few_stream_values($features(q, data), DF)
        end
        values
    end),
    :(function $rows(X, e, DF, data)
        J = size(DF, 1)
        out = zeros(size(X, 1), J)
        for b in 1:size(X, 1)
            at = few_feature_location(e, DF, $point(few_row(X, b), DF, data))
            for j in 1:J
                out[b, j] = at[j]
            end
        end
        out
    end),
    :(function $back(q, C, DF, data)
        if size(DF, 2) == 0
            gradient = zeros(length(q))
        else
            gradient = $pullback(q, few_stream_seeds(C, DF, $width), data)
        end
        gradient
    end),
    :(function $reverse_rows(X, C, DF, data)
        out = zeros(size(X, 1), size(X, 2))
        for b in 1:size(X, 1)
            g = $back(few_row(X, b), few_feature_cotangents(few_row(C, b), DF, div(size(DF, 2), 2)), DF, data)
            for i in 1:size(X, 2)
                out[b, i] = g[i]
            end
        end
        out
    end))
end

const STREAM_NAMES = (; panel = :few_native_panel, pick = :few_native_pick, gather = :few_native_gather,
                        fit = :few_native_fit, point = :few_native_point, rows = :few_native_rows,
                        back = :few_native_back, reverse_rows = :few_native_reverse_rows)
few_stream_query(q, d) = d.values(q, d.data)
few_stream_pullback(q, C, d) = d.pullback(q, C, d.data)
for definition in few_stream_definitions(STREAM_NAMES, :few_stream_query, :few_stream_pullback, :(data.width); native = true)
    Core.eval(@__MODULE__, definition)
end

# The compact fit is a native binding of the level method. Its queries borrow
# target buffers, so only the work on the resulting numbers may run in parallel.
few_tasks() = get(task_local_storage(), :prewarmuphmc_refit_tasks, 1)::Int

# Keep each cell's effects together and in their original order: the loss
# sums over them before solving for the directions. Cell IDs can have gaps
# and a matrix column's effects need not be consecutive.
function few_pick_groups(cells, done, tasks)
    members = [Int[] for _ in eachindex(done)]
    for j in eachindex(cells)
        c = Int(cells[j])
        c > 0 && done[c] == 0 && push!(members[c], j)
    end
    live = findall(!isempty, members)
    sort!(live; by = c -> length(members[c]), rev = true)
    nt = min(tasks, length(live))
    [(cs, reduce(vcat, members[cs])) for cs in (live[i:nt:end] for i in 1:nt)]
end

function few_native_pick_panel(best, panel, offset, width, base, GB, RES, held, fold, w, cells,
                               declared, UF, cap, count, done, picks)
    tasks = few_tasks()
    if tasks <= 1 || length(count) <= 1
        return few_pick_panel(best, panel, offset, width, base, GB, RES, held, fold, w, cells,
                              declared, UF, cap, count, done, picks)
    end
    J = length(cells)
    limit, chosen, winners = map(copy, best)
    @sync for (cs, js) in few_pick_groups(cells, done, tasks)
        Threads.@spawn begin
            # Only index lists and the worker's own output and scratch are
            # private. In particular no worker copies the window or fold basis.
            columns(n) = [k * J + j for k in 0:n-1 for j in js]
            cols = columns(2)
            local_id = Dict(c => i for (i, c) in enumerate(cs))
            ids = [Float64(local_id[Int(cells[j])]) for j in js]
            prior = (view(best[1], cs), view(best[2], cs), view(best[3], :, cols))
            basis = (view(base[1], :, js), base[2], base[3], view(base[4], :, columns(2declared)), view(base[5], js))
            part = few_pick_panel(prior, view(panel, :, columns(width)), offset, width, basis,
                                  view(GB, :, columns(2cap)), view(RES, :, cols), view(held, :, js),
                                  fold, w, ids, declared, view(UF, js, :), cap, count[cs], done[cs],
                                  picks[[(c - 1) * cap + i for c in cs for i in 1:cap]])
            limit[cs] .= part[1]
            chosen[cs] .= part[2]
            winners[:, cols] .= part[3]
        end
    end
    (limit, chosen, winners)
end

# Tag only the compact binding's gathered columns. The emitted and native
# fits use the same factorization and solve; Julia can schedule independent
# right-hand sides and keep a factor for consecutive identical designs.
struct FewBasis <: AbstractMatrix{Float64}
    values::Matrix{Float64}
end
Base.size(F::FewBasis) = size(F.values)
Base.getindex(F::FewBasis, i::Int, j::Int) = F.values[i, j]

few_native_effects(Z, G, S, T, F, w, omega, K, ridge) =
    few_effects_fit_features(Z, G, S, T, FewBasis(F), w, omega, K, ridge)

function few_basis_fit(T, F::FewBasis, Y, w, ridge)
    J = size(Y, 2)
    nf = div(size(F, 2), max(J, 1))
    q = 1 + size(T, 2) + nf
    coef = zeros(q, J)
    W = 0.0
    for b in eachindex(w)
        W += w[b]
    end
    # Keep simultaneous padded QR systems within the refit's linear workspace.
    nt = min(few_tasks(), max(1, div(J, q)))
    function solve(js)
        factor = few_basis_factor(T, F.values, w, ridge, J, first(js), W)
        for j in js
            if j != first(js) && !all(k -> isequal(view(F.values, :, k * J + j),
                                                    view(F.values, :, k * J + j - 1)), 0:nf-1)
                factor = few_basis_factor(T, F.values, w, ridge, J, j, W)
            end
            coef[:, j] .= few_basis_column(factor, Y, w, j)
        end
    end
    if nt == 1
        J > 0 && solve(1:J)
    else
        @sync for js in Iterators.partition(1:J, cld(J, nt))
            Threads.@spawn solve(js)
        end
    end
    coef
end

# Filter the scatter plan once per panel. The query borrows its model
# values for one point, and only the requested slots are broadcast across
# effects. Custom targets can still fill one complete point in place.
struct FewPanelReader
    values::NativeFeatures
    panel::Matrix{Float64}
    buf::Matrix{Float64}
    q::Vector{Float64}
end

few_panel_reader(X, idx, data) = data
function few_panel_reader(X, idx, d::NamedTuple{(:values, :pullback, :data, :width), T}) where
                         {T<:Tuple{NativeFeatures, Any, Any, Any}}
    v = d.values
    width = v.values! isa PreWarmupHMC.PreparedCentreValues ? 8 : v.F
    FewPanelReader(v, zeros(size(X, 1), 8length(idx)), zeros(v.J, width), zeros(size(X, 2)))
end

function few_native_panel(X, idx, offset, width, d::NamedTuple{(:values, :pullback, :data, :width), T}) where
                         {T<:Tuple{NativeFeatures, Any, Any, Any}}
    few_native_panel(X, idx, offset, width, few_panel_reader(X, idx, d))
end

# The next panel can overwrite this one once every scoring task has joined.
function few_native_panel(X, idx, offset, width, reader::FewPanelReader)
    read! = reader.values.values!
    if read! isa PreWarmupHMC.PreparedCentreValues
        slots = [PreWarmupHMC.CentreSlot[(k - offset, at, logged) for (k, at, logged) in cell
                                        if offset < k <= offset + width] for cell in read!.slots]
        subset! = PreWarmupHMC.PreparedCentreValues(read!.query, read!.single, read!.blocks, slots)
        return few_fill_panel!(reader, subset!, X, idx, 0, width)
    end
    few_fill_panel!(reader, read!, X, idx, offset, width)
end

function few_fill_panel!(reader, read!, X, idx, offset, width)
    N, n = size(X, 1), length(idx)
    out, buf, q = reader.panel, reader.buf, reader.q
    width < 8 && fill!(view(out, :, width*n+1:8n), 0.0)
    for b in 1:N
        copyto!(q, view(X, b, :))
        fill!(buf, 0.0)
        read!(buf, q)
        for k in 1:width, j in 1:n
            out[b, (k - 1) * n + j] = buf[idx[j], offset + k]
        end
    end
    out
end

function few_stream_bindings(b, width)
    b.features isa PureKernel && return few_closed_stream(b, width)
    values, pullback = b.features, b.feature_pullback
    setup(data) = (; values, pullback, data, width)
    merge(b, (; features = (q, DF, data) -> few_native_point(q, DF, setup(data)),
                feature_rows = (X, e, DF, data) -> few_native_rows(X, e, DF, setup(data)),
                feature_pullback = (q, C, DF, data) -> few_native_back(q, C, DF, setup(data)),
                feature_pullback_rows = (X, C, DF, data) -> few_native_reverse_rows(X, C, DF, setup(data)),
                candidate_fit = (acc, X, Z, G, S, T, w, Kb, idx, offset, chains, cells, counts, declared,
                                 slots, W, ridge, omega, data) ->
                    few_native_fit(acc, X, Z, G, S, T, w, Kb, idx, offset, chains, cells, counts,
                                   declared, slots, W, ridge, omega, setup(data))))
end

function few_closed_stream(model, width)
    scope = runtime_functions(few_stream_definitions(STREAM_NAMES, :few_stream_query, :few_stream_pullback, width),
                              (; few_stream_query = model.features.spec, few_stream_pullback = model.feature_pullback.spec))
    fns = map(name -> RuntimeValue(name, scope[name]), STREAM_NAMES)
    binding(fn, args...) = closed_kernel(:stream, args, Any[:(out = $fn($(args...)))]; want = :out)
    merge(model, (; features = binding(fns.point, :q, :DF, :data),
                    feature_rows = binding(fns.rows, :X, :e, :DF, :data),
                    feature_pullback = binding(fns.back, :q, :C, :DF, :data),
                    feature_pullback_rows = binding(fns.reverse_rows, :X, :C, :DF, :data),
                    candidate_fit = binding(fns.fit, :acc, :X, :Z, :G, :S, :T, :w, :Kb, :idx, :offset, :chains,
                                            :cells, :counts, :declared, :slots, :W, :ridge, :omega, :data)))
end

# For a model query the chosen columns are just another scatter plan over the same
# borrowed values and reverse buffers. Keep the query's order (including a value
# used both directly and logged). A missing feature of a cell stays zero.
struct FewQuerySlots
    values!::PreWarmupHMC.PreparedCentreValues
    logs::Bool
end

function few_query_slots(v::PreWarmupHMC.PreparedCentreValues, ids)
    slots = similar(v.slots)
    logs = false
    for (i, block) in enumerate(v.blocks)
        sl = slots[i] = PreWarmupHMC.CentreSlot[]
        isempty(block) && continue
        columns = Dict{Int,Int}()
        for k in axes(ids, 2)
            id = ids[first(block), k]
            # Fitted picks are per cell. A supplied chart may pick per effect.
            all(j -> ids[j, k] == id, block) || return nothing
            if id >= 1
                haskey(columns, Int(id)) && return nothing
                columns[Int(id)] = k
            end
        end
        for (id, at, logged) in v.slots[i]
            k = get(columns, id, 0)
            k == 0 && continue
            push!(sl, (k, at, logged))
            logs |= logged
        end
    end
    FewQuerySlots(PreWarmupHMC.PreparedCentreValues(v.query, v.single, v.blocks, slots), logs)
end

# A hand-written callback takes the full pool. Use the same selection as the
# closed kernels, applied once to linear indices instead of to every new point.
struct FewPoolSlots
    pool::Matrix{Float64}
    indices::Matrix{Int}
end

# A worker's frame already versions its private chart in few_frame_chart!.
# Standalone few_frame callers can change DF in place, so compare the IDs
# themselves there. A change to the slopes alone keeps the same plan.
mutable struct FewSlotBinding{B} <: Function
    binding::B
    cache::Union{Nothing,FewChartCache}
    version::Int
    ids::Matrix{Float64}
    plan::Union{Nothing,FewQuerySlots,FewPoolSlots}
end
FewSlotBinding(b, cache = nothing) = FewSlotBinding(b, cache, -1, zeros(0, 0), nothing)

few_slot_query(b::NativeFeatures) = b.values!
few_slot_query(b::NativeFeaturePullback) =
    b.pullback! isa PreWarmupHMC.PreparedCentrePullback ? b.pullback!.values! : nothing

function few_slots!(f::FewSlotBinding, DF)
    cache = f.cache
    cache !== nothing && f.version == cache.version && return f.plan
    J, h = size(DF, 1), div(size(DF, 2), 2)
    ids = view(DF, :, h+1:2h)
    if f.plan === nothing || f.ids != ids
        read! = few_slot_query(f.binding)
        plan = read! isa PreWarmupHMC.PreparedCentreValues ? few_query_slots(read!, ids) : nothing
        if plan === nothing
            pool = zeros(J, f.binding.F)
            indices = few_stream_values(reshape(1:length(pool), size(pool)), DF)
            plan = FewPoolSlots(pool, Int.(indices))
        end
        f.ids = copy(ids)
        f.plan = plan
    end
    cache === nothing || (f.version = cache.version)
    f.plan
end

function (f::FewSlotBinding{NativeFeatures})(dest, q, DF, data)
    plan = few_slots!(f, DF)
    if plan isa FewQuerySlots
        plan.values!(dest, q)
    else
        fill!(plan.pool, 0.0)
        _native_fill!(f.binding.values!, plan.pool, q)
        for i in eachindex(dest, plan.indices)
            j = plan.indices[i]
            dest[i] = j == 0 ? 0.0 : plan.pool[j]
        end
    end
    dest
end

function (f::FewSlotBinding{NativeFeaturePullback})(dest, x, C, DF, data)
    plan = few_slots!(f, DF)
    fill!(dest, 0.0)
    if plan isa FewQuerySlots
        back! = f.binding.pullback!::PreWarmupHMC.PreparedCentrePullback
        PreWarmupHMC._centre_pullback!(back!, dest, x, C, plan.values!, plan.logs)
    else
        # The seed is read-only to the callback. Every selected entry is
        # overwritten, and a new selection starts with a fresh zero pool.
        for i in eachindex(C, plan.indices)
            j = plan.indices[i]
            j == 0 || (plan.pool[j] = C[i])
        end
        _native_fill!(f.binding.pullback!, dest, x, plan.pool)
    end
    dest
end

# The interpreter and emitted graphs use the point bindings from few_stream_definitions.
# In a prepared Julia frame write their results straight into the method's buffers.
function few_slot_bindings(model, stream, cache)
    values, back = model.features, model.feature_pullback
    values isa NativeFeatures && back isa NativeFeaturePullback || return few_frame_features(stream, false)
    binding(name, b) = BlackBoxKernel(name; native = NativeBinding(getproperty(stream, name);
        prepare_into = (_...) -> FewSlotBinding(b, cache)))
    (; features = binding(:features, values), feature_pullback = binding(:feature_pullback, back))
end
