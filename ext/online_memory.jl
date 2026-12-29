# A sizing pass must never allocate a control, a window or an example state.
# Count Float64 slots (also charge a slot for each flag or index). Widen before
# multiplying: the check itself runs on sizes which may not fit in an array.
# Per learning row, `held` stays for the run and `work` lives only inside a refit.
function chart_layout(family::FewChartFamily, J, p, tasks, width = family.centre_width, declared = width, sites = 0;
                      compact = false)
    family.directions >= 0 || throw(ArgumentError("directions must be nonnegative"))
    k = min(J, family.directions) * family.levels
    f = Int128(family.centre_width)
    r = few_predictors(J, p)
    control = few_control_length(J, k, p, f)
    training = few_training_rows(J, family.directions, family.centre_read)
    # Regression, randomized range finders and the shared Gaussian. The dense
    # square fits only run on small blocks. Include the candidate fold matrices.
    fixed = 12 * (control + (1 + r + f)^2 + k^2 + p * few_factor_columns(p))
    # Natively one preparation of the refit and one of the window's map into the frame stay (`few_prepared`), each with
    # every array of its method (`few_refit_hints`, `few_map_method`), and with more rows and cotangents for each
    # further level (`few_level_refit_hints`, `few_level_map_hints`). The closed kernels of a model make these arrays in
    # each call. Of an effect's features a compact chart keeps one number a row, its location (`few_row_terms`).
    d, L = J + p, family.levels
    terms = compact ? 1 : f
    level = (L - 1) * (3d + 2J + 2J*terms + p + 2)
    mapped = 13d + 6J + 3J*terms + 2p + 8 + level
    held = mapped + 5d + 14J + 3J*terms + 6p + 4r + 8 + level
    candidates = width - declared
    cap = min(candidates, family.centre_slots)
    # Charging per row for all offered slots was the dominant cost. The
    # query and its adjoint now need that width at just one point. Include
    # both the mask and gather indices and each level's selection report.
    point = candidates > 0 ? J * width : 0
    trace = Int128(sites) * cap
    # The effects' regression: its scaled and residual columns with the terms it fits. A compact chart runs it in
    # `candidate_fit`, a call of its own.
    work = J * (20 + f)
    if !compact
        # Here it is part of the method, which keeps its columns and, for each regression on the shared predictors and
        # the terms, the padded system and its QR factors (`few_basis_fit`): first on the declared terms, then, with
        # candidates, on the gathered ones.
        directions = min(J, family.directions)
        gathered = min(f, max(Int128(family.centre_slots), declared))
        held += L * (25directions + 54 + 4 * (r + 1) + 14 * (r + 1 + (cap > 0 ? declared : f))) +
                (cap > 0 ? J * (23 + gathered) + 12L * (r + 1 + gathered) : 13J)
        work = 0
    end
    fixed += 4point + 4trace * (family.levels + 1)
    # The panel, two fold residuals and winner, projected columns and
    # trial loss coexist during a scan. The selected basis is N × 2J × cap.
    # Compact workers partition those columns and share the fold bases.
    # The scan ends before the regressions start. Their concurrent padded
    # systems use at most J columns in total (or one system if wider).
    if cap > 0
        work = max(work, J * (36 + 2cap + 3declared))
    end
    # With the refit's gathered rows, the model's row queries and the shared predictors.
    work += 4d + 12 * (r + 1) + k^2
    (; control, training, fixed, held, work, mapped, point, trace)
end

function chart_layout(::EffectChartFamily, J, p, tasks, width = 0, declared = 0, sites = 0)
    # The explicitly requested per-effect profile still fits a dense Gaussian
    # and solves packed normal equations in blocks of effects.
    control = 1 + PreWarmupHMC.chart_length(J, p)
    m = p + 1
    packed = div(m * (m + 1), 2)
    # online_refit_varying caches the first two zoom levels on each worker.
    workers = min(tasks, J)
    cache = m^2 * length(ONLINE_GRID) * (1 + max(1, online_cache_slots(m)))
    fixed = 16control + 12m^2 + workers * (cache + 36packed)
    # Its refits and frame maps keep a preparation for each size of the geometric sequence 64, 128, ... below the
    # window, then the window itself (sum below 3W).
    held = 3 * (12 * (J + p) + 16J + 8p + (J == 0 ? 0 : packed + 36workers))
    (; control, training = 32, fixed, held, work = 0, mapped = 0, point = 0, trace = 0)
end

# Leave room for GC, compilation, the target and accumulating results.
chart_headroom() = div(available_memory(), 2)

function chart_budget(limit)
    limit === nothing && return chart_headroom()
    limit isa Integer && !(limit isa Bool) && 0 < limit <= typemax(Int) ||
        throw(ArgumentError("memory_limit_bytes must be a positive integer number of bytes"))
    Int(limit)
end

function chart_storage(d, J, p, C, layout, settings, depth, groups)
    rank = min(d, settings.metric_rank)
    capacity = settings.capacity
    segment = 2 * C * settings.segment
    batch = C * settings.rounds_per_batch
    # Start and step each keep two sampler buffers. Add a step exemplar,
    # input and returned copies and a working copy during a transition.
    copies = 8
    control = layout.control
    charts = 8 * (copies * (C + 2) + 16) * control
    # The saved draws and their log densities.
    store = 8 * copies * (d + 1) * C * capacity
    trees = C * (tree_height(d, depth) + d * (1 + rank) + rank)
    live = trees + d * (6C + 3 + rank + 2segment) + C * (4p + 64) + settings.flat_segments + segment
    # Group slices and worker preparations duplicate the chain fields, never
    # the complete store or window. Count the unsliced coordinator separately.
    workers = groups ? 6 * (live + C * control + 2batch*d) : 0
    # Even small prepared transitions keep records and method workspaces.
    # A 73-coordinate start, fit and step retained 11 MiB beyond the arrays
    # at 128 rows. Reserve 32 MiB, also for the separate grouped entries.
    prepared = (groups ? 2 : 1) * 32 * 2^20
    # Each simultaneous chain group may retain a point query, its
    # cotangent and work copies. Refit workers share the coordinator's window.
    workers += 4 * (groups ? C : 1) * layout.point + copies * layout.trace
    # Two padded real Fourier buffers and two lag vectors for a long positive sequence.
    workspace = prepared + 8 * (copies * live + 12batch*d + workers + 14C*capacity + (Int128(1) << depth))
    # Budget for both models of a draw, gradients, the metric's work arrays and
    # the saved-draw start. Metric directions are stored separately from tree pins.
    # The maps of the newest segment's rows and of a row a chain stay beside the window's (`few_kept_maps`).
    scratch = 8 * (layout.fixed + (segment + C) * layout.mapped + 16d * (rank + 8))
    window_row = 8 * copies * (2d + 3)
    refit_row = 8 * (layout.held + layout.work + 16d + 16rank + 64)
    (; charts, store, workspace, scratch, window_row, refit_row)
end

function PreWarmupHMC.chart_memory(built, plan; cells, noise_log_scale = nothing, backend = nothing, kwargs...)
    options = backend === nothing ? (;) : (; backend)
    t = Target(built, plan; cells, noise_log_scale, prepare = false, options...)
    PreWarmupHMC.chart_memory(t; kwargs...)
end

function PreWarmupHMC.chart_memory(@nospecialize(t::Target); chains::Integer,
        settings::OnlineSettings = PreWarmupHMC.default_settings(t; chains),
        family::ChartFamily = PreWarmupHMC.default_family(t), max_depth::Integer = settings.max_depth,
        rows::Union{Nothing,Integer} = nothing, groups::Bool = false, memory_limit_bytes = nothing,
        saved_rows::Integer = 0, refit_tasks::Integer = 1)
    requested = rows === nothing ? window_size(settings) : Int(rows)
    settings.window >= 0 && requested >= 0 && saved_rows >= 0 ||
        throw(ArgumentError("window, rows and saved_rows must be nonnegative"))
    0 < chains <= typemax(Int) && 0 <= max_depth < 63 && settings.metric_rank >= 0 &&
        settings.capacity >= 0 && settings.segment >= 0 && settings.rounds_per_batch >= 0 &&
        settings.flat_segments >= 0 || throw(ArgumentError("invalid sampler dimensions for chart memory sizing"))
    budget = chart_budget(memory_limit_bytes)
    family = PreWarmupHMC.configured_family(t, family)
    # Extremely large dimension products must fail closed even when the
    # caller supplies both a huge capacity and a huge number of chains.
    I = max(chains, requested, settings.capacity, settings.segment, settings.rounds_per_batch,
            dimension(t), saved_rows) > 2^30 ? BigInt : Int128
    C, d, p, J = I(chains), I(dimension(t)), I(length(t.shared)), I(length(t.effects))
    refit_tasks >= 1 || throw(ArgumentError("refit_tasks must be at least 1"))
    width, declared = PreWarmupHMC.centre_width(t), PreWarmupHMC.centre_declared(t)
    sites = length(PreWarmupHMC.centre_sites(t))
    layout = family isa FewChartFamily ?
        chart_layout(family, J, p, refit_tasks, width, declared, sites;
                     compact = PreWarmupHMC.compact_centres(t)) :
        chart_layout(family, J, p, refit_tasks, width, declared, sites)
    b = chart_storage(d, J, p, C, layout, settings, Int(max_depth), groups)
    fixed = b.charts + b.store + b.workspace + b.scratch
    per_row = b.window_row + b.refit_row
    # A full incoming segment is held out. The training threshold counts
    # usable earlier draws only. Filtered draws can still delay a refit.
    minimum_rows = max(I(saved_rows), 2C * settings.segment + layout.training)
    feasible = max(0, fld(budget - fixed, per_row))
    auto = rows === nothing && settings.window == 0
    chosen = auto && feasible >= minimum_rows ? Int(min(feasible, requested)) : requested
    estimate = fixed + chosen * per_row
    fits = estimate <= budget && chosen >= saved_rows && (!auto || chosen >= minimum_rows)
    breakdown = (; charts = b.charts, store = b.store, workspace = b.workspace, window = chosen * b.window_row,
                   refit = b.scratch + chosen * b.refit_row)
    dominant = argmax(breakdown)
    minimum_bytes = fixed + minimum_rows * per_row
    # A new-run alternative keeps the chain count, capacity, model and
    # search unchanged. Never silently apply it to a fixed or saved size.
    alternative = !fits && feasible >= minimum_rows ?
        (; rows = Int(min(feasible, max(requested, minimum_rows))),
           estimated_bytes = fixed + min(feasible, max(requested, minimum_rows)) * per_row) : nothing
    (; rows = chosen, requested, automatic = auto, fits, memory_limit_bytes = budget,
       candidate_count = width - declared, declared_width = declared,
       active_width = family isa FewChartFamily ? family.centre_read : 0,
       levels = family isa FewChartFamily ? family.levels : 1, dominant, minimum_bytes, alternative,
       estimated_bytes = estimate, fixed_bytes = fixed, bytes_per_row = per_row,
       chart_bytes = b.charts, store_bytes = b.store, workspace_bytes = b.workspace,
       window_bytes = breakdown.window, refit_bytes = breakdown.refit,
       control_length = layout.control, min_rows = layout.training, minimum_rows, feasible_rows = feasible)
end

function checked_chart_memory(t; kwargs...)
    m = PreWarmupHMC.chart_memory(t; kwargs...)
    if !m.fits
        advice = m.alternative === nothing ?
            "The learning minimum of $(m.minimum_rows) rows needs $(m.minimum_bytes) bytes. Increase the budget or reduce chains or capacity for a new run." :
            "For a new run settings.window = $(m.alternative.rows) fits at $(m.alternative.estimated_bytes) bytes."
        throw(ArgumentError("Chart sampling needs an estimated $(m.estimated_bytes) bytes at $(m.rows) rows " *
            "(charts $(m.chart_bytes), kept store $(m.store_bytes), workspace $(m.workspace_bytes), " *
            "window $(m.window_bytes), refit $(m.refit_bytes)). Budget $(m.memory_limit_bytes) bytes " *
            "(memory_limit_bytes). Largest component $(m.dominant). Centre layout has $(m.candidate_count) candidates, " *
            "$(m.declared_width) declared slots and up to $(m.active_width) active slots over $(m.levels) levels. $advice"))
    end
    m
end

# A resumed run's memory. Its window is the saved one and cannot shrink, so only the caller's own limit refuses it.
# The automatic budget is for choosing a new run's window. It falls as the process's peak memory rises, also by the
# very run that wrote the save, and a window shortened to fit leaves less than a row to spare. The sizes returned are
# then those at the budget the saved run needs, which the entries check again.
function resumed_chart_memory(t; memory_limit_bytes = nothing, kwargs...)
    memory_limit_bytes === nothing || return checked_chart_memory(t; memory_limit_bytes, kwargs...)
    m = PreWarmupHMC.chart_memory(t; kwargs...)
    m.fits && return m
    need, available = Int(m.estimated_bytes), available_memory()
    need <= available || @warn "The resumed run's saved window of $(m.rows) rows needs an estimated " *
        "$(Base.format_bytes(need)), more than the $(Base.format_bytes(available)) that look available. " *
        "It resumes anyway, since a saved window cannot shrink. If the process runs out of memory, the checkpoint " *
        "stays: resume it with more memory. To refuse such a resume, pass `memory_limit_bytes`."
    PreWarmupHMC.chart_memory(t; kwargs..., memory_limit_bytes = need)
end
