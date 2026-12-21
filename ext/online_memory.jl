# A sizing pass must never allocate a control, a window or an example state.
# Count Float64 slots (also charge a slot for each flag or index). Widen before
# multiplying: the check itself runs on sizes which may not fit in an array.
function chart_layout(family::FewChartFamily, J, p, tasks)
    family.directions >= 0 || throw(ArgumentError("directions must be nonnegative"))
    k = min(J, family.directions) * family.levels
    f = family.centre_width
    r = few_predictors(J, p)
    control = few_control_length(J, k, p, f)
    training = few_training_rows(J, family.directions, family.centre_read)
    # Regression, randomized range finders and the shared Gaussian. The dense
    # square fits only run on small blocks. Include the candidate fold matrices.
    fixed = 12 * (control + (1 + r + f)^2 + k^2 + p * few_factor_columns(p))
    per_row = 18J + 8r + 6J*f + 4family.levels*(J + p + J*f) + k^2
    (; control, training, fixed, per_row)
end

function chart_layout(::EffectChartFamily, J, p, tasks)
    # The explicitly requested per-effect profile still fits a dense Gaussian
    # and solves packed normal equations in blocks of effects.
    control = 1 + PreWarmupHMC.chart_length(J, p)
    m = p + 1
    packed = div(m * (m + 1), 2)
    # online_refit_varying caches the first two zoom levels on each worker.
    workers = min(tasks, J)
    cache = m^2 * length(ONLINE_GRID) * (1 + max(1, online_cache_slots(m)))
    fixed = 16control + 12m^2 + workers * (cache + 36packed)
    per_row = 16J + 8p + (J == 0 ? 0 : packed + 36workers)
    (; control, training = 32, fixed, per_row)
end

# Sys.free_memory respects the host/container reading. A job may also have
# an anonymous memory allowance below it. Use peak RSS as a conservative
# charge for the model and runtime already in the process.
function chart_headroom()
    free = Int(Sys.free_memory())
    job = tryparse(Float64, get(ENV, "KB_COMPUTE_MEMORY_GIB", ""))
    if job !== nothing && 0 < job < typemax(Int) / 2.0^30
        free = min(free, max(0, floor(Int, job * 2.0^30) - Int(Sys.maxrss())))
    end
    # Leave room for GC, compilation, the target and accumulating results.
    div(free, 2)
end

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
    store = 8 * copies * d * C * capacity
    trees = C * (tree_height(d, depth) + d * (1 + rank) + rank)
    live = trees + d * (6C + 3 + rank + 2segment) + C * (4p + 64) + settings.flat_segments + segment
    # Group slices and worker preparations duplicate the chain fields, never
    # the complete store or window. Count the unsliced coordinator separately.
    workers = groups ? 6 * (live + C * control + 2batch*d) : 0
    # Even small prepared transitions keep records and method workspaces.
    # A 73-coordinate start, fit and step retained 11 MiB beyond the arrays
    # at 128 rows. Reserve 32 MiB, also for the separate grouped entries.
    prepared = (groups ? 2 : 1) * 32 * 2^20
    # Two padded real Fourier buffers and two lag vectors for a long positive sequence.
    workspace = prepared + 8 * (copies * live + 12batch*d + workers + 14C*capacity + (Int128(1) << depth))
    # Refits and frame maps retain preparations for the geometric sequence
    # 64, 128, ... below the window, then the window itself (sum below 3W).
    # Budget for both models of a draw, gradients, work arrays and the
    # saved-draw start. Metric directions are stored separately from tree pins.
    scratch = 8 * (layout.fixed + 16d * (rank + 8))
    window_row = 8 * copies * (2d + 3)
    refit_row = 8 * (3 * (12d + layout.per_row) + 16d + 16rank + 64)
    (; charts, store, workspace, scratch, window_row, refit_row)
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
    C, d, p, J = Int128(chains), Int128(dimension(t)), Int128(length(t.shared)), Int128(length(t.effects))
    refit_tasks >= 1 || throw(ArgumentError("refit_tasks must be at least 1"))
    layout = chart_layout(family, J, p, refit_tasks)
    b = chart_storage(d, J, p, C, layout, settings, Int(max_depth), groups)
    fixed = b.charts + b.store + b.workspace + b.scratch
    per_row = b.window_row + b.refit_row
    # A full incoming segment is held out. The training threshold counts
    # usable earlier draws only. Filtered draws can still delay a refit.
    minimum_rows = max(Int(saved_rows), 2C * settings.segment + layout.training)
    feasible = max(0, fld(budget - fixed, per_row))
    auto = rows === nothing && settings.window == 0 && settings.ending === :evidence
    chosen = auto && feasible >= minimum_rows ? Int(min(feasible, requested)) : requested
    estimate = fixed + chosen * per_row
    fits = estimate <= budget && chosen >= saved_rows && (!auto || chosen >= minimum_rows)
    (; rows = chosen, requested, automatic = auto, fits, memory_limit_bytes = budget,
       estimated_bytes = estimate, fixed_bytes = fixed, bytes_per_row = per_row,
       chart_bytes = b.charts, store_bytes = b.store, workspace_bytes = b.workspace,
       window_bytes = chosen * b.window_row, refit_bytes = b.scratch + chosen * b.refit_row,
       control_length = layout.control, min_rows = layout.training, minimum_rows, feasible_rows = feasible)
end

function checked_chart_memory(t; kwargs...)
    m = PreWarmupHMC.chart_memory(t; kwargs...)
    if !m.fits
        advice = m.automatic && m.requested < m.minimum_rows ?
            "The default is too short. Set settings.window to at least $(m.minimum_rows) for a new run." :
            m.feasible_rows >= m.minimum_rows ?
            "For a new run set settings.window = $(m.feasible_rows) or lower, keeping at least $(m.minimum_rows) rows." :
            "No learning window fits with $(m.minimum_rows) required rows. Increase the budget or reduce chains or capacity for a new run."
        throw(ArgumentError("Chart sampling needs an estimated $(m.estimated_bytes) bytes at $(m.rows) rows " *
            "(charts $(m.chart_bytes), kept store $(m.store_bytes), workspace $(m.workspace_bytes), " *
            "window $(m.window_bytes), refit $(m.refit_bytes)). Budget $(m.memory_limit_bytes) bytes " *
            "(memory_limit_bytes). $advice"))
    end
    m
end
