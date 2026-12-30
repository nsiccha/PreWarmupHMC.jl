# The warm-up that learns its chart and its kept draws as resumable
# entries over all chains, written so that they emit to portable C++ (ReactiveKernels' record ABI):
#
# - `start(inputs, X0) -> state`: every chain's log density and gradient at its starting point, the rest of the
#   state empty (`phase` 0) and the reports empty: the whole record `step` takes;
# - `carried(inputs, X0, control, log_step) -> state`: carried-chart start from warm positions, a previous chart
#   `control` and per-chain `log_step`; validates the chart and maps into its frame without extra model gradients to
#   enter `phase` 2 directly (falling back cleanly to `phase` 0 cold learning on any failure);
# - `draws(inputs, D, GD, logw, ndraws) -> (control, X0, numbers, used)`: a chart fitted from carried draws (the first
#   `ndraws` of the window's `rows` columns), their gradients and log weights with the learning's refit, and the draws
#   the chains start from, for `carried` to start from;
# - `step(inputs, state) -> (state, finished, reports)`: from a state to the next report point. Phase 0 searches every
#   chain's step size and runs the first learning segment; phase 1 runs one learning segment (`learn!`), and the call
#   in which learning ends also starts the stream (`stream_start!`, phase 3), as the coordinator's does; phase 2, which
#   only `carried` returns, starts the stream (searching any non-finite `log_step` entries in the carried frame) and
#   runs it to its first batch; phase 3 runs it to its next batch; phase 4 is done, with `X` updated to the chains'
#   final model positions and `next_control` refitted once from the stream's kept draws while `control` stays equal to
#   the frozen sampling chart.
#   The host only calls `step` until `finished`: when learning ends, when a chain's warm-up ends and when to stop are
#   decided inside. The stream ends on evidence, not on a number of draws (online_ess.jl): once the smallest bulk and
#   tail ESS over all coordinates of the chains that count reach `ess_target`, the largest rank-normalized R-hat
#   is below `rhat_below`, and so is the largest R-hat over every chain with at least 8 kept draws, counted or not
#   (but for counted chains left out because their region holds a negligible share of the mass, online_mass.jl),
#   looked at every `look_every` kept draws of the median chain. A host that must end earlier
#   passes `stop = true` to its next call: that call ends the run as the evidence would (a last look, the counted
#   chains, `X`, `next_control`) and reports `stopped`.
#
# The variates are counter-based (`nuts_variates`, one seed per chain): chain `c`'s
# k-th draw is number k of `seeds[c]`, a NUTS transition's or a step-size search's, so a run is the same whatever calls
# it is cut into.
#
# What the model and its chart contribute enters through bindings (`online_native_bindings` and
# `online_closed_bindings` in online_entries_build.jl): the NUTS segment and the log density with its gradient, in the
# model's own coordinates and in a chart's frame, the chart's maps on many points, the refit, and the bookkeeping
# methods of online_methods.jl. Natively they may be Julia functions; for C++ they are ReactiveKernels kernels.
#
# The entries hold the chart only as its control, a vector of fixed length (`control[1]` 0: the model's own
# coordinates; otherwise the chart's numbers follow), and never read its numbers: every binding that needs the chart
# takes the record `fc = online_frame_control(control, effects, shared, form, data)` and reads it there. Which chart the
# numbers describe is the chart family's (online_family.jl); the entries are the same for every family. The settings
# a family's refit reads (the effects chart's `levels`) are the entries' inputs, passed to `refit` on every call.

# The state the entries carry, in the order `start` and `carried` return it and `step` takes it.
const ONLINE_STATE = (:phase, :R, :F, :G, :X, :LP, :GX, :in_chart, :log_step, :next_t, :control, :next_control, :uncharted_centre,
    :uncharted_var, :uncharted_rows, :inverse_mass, :metric_directions, :metric_variances, :WX, :WGX, :WS,
    :WLP, :WC, :wnext, :wfilled, :lp_now, :learning_reference, :refit_at, :in_since, :ring, :losses, :mark, :since, :last_move, :held, :held_since, :learned, :transitions, :segments,
    :LX, :LGX, :LLP, :Lcount, :Lacc, :Lsteps, :Ldiv, :learned_at, :n_nuts, :n_first_step, :n_model_evaluations, :n_divergent, :n_kept_divergent, :n_kept_nuts, :step, :pool_count,
    :metric_since, :step_count, :step_weight, :inverse_step, :pool_log_step, :step_lag, :step_since, :own_reports,
    :own_steps, :own_metric_since, :own_step_since, :own_start, :completed, :own_step, :anchor, :pool_settled,
    :warming, :pool_change, :pool_error, :settled_pooled, :start, :PR, :PF, :PG, :Pacc, :Pn, :Pdiv, TREE_STATE..., :ended_round, :kept,
    :kept_divergent, :records,
    :first_batch, :rounds, :pool_round, :counted, :cut, :status, :KS, :KF, :kstored, :kstride, :look_mark, :ess_bulk, :ess_tail, :rhat,
    :low_mass, :log_mass, :log_mass_se, :log_mass_ceiling, :stopped, :metric_applied)

# The state's end of the stream (online_ess.jl): `KS` holds up to `capacity` kept draws a chain (model coordinates,
# chain c's in columns `(c - 1) capacity + 1 ..`) and `KF` their log densities there, `kstored` how many of each
# chain's it holds, `kstride` which of them (kept draws 1, 1 + kstride, ...); `look_mark` the median chain's kept draws at the last look, rounded down to a
# multiple of `look_every`; `ess_bulk`, `ess_tail` and `rhat` the latest look's smallest bulk and tail ESS and largest
# R-hat (NaN before it); `low_mass` the chains that look left out because their region holds a negligible share of the
# posterior mass, from the scores `log_mass`, their standard errors and their ceilings (online_mass.jl; NaN for a chain
# without one); `stopped` whether the host's `stop` ended the run before the evidence did.
#
# What a call of `step` reports besides the state. `progress` is the stream's: the smaller of the latest look's bulk
# and tail ESS over `ess_target`, at most 1 (0 while learning and before the first look; it can fall when a later look
# estimates less). `learning` is how close learning is to ending if the chart improves no further (`online_learning`;
# while a chain is outside the bulk, at most the larger of the share in it and how long learning has waited for it): 1
# once it has ended, by the evidence or at `cap`. No report divides by `cap`. `look_row` is this call's look as a row:
# the kept draws a chain it covers, the chains counted, the gradients so far, the
# bulk ESS, tail ESS and R-hat (NaN if the call did not look), then the R-hat over every chain with at least 8 kept
# draws (NaN unless the counted chains had met the evidence at that look), then rule B's largest z (NaN unless the
# daily update's carried draws count and the fresh ESS had met the shortfall at that look).
const ONLINE_REPORTS = (:finished, :progress, :learning, :trace, :kept_count, :kept_X, :kept_chain, :kept_round,
    :kept_acc, :kept_steps, :kept_div, :look_row)


# How the routines are written, for the authoring rules ReactiveKernelMethods had before 0.1.85 (since then an update
# also takes expressions as arguments and reads the fields of a named tuple):
# - a binding's result is a tuple, in the orders listed below, read by position: a routine reads no field of a local;
# - every argument of a binding call and of a routine call is a name;
# - an indexed write takes a name (`A[:, c] = new_A`), and every value a helper or a binding computes has an exemplar
#   in the entries' hints (`entry_hints`);
# - `NaN` and `-Inf` come from helpers (a bare `NaN` would name a quantity).
#
# Binding result orders. segment: positions, gradients, logdensities, acceptance_rates, depths, gradient_counts,
# divergences. search: step_size, search_iterations. model_rows: X, GX, LP. frame_rows: R, F, G. sits and
# model_points: their one value. refit: the new chart's control and its trace numbers (`online_trace_refit`).
# book_segment: SEGMENT_OUTPUTS. book_end: END_OUTPUTS. book_pooled: POOLED_OUTPUTS. vg_model, vg_frame: logdensity,
# gradient.

# ------------------------------------------------------------------------------------------------ start

# The start entry is a free update (`compile_state_transition(online_start_phase, online_start!, ...)`): its phase point
# holds the starting points, and the state it returns is its own locals, so the start takes no state.
@kernel online_start_phase(X0) = begin
    chains = size(X0, 2)
end

# What a run starts from besides its chains' points, their frame, metric and first chart: an empty window, learning
# buffer, stream and store, and the first call's empty reports. Both start entries splice it.
const START_REST = quote
    next_t = online_int_zeros(C)
    WX = online_zeros_matrix(rows, dim)
    WGX = online_zeros_matrix(rows, dim)
    WS = online_zeros(rows)
    WLP = online_zeros(rows)
    WC = online_zeros(rows)
    wnext = 0
    wfilled = 0
    lp_now = online_lowest_fill(C)
    learning_reference = online_zeros_matrix(C, 4 * length(shared) + 1)
    refit_at = 0.0
    in_since = -1.0
    ring = online_zeros(flat_segments)
    losses = 0.0
    mark = 0.0
    since = -1.0
    last_move = -1.0
    held = 0.0
    held_since = 0.0
    transitions = 0
    segments = 0
    LX = online_nan_matrix(dim, learn_slots * C)
    LGX = online_nan_matrix(dim, learn_slots * C)
    LLP = online_nan_fill(learn_slots * C)
    Lcount = online_int_zeros(C)
    Lacc = online_zeros(C)
    Lsteps = online_int_zeros(C)
    Ldiv = online_int_zeros(C)
    learned_at = 0
    n_nuts = 0
    n_first_step = 0
    n_model_evaluations = C + 0
    n_divergent = 0
    n_kept_divergent = 0
    n_kept_nuts = 0
    step = online_zeros(C)
    pool_count = 0.0
    metric_since = 0.0
    step_count = 0.0
    step_weight = 0.0
    inverse_step = 0.0
    pool_log_step = 0.0
    step_lag = 0.0
    step_since = 0.0
    own_reports = online_zeros(C)
    own_steps = online_zeros(C)
    own_metric_since = online_zeros(C)
    own_step_since = online_zeros(C)
    own_start = online_zeros(C)
    completed = online_zeros(C)
    own_step = online_zeros(C)
    anchor = 0.0
    pool_settled = false
    warming = online_fill(C, 1.0)
    pool_change = online_nan(0.0)
    pool_error = online_nan(0.0)
    settled_pooled = online_zeros(C)
    start = online_int_zeros(C)
    PR = online_zeros_matrix(dim, C)
    PF = online_zeros(C)
    PG = online_zeros_matrix(dim, C)
    Pacc = online_zeros(C)
    Pn = online_int_zeros(C)
    Pdiv = online_bools(C, false)
    ended_round = online_int_zeros(C)
    kept = online_int_zeros(C)
    kept_divergent = online_int_zeros(C)
    records = 0
    first_batch = true
    rounds = 0
    pool_round = 0
    counted = online_bools(C, false)
    cut = 0
    status = 0
    finished = false
    progress = 0.0
    trace = online_nan_fill(trace_length)
    kept_count = 0
    kept_X = online_zeros_matrix(dim, buffer)
    kept_chain = online_int_zeros(buffer)
    kept_round = online_int_zeros(buffer)
    kept_acc = online_zeros(buffer)
    kept_steps = online_int_zeros(buffer)
    kept_div = online_bools(buffer, false)
    KS = online_zeros_matrix(dim, capacity * C)
    KF = online_zeros(capacity * C)
    kstored = online_int_zeros(C)
    kstride = 1
    look_mark = 0.0
    ess_bulk = online_nan(0.0)
    ess_tail = online_nan(0.0)
    rhat = online_nan(0.0)
    low_mass = online_bools(C, false)
    log_mass = online_nan_fill(C)
    log_mass_se = online_nan_fill(C)
    log_mass_ceiling = online_nan_fill(C)
    stopped = false
    look_row = online_nan_fill(8)
end

@eval @kernel online_start!(s, rows, default_control, effects, shared, form, flat_segments, trace_length, buffer,
                             learn_slots, capacity, metric_rank, fit_initial, max_depth, data) = begin
    starts = s.X0
    C = size(starts, 2)
    dim = size(starts, 1)
    control = online_zeros(length(default_control))
    next_control = online_copy(control)
    fc = online_frame_control(default_control, effects, shared, form, data)
    R = online_copy(starts)
    G = online_zeros_matrix(dim, C)
    F = online_zeros(C)
    for c in 1:C
        x0c = online_column(starts, c)
        at = vg_model(x0c, fc)
        F = online_with_entry(F, c, at[1])
        G = online_with_column(G, c, at[2])
    end
    # The starting metric uses the gradients already evaluated above.
    initial = online_start_metric(starts, F, G, metric_rank, fit_initial)
    uncharted_centre = online_copy(initial[1])
    uncharted_var = online_copy(initial[2])
    uncharted_rows = initial[5] + 0
    inverse_mass = online_copy(initial[2])
    metric_directions = online_copy(initial[3])
    metric_variances = online_copy(initial[4])
    phase = 0
    X = online_copy(R)
    LP = online_copy(F)
    GX = online_copy(G)
    log_step = online_zeros(C)
    in_chart = online_bools(C, true)
    learned = false
    learning = 0.0
    metric_applied = 0
    $(START_REST.args...)
    $(TREE_INIT.args...)
    return $(ONLINE_STATE...), $(ONLINE_REPORTS...)
end

# Carried-chart start: validates a carried `control` against `X0`, maps `(X0, LP, GX)` into the carried frame without
# extra model gradients, and enters `phase = 2` (`learned = true`, `learning = 1.0`) directly; any invalid chart, or one a
# chain in the starts' bulk does not sit in, falls back cleanly to the cold `phase = 0` state. So does a `control` whose length is not the
# family's (yesterday's chart for a model of another dimension): it is never read, so a target that takes
# arrays of any length (C++, wasm) cannot read past its end.
@kernel online_carried_phase(X0, control, log_step, saved_mass, saved_valid) = begin
    chains = size(X0, 2)
end

@eval @kernel online_carried_start!(s, rows, default_control, effects, shared, form, flat_segments, trace_length,
                                     buffer, learn_slots, capacity, metric_rank, max_depth, bulk_band, data) = begin
    starts = s.X0
    carried_control = s.control
    carried_log_step = s.log_step
    saved_mass = s.saved_mass
    saved_valid = s.saved_valid
    C = size(starts, 2)
    # one step size a chain, refused otherwise, as the step entry refuses the state
    chains_checked = online_same_chains(C, length(carried_log_step))
    dim = size(starts, 1)
    fc = online_frame_control(default_control, effects, shared, form, data)
    X = online_copy(starts)
    GX = online_zeros_matrix(dim, C)
    LP = online_zeros(C)
    for c in 1:C
        x0c = online_column(starts, c)
        at = vg_model(x0c, fc)
        LP = online_with_entry(LP, c, at[1])
        GX = online_with_column(GX, c, at[2])
    end
    # Use today's length for allocation and validation. In ReactiveKernelMethods 0.1.99, comparing both
    # lengths inline here fixes the entry to the example sizes because carried_control is a local copy.
    control_length = length(default_control)
    control = online_zeros(control_length)
    R = online_copy(X)
    F = online_copy(LP)
    G = online_copy(GX)
    log_step = online_zeros(C)
    phase = 0
    learned = false
    learning = 0.0
    saved_metric_mass = online_fill(dim, 1.0)
    metric_applied = 0
    in_chart = online_bools(C, true)
    # `sits` also says whether the control holds a chart at all (non-zero flag, finite numbers, the family's checks).
    # As at a refit, the chains in the bulk must all sit in the chart; any other that does not starts outside it.
    if length(carried_control) == control_length
        cfc = online_frame_control(carried_control, effects, shared, form, data)
        inside = online_start_bulk(LP, bulk_band)
        sitting = online_bools(C, false)
        for c in 1:C
            one_X = online_column_rows(X, c)
            sits_c = sits(one_X, cfc)
            finite_c = online_column_finite(X, GX, LP, c)
            sitting = online_with_entry(sitting, c, sits_c & finite_c)
        end
        if online_bulk_sits(sitting, inside)
            XT = online_transpose(X)
            GXT = online_transpose(GX)
            cinto = frame_rows(XT, GXT, LP, cfc)
            cand_R = online_transpose(cinto[1])
            cand_F = online_copy(cinto[2])
            cand_G = online_transpose(cinto[3])
            for c in 1:C
                finite_c = online_column_finite(cand_R, cand_G, cand_F, c)
                sitting = online_with_entry(sitting, c, sitting[c] & finite_c)
            end
            if online_bulk_sits(sitting, inside)
                control = online_copy(carried_control)
                R = online_pick_columns(sitting, cand_R, X)
                F = online_pick_entries(sitting, cand_F, LP)
                G = online_pick_columns(sitting, cand_G, GX)
                in_chart = online_copy(sitting)
                log_step = online_carried_steps(carried_log_step, sitting)
                metric = online_carried_metric(saved_mass, saved_valid, dim)
                saved_metric_mass = online_copy(metric[1])
                metric_applied = metric[2] + 0
                phase = 2
                learned = true
                learning = 1.0
            end
        end
    end
    # The cold metric is the fallback. A carried chart starts in its own frame, with the diagonal fitted there from
    # the saved draws (`saved_mass` where `saved_valid`, unit elsewhere; `metric_applied` counts them) and no directions.
    initial = online_start_metric(starts, LP, GX, metric_rank, !learned)
    uncharted_centre = online_copy(initial[1])
    uncharted_var = online_copy(initial[2])
    uncharted_rows = initial[5] + 0
    if learned
        inverse_mass = online_copy(saved_metric_mass)
    else
        inverse_mass = online_copy(initial[2])
    end
    metric_directions = online_copy(initial[3])
    metric_variances = online_copy(initial[4])
    next_control = online_copy(control)
    $(START_REST.args...)
    $(TREE_INIT.args...)
    return $(ONLINE_STATE...), $(ONLINE_REPORTS...)
end

# A chart fitted from carried draws, for `carried` to start from: the draws `D` (one a column, in today's
# model coordinates), the gradients `GD` the host gives at them (today's density's, or yesterday's posterior's) and a
# log weight a draw `logw` (zeros: equal). `D`, `GD` and `logw` have the learning window's `rows` columns, of which the
# first `ndraws` are draws (1 to `rows`, a runtime number) and the rest padding: the refit then takes the window's own
# shape, padding weighing 0 as unfilled window rows do, and every target runs one shape. The fit refits from the
# family's default chart with the learning's own `refit`, on the draws whose position, gradient and log weight are
# finite, each weighted `exp(logw - the largest)` (`online_draws_weights`). It evaluates no density: what `GD` cost is the host's to count.
# `X0` are the draws the `chains` start from (`online_draws_pick`). With fewer usable draws than `min_rows`, `control`
# is all zeros, which `carried` takes as no chart: its cold start from `X0`, bit for bit. Whether the chart holds the
# starts is `carried`'s check, as for a carried chart. `numbers` are the refit's seven trace numbers (`NaN` without a
# refit) and `used` the number of draws it weighed. `levels` is the refit's setting, as the step takes it.
@kernel online_draws_phase(D, GD, logw, ndraws) = begin
    draws = size(D, 2)
end

# Both entries use one fit. Keep chart-only scoring independent of the map bindings.
const DRAWS_FIT = quote
    D = s.D
    GD = s.GD
    logw = s.logw
    ndraws = s.ndraws
    w = online_draws_weights(D, GD, logw, ndraws)
    used = online_count_positive(w)
    X0 = online_draws_pick(D, w, chains, ndraws)
    control = online_zeros(length(default_control))
    numbers = online_nan_fill(7)
    DX = online_draws_rows(D, w)
    DG = online_draws_rows(GD, w)
    if used >= min_rows
        previous = online_frame_control(default_control, effects, shared, form, data)
        DC = online_draws_chains(w)
        fit = refit(DX, DG, w, DC, levels, previous)
        control = online_copy(fit[1])
        numbers = online_first_numbers(fit[2], 7)
    end
end

@eval @kernel online_draws_fit!(s, chains, default_control, effects, shared, form, min_rows, levels, data) = begin
    $(DRAWS_FIT.args...)
    return control, X0, numbers, used
end

@eval @kernel online_scaled_draws_fit!(s, chains, default_control, effects, shared, form, min_rows, levels, data) = begin
    $(DRAWS_FIT.args...)
    dim = size(D, 1)
    inverse_mass = online_fill(dim, 1.0)
    frame_sd = online_nan_fill(dim)
    metric_valid = online_bools(dim, false)
    if used >= min_rows
        anchor = online_live_anchor(w)
        live = online_live_rows(DX, w, anchor)
        fc = online_frame_control(control, effects, shared, form, data)
        holds = sits(live, fc)
        if holds
            zero_lp = online_zeros(length(w))
            into = frame_rows(live, DG, zero_lp, fc)
            scales = online_frame_metric(into[1], into[3], w, anchor)
            inverse_mass = online_copy(scales[1])
            frame_sd = online_copy(scales[2])
            metric_valid = online_copy(scales[3])
        end
    end
    metric_usable = online_count(metric_valid)
    return control, X0, numbers, used, inverse_mass, frame_sd, metric_valid, metric_usable
end

# Draws and their gradients in a chart's frame (`frame`): the draws `D` and model gradients `GD` at them
# (one a column, model coordinates; the learning window's `rows` columns, the host padding them with copies of a draw
# and its gradient) and a chart `control` of the family. `holds` is the family's own check (`sits`): the control holds
# a chart and every draw maps into its frame and back. Then `R` and `G` hold each draw's frame position and frame
# gradient (a column each, the coordinates in the model's order), from the family's own map (`frame_rows`), and NaN
# otherwise. The map's frame log density is not used, so the model log densities it takes are zeros, and the entry
# evaluates no density.
@kernel online_frame_phase(D, GD, control) = begin
    draws = size(D, 2)
end

@kernel online_frame_map!(s, effects, shared, form, data) = begin
    D = s.D
    GD = s.GD
    control = s.control
    fc = online_frame_control(control, effects, shared, form, data)
    DT = online_transpose(D)
    holds = sits(DT, fc)
    R = online_nan_matrix(size(D, 1), size(D, 2))
    G = online_nan_matrix(size(D, 1), size(D, 2))
    if holds
        GDT = online_transpose(GD)
        zero_lp = online_zeros(size(D, 2))
        into = frame_rows(DT, GDT, zero_lp, fc)
        R = online_transpose(into[1])
        G = online_transpose(into[3])
    end
    return R, G, holds
end

# ------------------------------------------------------------------------------------------------ step

# The step's routines are written once, here, and spliced into the points that run them:
#
# - `online_step_point`: every chain, from a state to the next report point (`step`);
# - `online_group_point`: a group's chains, from the last barrier to the next (`group`);
# - `online_coord_point`: the work at a barrier, from every chain's state and what the groups left (`coordinate`).
#
# ReactiveKernelMethods compiles a point's routine with every parameter of the point as an input, so a group's point
# has only what a group reads and writes: the window and the store (several MB at EpiNow2's sizes) stay with the
# coordinator. Between two barriers a chain reads nothing of the others (`barrier!`), so the groups can run at once,
# and any grouping gives the draws `step` gives.
#
# A group's entry takes and returns its own chains only, so what the groups move at a barrier grows with the chains and
# not with their square. Every array that holds something a chain (`GROUP_SLICED`) is one unbroken block a chain along
# its last axis, in chain order, all blocks of one size: the host cuts out a group's blocks and puts the returned ones
# back (natively `online_group` and `online_join`).

# What the step takes that is the same on every call.
const STEP_FIXED = (:seeds, :n_seg, :max_depth, :effects, :shared, :form, :default_control, :band, :bulk_band,
    :learn_bulk, :keep, :forget, :target, :gain, :floor_log_step, :flat_segments, :flat_tol, :cap, :min_rows, :levels,
    :refit_growth,
    :tolerance, :growth, :own_gain, :ess_target, :rhat_below, :look_every, :rounds_per_batch, :buffer,
    :log_first_step,
    # the daily update's carried draws: the effective size they count for (0: none, the standard
    # end), their weighted mean and standard deviation per model coordinate, and rule B's family-wise level
    :ess_carried, :mean_c, :sd_c, :agree,
    # how many nats below the best chain a counted chain's posterior mass may lie before it is left out (Inf: any), and
    # the fewest counted chains that may remain (online_mass.jl)
    :max_admitted_log_mass_gap, :min_counted,
    # the host's request to end the run now (false on every call but the last, if any)
    :defer_thinned, :stop, :data)
# The model and its chart (`online_native_bindings` in online_entries_build.jl).
const STEP_BINDINGS = (:variates, :advance_model, :advance_frame, :search_model, :search_frame, :vg_model, :vg_frame,
    :model_rows, :frame_rows, :sits, :model_points, :refit, :metric_fit, :book_segment, :book_end, :book_pooled)

# The state of a group's chains that a group changes, in the order `group` returns it.
const GROUP_CHAINS = (:R, :F, :G, :X, :LP, :GX, :next_t, :step, :start, :PR, :PF, :PG, :Pacc, :Pn, :Pdiv, TREE_STATE...,
    :LX, :LGX, :LLP, :Lcount, :Lacc, :Lsteps, :Ldiv)
# What a group leaves for the barrier, each in blocks a chain (in learning its chains' rows go to the learning buffer,
# part of the state, `LX` .. `Ldiv`):
# - after a stretch of the stream, in blocks of `rounds_per_batch` entries a chain, in the order of their rounds: each
#   warming chain's reports (the round, the acceptance, the step size it ran at; `r_n` a chain) and the divergences of
#   its trajectories (`w_div`), each sampling chain's kept draws (`g_*`, model coordinates; `g_n` a chain);
# - `ran`: the chains that have run since the last barrier.
const GROUP_OUT = (:r_round, :r_acc, :r_step, :r_n, :g_X, :g_F, :g_G, :g_round, :g_acc, :g_steps, :g_div, :g_n, :w_div, :ran)
# What a group reads besides: the fixed inputs it uses and the last barrier's values.
const GROUP_FIXED = (:seeds, :n_seg, :max_depth, :effects, :shared, :form, :target, :growth, :own_gain,
    :rounds_per_batch, :data, :phase, :control, :inverse_mass, :metric_directions, :metric_variances, :uncharted_var,
    :in_chart, :warming, :own_step, :rounds, :log_step)
const GROUP_BINDINGS = (:variates, :advance_model, :advance_frame, :model_rows, :frame_rows, :sits)
# The inputs of a group's entry that hold one block a chain, its outputs among them. It shares the others with every
# other group.
const GROUP_OUTPUTS = (GROUP_CHAINS..., GROUP_OUT...)
const GROUP_SLICED = (:seeds, :in_chart, :warming, :own_step, :log_step, GROUP_OUTPUTS...)

# Each point's parameters, in order.
const STEP_PARAMS = (STEP_FIXED..., ONLINE_STATE..., ONLINE_REPORTS..., STEP_BINDINGS...)
const GROUP_PARAMS = (GROUP_FIXED..., GROUP_CHAINS..., GROUP_OUT..., GROUP_BINDINGS...)
const COORD_PARAMS = (STEP_FIXED..., ONLINE_STATE..., GROUP_OUT..., ONLINE_REPORTS..., STEP_BINDINGS...)

# The inputs that hold one entry a chain, and one column a chain, under the names every point takes them by. The chain count of a call is the record's, the columns of `R`, and each of
# these a point takes must hold as many. A natively prepared entry refuses any other call already, since its
# preparation fixes every input's axes; an emitted one sizes its arrays at run time, so without
# the check a `seeds` one short ran one chain fewer and returned status 0. The blocks of a kind a chain (the store
# `KS` and `KF`, the learning buffer `LX`, a batch's `r_*` and `g_*`) are sized by run-time settings and left to the bounds
# checks.
const CHAIN_ENTRIES = (:seeds, :F, :LP, :in_chart, :log_step, :next_t, :lp_now, :step, :own_reports, :own_steps,
    :own_metric_since, :own_step_since, :own_start, :completed, :own_step, :warming, :settled_pooled, :start, :PF,
    :Pacc, :Pn, :Pdiv, :ended_round, :kept, :kept_divergent, :counted, :kstored, :low_mass, :log_mass,
    :log_mass_se, :log_mass_ceiling, :Lcount, :Lacc, :Lsteps, :Ldiv, :r_n, :g_n, :w_div,
    :ran, TREE_ENTRIES...)
const CHAIN_COLUMNS = (:R, :G, :X, :GX, :PR, :PG, TREE_COLUMNS...)

# The chain count of a call of the point taking `params`: `size(R, 2)`, through `online_same_chains` once for each of
# `params` that holds one entry or column a chain, so a call whose inputs disagree is `DimensionMismatch`. A point
# assigns it to `chains_checked` first and leaves its `C = length(seeds)` as it is: each routine writes `C` by that
# one recipe, which keeps it a size JAX knows while it traces (ReactiveKernelMethods 0.1.53's `jax_source(...; data)`).
function online_chains_checked(params)
    foldl(params; init = :(size(R, 2))) do C, f
        f in CHAIN_ENTRIES ? :(online_same_chains($C, length($f))) :
        f in CHAIN_COLUMNS && f !== :R ? :(online_same_chains($C, size($f, 2))) : C
    end
end

# The statements of quoted blocks, to splice into a point's body or a routine's: ReactiveKernels finds a point's
# routines among the top-level statements of its body.
online_statements(blocks...) =
    Any[s for b in blocks for s in (b isa Expr && b.head === :block ? b.args : Any[b])]

# Stan's first-step heuristic for the chains `todo`, from each chain's current step size:
# ReactiveKernelMethods' step-size search with `rule = :prewarmuphmc` (`search_model`, `search_frame`), one chain a
# call, on the chains' metric with acceptance threshold `target` and the rule's own bounds
# (220 rounds, 1e6, 1e-250, the floor 1e-290). Each searched chain reads the standard normals of its next number.
# Every chain's log step size goes through `log(max(step, 1e-290))`. The gradients counted: two per chain, then one per
# chain in every round while any chain moves. A chain outside the chart (`in_chart`) is searched in the model's own
# coordinates, on the diagonal its trajectories run on (`begin!`).
const ROUTINE_SEARCH = :(search!(todo) = begin
    dim = size(R, 1)
    C = length(seeds)
    charted = control[1] != 0.0
    fc = online_frame_control(control, effects, shared, form, data)
    single_count = 1
    no_depth = 0
    longest = 0
    search_rounds = 220
    search_max = 1e6
    search_min = 1e-250
    search_floor = 1e-290
    search_settings = online_search_settings(target)
    for c in 1:C
        e = exp(log_step[c])
        if todo[c]
            seed_c = seeds[c]
            first_c = next_t[c]
            normals = variates(seed_c, first_c, single_count, dim, no_depth)
            new_next_t = first_c + 1
            next_t[c] = new_next_t
            p0 = online_column(normals[1], 1)
            r0 = online_column(R, c)
            holds_c = in_chart[c]
            charted_c = charted & holds_c
            mass_c = online_pick(holds_c, inverse_mass, uncharted_var)
            dirs_c = online_matrix_if(metric_directions, holds_c)
            if charted_c
                found = search_frame(p0, r0, mass_c, dirs_c, metric_variances, fc,
                                     search_settings, e, target, search_rounds,
                                     search_max, search_min, search_floor)
            else
                found = search_model(p0, r0, mass_c, dirs_c, metric_variances, fc,
                                     search_settings, e, target, search_rounds,
                                     search_max, search_min, search_floor)
            end
            e = found[1] + 0.0
            tries = found[2] + 0
            longest = max(longest, tries)
        end
        new_log_step = log(max(e, 1e-290))
        log_step[c] = new_log_step
    end
    n_first_step = n_first_step + 2 * C + C * longest
end)

# Learning in rounds, so that chains never wait for each other.
# Each chain runs its own transitions at its own step size, one
# after another, from the last barrier to the end of the batch (`rounds_per_batch` rounds), as the stream does: a
# chain whose trajectory ends starts its next one in the next round, and a trajectory still running at the batch end
# goes on in the next batch. So every chain reaches a barrier after the same number of rounds, whatever its
# trajectories' lengths, and none waits for another. Each ended transition puts its draw (model coordinates) in its
# chain's block of `learn_slots` columns of the learning buffer (`LX`, `LGX`, `LLP`; chain c's in columns
# `(c - 1) learn_slots + 1 ..`, the newest overwriting the oldest), and adds to its chain's acceptance, leapfrog steps
# and divergences since the last barrier (`Lacc`, `Lsteps`, `Ldiv`; `Lcount` transitions).
const SEGMENT_HEAD = quote
    dim = size(R, 1)
    C = length(seeds)
    slots = div(size(LX, 2), C)
    charted = control[1] != 0.0
    fc = online_frame_control(control, effects, shared, form, data)
    threshold = 1000.0
end
# Chain c starts its next trajectory from where the one that just ended left it.
const TAKE_END = quote
    new_R = online_column(PR, c)
    R[:, c] = new_R
    new_F = PF[c]
    F[c] = new_F
    new_G = online_column(PG, c)
    G[:, c] = new_G
end
const LEARN_ROUNDS = quote
    next_batch = rounds + rounds_per_batch - rounds % rounds_per_batch
    now_round = rounds + 0
    while now_round < next_batch
        now_round = now_round + 1
        next_round = now_round + 1
        for c in 1:C
            advance!(c)
        end
        done = online_tree_done(Ttree)
        for c in 1:C
            if done[c]
                land!(c)
                $(TAKE_END.args...)
                one_R = online_column_rows(PR, c)
                one_G = online_column_rows(PG, c)
                one_F = online_entry_vector(PF, c)
                holds_c = in_chart[c]
                charted_c = charted & holds_c
                if charted_c
                    mapped_one = model_rows(one_R, one_G, one_F, fc)
                    LRX = online_copy(mapped_one[1])
                    LRGX = online_copy(mapped_one[2])
                    LRLP = online_copy(mapped_one[3])
                else
                    LRX = online_copy(one_R)
                    LRGX = online_copy(one_G)
                    LRLP = online_copy(one_F)
                end
                new_X = online_row(LRX, 1)
                X[:, c] = new_X
                new_GX = online_row(LRGX, 1)
                GX[:, c] = new_GX
                new_LP = online_first(LRLP)
                LP[c] = new_LP
                slot = (c - 1) * slots + Lcount[c] % slots + 1
                LX[:, slot] = new_X
                LGX[:, slot] = new_GX
                LLP[slot] = new_LP
                new_count = Lcount[c] + 1
                Lcount[c] = new_count
                acc_c = Pacc[c]
                new_acc = Lacc[c] + ifelse(isfinite(acc_c), acc_c, 0.0)
                Lacc[c] = new_acc
                new_steps = Lsteps[c] + Pn[c]
                Lsteps[c] = new_steps
                new_div = Ldiv[c] + ifelse(Pdiv[c], 1, 0)
                Ldiv[c] = new_div
                new_step = exp(log_step[c])
                step[c] = new_step
                begin!(c, next_round)
            end
        end
    end
end

# The chains outside the chart (`in_chart` false: their point did not sit when it was taken) whose point sits in it now go
# into it. `R`, `F`, `G` of such a chain are its model coordinates, log density and gradient. Only at a barrier, so that a
# group reads nothing of the other chains in between.
const JOIN_CHAINS = quote
    if (control[1] != 0.0) & !online_all(in_chart)
        jfc = online_frame_control(control, effects, shared, form, data)
        for c in 1:C
            if !in_chart[c]
                one_R = online_column_rows(R, c)
                sits_c = sits(one_R, jfc)
                if sits_c
                    one_G = online_column_rows(G, c)
                    one_F = online_entry_vector(F, c)
                    into_one = frame_rows(one_R, one_G, one_F, jfc)
                    new_R = online_row(into_one[1], 1)
                    R[:, c] = new_R
                    new_F = online_first(into_one[2])
                    F[c] = new_F
                    new_G = online_row(into_one[3], 1)
                    G[:, c] = new_G
                    in_chart[c] = sits_c
                end
            end
        end
    end
end

# At a batch end once the chains have ended at least `n_seg` transitions a chain since the last barrier, together (a
# chain stuck in a long trajectory may have ended none): the window, the refit where one is due, the step sizes and the evidence that
# ends learning, from the learning buffer. A chain's
# acceptance is its mean since the last barrier, or `target` (which leaves its step size as it is) if it ended no
# transition. The clock `transitions` moves by the transitions a chain on average. The buffer is emptied for the next.
# When a host owns the history it installs the rows before entering the
# barrier. The pure entry builds a fresh window from the same placements.
const PUSH_LEARNING = quote
    row_chains = online_row_chains(slots, C)
    pushed = online_window_push_columns(WX, WGX, WS, WLP, wnext, wfilled, LX, LGX, LLP, length(LLP), t_now, WC, row_chains)
    WX = online_copy(pushed[1])
    WGX = online_copy(pushed[2])
    WS = online_copy(pushed[3])
    WLP = online_copy(pushed[4])
    WC = online_copy(pushed[7])
    wnext = pushed[5] + 0
    wfilled = pushed[6] + 0
    learn_dest = online_copy(pushed[8])
end
learn_barrier(placed) = quote
    learn_total = online_int_sum(Lcount)
    acceptance = online_mean_or(Lacc, Lcount, target)
    steps_taken = online_copy(Lsteps)
    seg_div = online_copy(Ldiv)
    NX = online_transpose(LX)
    NGX = online_transpose(LGX)
    NLP = online_copy(LLP)
    per_chain = learn_total / C
    divergent = online_int_sum(seg_div)
    n_nuts = n_nuts + online_int_sum(steps_taken)
    n_divergent = n_divergent + divergent
    transitions = transitions + div(learn_total, C)
    segments = segments + 1
    for c in 1:C
        if online_point_finite(X, LP, c)
            new_lp_now = LP[c]
            lp_now[c] = new_lp_now
        end
    end
    edge = online_upper_quartile(lp_now) - band
    t_now = 1.0 * transitions
    $(online_statements(placed ? quote end : PUSH_LEARNING)...)
    LX = online_nan_matrix(dim, slots * C)
    LGX = online_nan_matrix(dim, slots * C)
    LLP = online_nan_fill(slots * C)
    Lcount = online_int_zeros(C)
    Lacc = online_zeros(C)
    Lsteps = online_int_zeros(C)
    Ldiv = online_int_zeros(C)
    learn_edge = online_learn_edge(lp_now, band, bulk_band, learn_bulk)
    use = online_use(learn_dest, NLP, learn_edge)
    evidence = true
    # rows from before a majority was in the bulk are dropped, so the segment reads `in_since` only as a majority's
    was_most = 2.0 * held > 1.0 * C
    most_since = ifelse(was_most, in_since, -1.0)
    book = book_segment(lp_now, acceptance, log_step, WS, WLP, t_now, most_since, evidence, keep, forget, band,
                        bulk_band, target, gain, floor_log_step, learn_bulk)
    arrived = online_copy(book[2])
    inside = online_copy(book[3])
    most = book[4] & true
    first_in = book[5] + 0.0
    w = online_copy(book[6])
    next_log_step = online_copy(book[7])
    watched = online_watched(use, inside, slots)
    row = online_trace_segment(trace, transitions, log_step, acceptance, steps_taken, per_chain, divergent, n_nuts,
                               arrived, inside, watched, wfilled, w, lp_now, edge)
    taken = false
    scored = false
    changed_frame = false
    was_in = online_copy(in_chart)
    new_effect = online_nan(0.0)
    new_population = online_nan(0.0)
    train_w = online_training_weights(w, WS, t_now)
    can_fit = online_count_positive(train_w) >= min_rows
    refit_now = online_refit_due(t_now, refit_at, refit_growth)
    if can_fit & !refit_now
        # no refit due (`online_refit_due`): the incumbent, the chart or before it the diagonal, scored on the new
        # draws for the evidence (no candidate: `new_effect` and `new_population` are still NaN)
        if charted
            previous = online_frame_control(control, effects, shared, form, data)
            fresh_old = frame_rows(NX, NGX, NLP, previous)
            losses_old = online_new_draw_loss(fresh_old[1], fresh_old[3], watched, effects, shared)
        else
            losses_old = online_diagonal_loss(NX, NGX, watched, uncharted_centre, uncharted_var, effects, shared)
        end
        selected = online_select_chart(new_effect, new_population, losses_old[1], losses_old[2])
        scored = selected[2] & true
        new_effect = selected[3] + 0.0
        new_population = selected[4] + 0.0
    end
    if can_fit & refit_now
        refit_at = t_now + 0.0
        if charted
            previous = online_frame_control(control, effects, shared, form, data)
        else
            previous = online_frame_control(default_control, effects, shared, form, data)
        end
        fit = refit(WX, WGX, train_w, WC, levels, previous)
        new_control = online_copy(fit[1])
        nfc = online_frame_control(new_control, effects, shared, form, data)
        # The chains in the bulk must all sit in the candidate, each held to its own point's size. A chain outside
        # the bulk that does not sit goes on in the model's own coordinates (`in_chart`) and keeps no chart from the others.
        sitting = online_bools(C, false)
        for c in 1:C
            one_X = online_column_rows(X, c)
            sits_c = sits(one_X, nfc)
            sitting[c] = sits_c
        end
        taken = online_bulk_sits(sitting, inside)
        row = online_trace_outside(row, sitting, inside)
        if taken
            fresh = frame_rows(NX, NGX, NLP, nfc)
            losses_new = online_new_draw_loss(fresh[1], fresh[3], watched, effects, shared)
            worst_new = online_worst_draw_loss(fresh[1], fresh[3], watched, effects, shared)
            if charted
                fresh_old = frame_rows(NX, NGX, NLP, previous)
                losses_old = online_new_draw_loss(fresh_old[1], fresh_old[3], watched, effects, shared)
                worst_old = online_worst_draw_loss(fresh_old[1], fresh_old[3], watched, effects, shared)
                new_effect = losses_old[1] + 0.0
                new_population = losses_old[2] + 0.0
            else
                # Before the first chart the incumbent is the original diagonal benchmark, kept separate
                # from the metric NUTS uses: the chart and the metric have different loss functions.
                losses_diag = online_diagonal_loss(NX, NGX, watched, uncharted_centre, uncharted_var, effects, shared)
                worst_old = online_worst_diagonal_loss(NX, NGX, watched, uncharted_centre, uncharted_var, effects,
                                                       shared)
                new_effect = losses_diag[1] + 0.0
                new_population = losses_diag[2] + 0.0
            end
            row = online_trace_losses(row, worst_new, worst_old)
            selected = online_select_chart(losses_new[1], losses_new[2], new_effect, new_population)
            taken = selected[1] & true
            scored = selected[2] & true
            new_effect = selected[3] + 0.0
            new_population = selected[4] + 0.0
        end
        row = online_trace_refit(row, fit[2], taken)
        if taken
            changed_frame = online_frame_changed(control, new_control)
            control = online_copy(new_control)
            next_control = online_copy(control)
            XT = online_transpose(X)
            GXT = online_transpose(GX)
            into = frame_rows(XT, GXT, LP, nfc)
            R = online_pick_columns(sitting, online_transpose(into[1]), X)
            F = online_pick_entries(sitting, into[2], LP)
            G = online_pick_columns(sitting, online_transpose(into[3]), GX)
            in_chart = online_copy(sitting)
        end
    end
    $(online_statements(JOIN_CHAINS)...)
    joined = online_newly(was_in, in_chart)
    # Until the first full fit is possible, refresh at every barrier. The window can replace all its rows
    # without growing. Its newest segment is safe to use here: only the next segment will score this metric.
    # Once a full fit competes, keep the winner of the held-out comparison.
    window_rows = online_count_positive(w)
    refit_diagonal = (!charted) & (!can_fit) & (window_rows >= 2)
    if refit_diagonal
        uncharted = online_diagonal_fit(WX, WGX, w)
        uncharted_centre = online_copy(uncharted[1])
        uncharted_var = online_copy(uncharted[2])
        uncharted_rows = window_rows + 0
    end
    # Select the sampling metric independently of the chart. The window is in model
    # coordinates, including rows collected before the most recent chart change. A metric is
    # fitted only when a refit is due (`online_refit_due`), as the chart is: its fit reads
    # the window's rows too, so a fit at every barrier would cost learning time quadratic
    # in its length. Between refits the metric stays. The fit (`metric_fit`) reads only the
    # window's rows of weight, as the refit does, mapped into the chart if there is one; the
    # watched rows are mapped here.
    metric_changed = changed_frame & true
    if refit_now
        metric_edge = online_upper_quartile(lp_now) - bulk_band
        metric_rows = online_metric_bulk(train_w, WLP, watched, NLP, metric_edge)
        if (online_count_positive(metric_rows[1]) >= 2) & (online_count(metric_rows[2]) >= 2)
            active_fc = online_frame_control(control, effects, shared, form, data)
            if control[1] != 0.0
                watched_frame = frame_rows(NX, NGX, NLP, active_fc)
                updated_metric = metric_fit(WX, WGX, WLP, metric_rows[1], WS, t_now, watched_frame[1],
                    watched_frame[3], watched_frame[2], metric_rows[2], inverse_mass, metric_directions,
                    metric_variances, changed_frame, active_fc, true)
            else
                updated_metric = metric_fit(WX, WGX, WLP, metric_rows[1], WS, t_now, NX, NGX, NLP, metric_rows[2],
                    inverse_mass, metric_directions, metric_variances, changed_frame, active_fc, false)
            end
            inverse_mass = online_copy(updated_metric[1])
            metric_directions = online_copy(updated_metric[2])
            metric_variances = online_copy(updated_metric[3])
            metric_changed = updated_metric[4] & true
        elseif changed_frame
            inverse_mass = online_fill(dim, 1.0)
            metric_directions = online_zeros_matrix(dim, length(metric_variances))
            metric_variances = online_fill(length(metric_variances), 1.0)
        end
    end
    again = online_bools(C, true)
    if !metric_changed
        for c in 1:C
            again = online_with_entry(again, c, (!arrived[c]) | joined[c])
        end
    end
    if charted
        next_log_step = online_chart_steps(log_step, next_log_step, again, acceptance, target, growth, own_gain,
                                           floor_log_step)
    end
    log_step = online_copy(next_log_step)
    searched = online_count(again)
    if searched > 0
        search!(again)
    end
    loss_now = max(new_effect, new_population)
    flat = 1.0 * flat_segments
    moments = online_learning_moments(NX, NGX, watched, shared, slots, C)
    stability = online_learning_shift(learning_reference, moments)
    shifted = stability[1] & true
    stable_test = stability[2] & true
    if shifted
        learning_reference = online_copy(moments)
        last_move = t_now + 0.0
        since = scored ? t_now + 0.0 : -1.0
        losses = 0.0
        mark = scored ? loss_now + 0.0 : 0.0
    end
    n_inside = online_count(inside)
    n_in = 1.0 * n_inside
    ending = book_end(t_now, most, was_most, n_in, scored & stable_test, loss_now, in_since, ring, losses, mark, since,
                      last_move, held, held_since, flat, flat_tol)
    in_since = ending[1] + 0.0
    ring = online_copy(ending[2])
    losses = ending[3] + 0.0
    mark = ending[4] + 0.0
    since = ending[5] + 0.0
    held_since = ending[7] + 0.0
    held = n_in + 0.0
    # no chain left outside the bulk, until learning has waited for it as long again as the evidence took: the stream's
    # chart no longer changes, and such a chain may never reach it
    learned = ending[6] & stable_test & !shifted & scored &
              ((n_inside >= C) | online_outwaited(t_now, in_since, last_move, since))
    trace = online_trace_end(row, scored, new_effect, new_population, searched, first_in, in_since, losses, mark,
                             since, learned)
    learning_over = learned | (transitions >= cap)
    learning = online_learning(t_now, in_since, last_move, losses, since, flat, (1.0 * n_inside) / C, learning_over)
    if learning_over
        phase = 2
        learned_at = transitions + 0
        # the stream starts every chain afresh in its round 1: the running trajectories are dropped, and their leapfrog
        # steps, already spent, counted
        n_nuts = n_nuts + online_int_sum(Pn)
        rounds = 0
    end
end

# A chain's next trajectory, starting in round `at_round` (online_tree.jl): a fresh tree, pinned to the variates of
# its next number, the chart's control and the metric as they are now, from the chain's point. Its first leapfrog
# step is taken in round `at_round` (`advance!`); `PR`, `PF`, `PG` hold the integrator's point until the round in
# which it ends, and `Pn` the leapfrog steps it has taken so far. A chain outside the chart (`in_chart`) is pinned to the
# model's own coordinates instead: no chart, the diagonal fitted there before the first chart (`uncharted_var`), no directions.
const ROUTINE_BEGIN = :(begin!(c, at_round) = begin
    dim = size(R, 1)
    first_c = next_t[c]
    Tt[c] = first_c
    new_next_t = first_c + 1
    next_t[c] = new_next_t
    start[c] = at_round
    holds_c = in_chart[c]
    pin_control = online_vector_if(control, holds_c)
    Tcontrol[:, c] = pin_control
    pin_mass = online_pick(holds_c, inverse_mass, uncharted_var)
    Tim[:, c] = pin_mass
    all_U = online_vec(metric_directions)
    pin_U = online_vector_if(all_U, holds_c)
    TU[:, c] = pin_U
    TS[:, c] = metric_variances
    new_PR = online_column(R, c)
    PR[:, c] = new_PR
    new_PF = F[c]
    PF[c] = new_PF
    new_PG = online_column(G, c)
    PG[:, c] = new_PG
    no_steps = 0
    Pn[c] = no_steps
    fresh_tree = online_fresh_tree(size(Ttree, 1))
    Ttree[:, c] = fresh_tree
end)

# One leapfrog step of chain c's tree (ReactiveKernelMethods' `nuts_advance_kernel`, `advance_frame` in a chart and
# `advance_model` without one): in its pinned chart and metric, at its step size, from the integrator's point. On the
# call that ends the transition the tree's flag `in_transition` falls (`online_tree_done`) and `PR`, `PF`, `PG`, `Pacc`,
# `Pn`, `Pdiv` hold the transition's draw and record, as the NUTS segment gives them for the same variates. Each result
# (`ADVANCE_RESULT`) has a name of its own: ReactiveKernelMethods refuses more than eight under one that it needs whole.
const ROUTINE_ADVANCE = :(advance!(c) = begin
    dim = size(R, 1)
    seed_c = seeds[c]
    t_c = Tt[c]
    leaf_count = 1
    leaf_variates = variates(seed_c, t_c, leaf_count, dim, max_depth)
    tree_c = online_tree_take(Ttree, c, dim)
    q_c = online_column(PR, c)
    lp_c = PF[c]
    g_c = online_column(PG, c)
    step_c = step[c]
    im_c = online_column(Tim, c)
    U_flat = online_column(TU, c)
    S_c = online_column(TS, c)
    U_c = online_unvec(U_flat, dim, length(S_c))
    leaf_column = 1
    threshold = 1000.0
    pinned_flag = Tcontrol[1, c]
    if pinned_flag != 0.0
        leaf_tree, new_PR, new_PF, new_PG, leaf_done, new_Pn, leaf_depth, new_Pdiv, new_Pacc =
            advance_frame(tree_c, leaf_variates, leaf_column, q_c, lp_c, g_c, step_c, im_c, U_c, S_c, Tcontrol, c,
                          t_c, effects, shared, form, data, max_depth, threshold)
    else
        leaf_tree, new_PR, new_PF, new_PG, leaf_done, new_Pn, leaf_depth, new_Pdiv, new_Pacc =
            advance_model(tree_c, leaf_variates, leaf_column, q_c, lp_c, g_c, step_c, im_c, U_c, S_c, Tcontrol, c,
                          t_c, effects, shared, form, data, max_depth, threshold)
    end
    tree_new = online_tree_pack(leaf_tree)
    Ttree[:, c] = tree_new
    PR[:, c] = new_PR
    PF[c] = new_PF
    PG[:, c] = new_PG
    Pn[c] = new_Pn
    Pdiv[c] = new_Pdiv
    Pacc[c] = new_Pacc
end)

# Chain c's ended transition, when a refit changed the chart while it ran (learning; the stream's chart stays as it
# is): its draw, in the chart it ran in, moves into the current one (`model_rows`, then `frame_rows`). A draw that
# does not sit in the current chart is not taken: the chain stays at its point, which the refit moved, as if the
# transition had been rejected. The chart is taken at a refit if the current points of the chains in the bulk sit in it;
# the running trajectories' draws are not known then. A chain outside the chart (`in_chart`) has the model's own
# coordinates as its current ones, which hold any draw.
const ROUTINE_LAND = :(land!(c) = begin
    pinned = online_column(Tcontrol, c)
    holds_c = in_chart[c]
    own_control = online_vector_if(control, holds_c)
    if online_frame_changed(pinned, own_control)
        one_R = online_column_rows(PR, c)
        one_G = online_column_rows(PG, c)
        one_F = online_entry_vector(PF, c)
        if pinned[1] != 0.0
            pfc = online_frame_control(pinned, effects, shared, form, data)
            from_pinned = model_rows(one_R, one_G, one_F, pfc)
            land_X = online_copy(from_pinned[1])
            land_GX = online_copy(from_pinned[2])
            land_LP = online_copy(from_pinned[3])
        else
            land_X = online_copy(one_R)
            land_GX = online_copy(one_G)
            land_LP = online_copy(one_F)
        end
        if holds_c
            cfc = online_frame_control(control, effects, shared, form, data)
            lands = sits(land_X, cfc)
            if lands
                into_now = frame_rows(land_X, land_GX, land_LP, cfc)
                new_PR = online_row(into_now[1], 1)
                new_PF = online_first(into_now[2])
                new_PG = online_row(into_now[3], 1)
            else
                new_PR = online_column(R, c)
                new_PF = F[c]
                new_PG = online_column(G, c)
            end
        else
            # the refit's chart does not hold this chain: its draw stays in model coordinates
            new_PR = online_row(land_X, 1)
            new_PF = online_first(land_LP)
            new_PG = online_row(land_GX, 1)
        end
        PR[:, c] = new_PR
        PF[c] = new_PF
        PG[:, c] = new_PG
    end
end)

# The stream's start: search any bad/missing `log_step` entry in the active
# frame, reset the window so it holds only stationary kept draws for the post-sampling `next_control` refresh,
# build the pooled step size from every chain's step size, and start every chain's first trajectory in round 1.
const RESET_WINDOW = quote
    N = length(WS)
    WX = online_zeros_matrix(N, dim)
    WGX = online_zeros_matrix(N, dim)
    WS = online_zeros(N)
    WLP = online_zeros(N)
    WC = online_zeros(N)
end
stream_start(placed) = :(stream_start!() = begin
    C = length(seeds)
    dim = size(R, 1)
    bad_step = online_bad_log_step(log_step)
    if online_any(bad_step)
        log_step = online_replace_bad_log_step(log_step, log_first_step)
        search!(bad_step)
    end
    $(online_statements(placed ? quote end : RESET_WINDOW)...)
    wnext = 0
    wfilled = 0
    next_control = online_copy(control)
    pool = online_pool_start(log_step, in_chart)
    step = online_copy(pool[1])
    pool_log_step = pool[2] + 0.0
    step_lag = pool[2] + 0.0
    own_step = online_copy(pool[3])
    anchor = pool[4] + 0.0
    first_round = 1
    for c in 1:C
        begin!(c, first_round)
    end
    phase = 3
end)

# A barrier, at the end of the batch in round `b`: with the pool settled, every warming chain in the bulk (read from
# every chain's log density now) that was pooled in the round the pool settled, or whose own step size is close enough
# to the shared one, ends its warm-up (`online_barrier_end`): it takes the shared step size and abandons its pending
# trajectory for one that starts in the round after. A chain outside the chart whose point now sits in it joins
# (`JOIN_CHAINS`) and starts afresh there.
const ROUTINE_BARRIER = :(barrier!(b) = begin
    C = length(seeds)
    if (online_sum(warming) > 0.0) & pool_settled
        in_bulk_now = online_barrier_bulk(F, PF, in_chart, bulk_band)
        before = online_copy(warming)
        warming = online_barrier_end(warming, settled_pooled, own_step, pool_log_step, in_bulk_now, pool_settled,
                                     growth)
        after_round = b + 1
        for c in 1:C
            if (before[c] > 0.5) & (warming[c] < 0.5)
                ended_round[c] = b
                new_step = exp(pool_log_step)
                step[c] = new_step
                begin!(c, after_round)
            end
        end
    end
    was_in = online_copy(in_chart)
    $(online_statements(JOIN_CHAINS)...)
    joined = online_newly(was_in, in_chart)
    if online_any(joined)
        # from the shared step size, one fitted to the chain's point in the chart; its running trajectory is dropped
        log_step = online_joined_steps(log_step, joined, pool_log_step)
        search!(joined)
        join_round = b + 1
        for c in 1:C
            if joined[c]
                new_own = exp(-2.0 * log_step[c])
                own_step[c] = new_own
                new_step = exp(log_step[c])
                step[c] = new_step
                begin!(c, join_round)
            end
        end
    end
    records = 0
    first_batch = first_batch & !(online_count_positive(kept) > 0)
end)

# A round's reports to the pooled step size (`book_pooled`, POOLED_OUTPUTS): the trajectories `ended_mask` of the warming
# chains, their acceptances `ended_acc`, and the step sizes each ran at, in the local `steps`. Then the chains pooled in
# the round the pool settles.
# Each result has a name of its own (`POOLED_NAMES`), as the leapfrog step's have (`ROUTINE_ADVANCE`).
const POOLED_NAMES = map(o -> Symbol(:pooled_, o), POOLED_OUTPUTS)
pool_reports(steps::Symbol) = online_statements(quote
    was_settled = pool_settled & true
    $(Expr(:tuple, POOLED_NAMES...)) =
        book_pooled(ended_mask, ended_acc, $steps, pool_count, metric_since, step_count, step_weight, inverse_step,
                    pool_log_step, step_lag, step_since, own_reports, own_steps, own_metric_since, own_step_since,
                    own_start, completed, own_step, anchor, pool_settled, warming, nobody_arrived, member,
                    own_gain, tolerance, target, growth)
    pool_count = pooled_next_count + 0.0
    metric_since = pooled_next_metric_since + 0.0
    step_count = pooled_next_step_count + 0.0
    step_weight = pooled_next_step_weight + 0.0
    inverse_step = pooled_next_inverse_step + 0.0
    pool_log_step = pooled_next_log_step + 0.0
    step_lag = pooled_next_step_lag + 0.0
    step_since = pooled_next_step_since + 0.0
    own_reports = online_copy(pooled_next_own_reports)
    own_steps = online_copy(pooled_next_own_steps)
    own_metric_since = online_copy(pooled_next_own_metric_since)
    own_step_since = online_copy(pooled_next_own_step_since)
    own_start = online_copy(pooled_next_own_start)
    completed = online_copy(pooled_next_completed)
    own_step = online_copy(pooled_next_own_step)
    anchor = pooled_next_anchor + 0.0
    pool_settled = pooled_next_pool_settled & true
    warming = online_copy(pooled_next_warming)
    pool_change = pooled_change + 0.0
    pool_error = pooled_error + 0.0
    if pool_settled & !was_settled
        settled_pooled = online_copy(pooled_pooled)
    end
end)

# A kept draw: chain c's ended trajectory in model coordinates (`new_kept_X`, its gradient `new_kept_G` and its log
# density `new_kept_F`), from the chart `fc` if there is one (`charted`). Each draw is mapped alone, where its trajectory
# ends. So the maps cost what the kept draws cost, however many rounds a batch has, on arrays of one size (which JAX
# and a natively prepared map need), and chains stepped in groups map their own draws at the same time.
const KEPT_DRAW = quote
    if charted
        one_R = online_column_rows(PR, c)
        one_G = online_column_rows(PG, c)
        one_F = online_entry_vector(PF, c)
        mapped_one = model_rows(one_R, one_G, one_F, fc)
        one_X = online_copy(mapped_one[1])
        one_GX = online_copy(mapped_one[2])
        one_LP = online_copy(mapped_one[3])
        new_kept_X = online_row(one_X, 1)
        new_kept_G = online_row(one_GX, 1)
        new_kept_F = online_first(one_LP)
    else
        new_kept_X = online_column(PR, c)
        new_kept_G = online_column(PG, c)
        new_kept_F = PF[c]
    end
end

# The kept draws of a call (`kept_X`, `kept_G`, `kept_F` in model coordinates, `kept_count` of them) into the window (for
# the `next_control` refresh) and the store.
const PUSH_STREAM = quote
    kstamp = 1.0
    kpushed = online_window_push_columns(WX, WGX, WS, WLP, wnext, wfilled, kept_X, kept_G, kept_F, kept_count,
                                         kstamp, WC, kept_chain)
    WX = online_copy(kpushed[1])
    WGX = online_copy(kpushed[2])
    WS = online_copy(kpushed[3])
    WLP = online_copy(kpushed[4])
    WC = online_copy(kpushed[7])
    wnext = kpushed[5] + 0
    wfilled = kpushed[6] + 0
    store_columns = size(KS, 2)
    stored_now = online_store_places(kstored, kstride, kept, kept_chain, kept_count, store_columns)
    store_source = online_copy(stored_now[1])
    KS = online_store_fill(KS, store_source, kept_X)
    KF = online_store_fill_entries(KF, store_source, kept_F)
    kstored = online_copy(stored_now[2])
    kstride = stored_now[3] + 0
end
kept_post(placed) = quote
    if kept_count > 0
        kd_add = online_add_kept_div(kept_divergent, kept_chain, kept_div, kept_count)
        kept_divergent = online_copy(kd_add[1])
        n_kept_divergent = n_kept_divergent + kd_add[2]
        $(online_statements(placed ? quote end : PUSH_STREAM)...)
    end
end

# The end of the stream: the gradients, the chains that count, less those the last look left out for their mass, and the
# draws they are cut to, every chain's final
# position in model coordinates, and `next_control` refitted once from the kept draws in the window.
const ROUTINE_FINISH = :(finish!() = begin
    C = length(seeds)
    firsts = online_pool_round(ended_round, completed)
    pool_round = ifelse(firsts[1] > 0, firsts[1], rounds) + 0
    n_nuts = n_nuts + C + C * pool_round
    n_kept_nuts = C * (rounds - pool_round)
    which = online_counted(kept)
    everyone_counted = online_copy(which[1])
    admitted = online_admitted(kept, everyone_counted, low_mass)
    counted = online_copy(admitted[1])
    cut = admitted[2] + 0
    status = ifelse(online_any(counted) & (cut >= 8), 0, 1)
    if control[1] != 0.0
        ffc = online_frame_control(control, effects, shared, form, data)
        RT = online_transpose(R)
        fpoints = model_points(RT, ffc)
        X = online_pick_columns(in_chart, online_transpose(fpoints), R)
    else
        X = online_copy(R)
    end
    kw = online_kept_weights(WS)
    if online_count_positive(kw) >= min_rows
        if control[1] != 0.0
            kprev = online_frame_control(control, effects, shared, form, data)
        else
            kprev = online_frame_control(default_control, effects, shared, form, data)
        end
        kfit = refit(WX, WGX, kw, WC, levels, kprev)
        knew = online_copy(kfit[1])
        knfc = online_frame_control(knew, effects, shared, form, data)
        sitting = online_bools(C, false)
        for c in 1:C
            one_X = online_column_rows(X, c)
            sits_c = sits(one_X, knfc)
            sitting[c] = sits_c
        end
        ktaken = online_bulk_sits(sitting, in_chart)
        if ktaken
            next_control = online_copy(knew)
        end
    end
    phase = 4
end)

# The look at the kept draws: once the median chain has `look_every`
# more kept draws than at the last look, or when the host asks to stop (`forced`), the chains that count
# (`online_counted`) are cut to the shortest of them, and if at least 8 draws a chain are there and every stored
# value is finite, the largest R-hat and the smallest bulk and tail ESS are taken over every coordinate.
# With fewer than ten stored draws per counted chain both ESS are NaN, so neither end rule can pass.
# Before that a counted chain in a region of negligible posterior mass is left out (`online_low_mass`): it keeps as many
# draws as the others and would never agree with them. The verdict is taken afresh at every look. A chain that does
# not count is not judged, so a lagging chain still holds the end.
# Standalone entries end on the stored evidence. A host that retains every draw can defer the finish after a
# thinned look, then confirm it with a stop at this same barrier or continue the stream.
const ROUTINE_LOOK = :(look!(forced) = begin
    C = length(seeds)
    due = online_look_due(kept, look_mark, look_every)
    reached = false
    if due[1] | forced
        look_mark = due[2] + 0.0
        lwhich = online_counted(kept)
        lcounted = online_copy(lwhich[1])
        lcut = lwhich[2] + 0
        low_mass = online_bools(C, false)
        log_mass = online_nan_fill(C)
        log_mass_se = online_nan_fill(C)
        log_mass_ceiling = online_nan_fill(C)
        if online_any(lcounted) & (lcut >= 8)
            lstored = online_stored_cut(lcut, kstride)
            if online_mass_judged(max_admitted_log_mass_gap, ess_carried)
                masses = online_log_masses(KS, KF, lcounted, lstored)
                log_mass = online_copy(masses[1])
                log_mass_se = online_copy(masses[2])
                log_mass_ceiling = online_copy(masses[3])
                low_mass = online_low_mass(log_mass, log_mass_se, log_mass_ceiling, lcounted,
                                           max_admitted_log_mass_gap, min_counted)
                admitted = online_admitted(kept, lcounted, low_mass)
                lcounted = online_copy(admitted[1])
                lcut = admitted[2] + 0
                lstored = online_stored_cut(lcut, kstride)
            end
            diag = worst_ess_rhat(KS, lcounted, lstored)
            if diag[4]
                ess_bulk = diag[1] + 0.0
                ess_tail = diag[2] + 0.0
                rhat = diag[3] + 0.0
                gradients = online_gradient_total(n_nuts, n_first_step, n_model_evaluations, C, rounds)
                rhat_all = online_nan(0.0)
                z_agree = online_nan(0.0)
                reached_b = false
                # The daily update with carried draws that count (rule B): the fresh draws need the ESS
                # the carried ones fall short of, and their means must agree with the carried estimate
                # (`online_agreement`); R-hat is not asked: the chains start from carried posterior draws, and what it
                # would catch, chains that have not mixed, is what the agreement tests.
                if ess_carried > 0.0
                    need = max(ess_target - ess_carried, 0.0)
                    if (ess_bulk >= need) & (ess_tail >= need)
                        agreement = online_agreement(KS, lcounted, lstored, mean_c, sd_c, ess_carried)
                        z_agree = agreement[1] + 0.0
                        z_cut = online_agreement_cut(agree, size(KS, 1))
                        reached_b = agreement[2] & (z_agree < z_cut)
                    end
                end
                # The standard end, which also ends a day whose fresh draws never agree with the carried ones (the
                # end of a day without carried draws).
                reached = online_ess_reached(ess_bulk, ess_tail, rhat, ess_target, rhat_below)
                # Once the counted chains meet the evidence, every chain with kept draws must agree with them: a
                # chain left out for lagging, often one exploring a region the counted
                # chains never reach, holds the end until its draws agree. Only a chain judged above is not asked.
                if reached & !reached_b
                    awhich = online_with_draws(kept)
                    everyone_drawn = online_copy(awhich[1])
                    admitted = online_admitted(kept, everyone_drawn, low_mass)
                    acounted = online_copy(admitted[1])
                    acut = admitted[2] + 0
                    astored = online_stored_cut(acut, kstride)
                    adiag = worst_ess_rhat(KS, acounted, astored)
                    afinite = adiag[4] & true
                    # A partial maximum from the coordinates before a nonfinite draw cannot signal agreement.
                    rhat_all = ifelse(afinite, adiag[3], online_nan(0.0))
                    reached = online_all_agree(rhat_all, afinite, rhat_below)
                end
                reached = reached | reached_b
                look_row = online_look_row(lcut, lcounted, gradients, ess_bulk, ess_tail, rhat, rhat_all, z_agree)
            end
        end
    end
    if forced | (reached & !(defer_thinned & (kstride > 1)))
        stopped = forced & !reached
        finish!()
    end
end)

# A group's stretch of the stream, from the last barrier to the next (`rounds_per_batch` rounds): the rounds in which a
# trajectory ends, in order. A warming chain's report is recorded for the pooled step size and
# sets its own next step size, as the pooled step size's method would (`online_own_next`); a sampling chain's
# trajectory end is a kept draw. No chain reads another's state, so the coordinator, replaying the reports in (round,
# chain) order (`online_reports_at`), finds every warming chain's own step size as the group did.
const GROUP_STREAM = quote
    next_batch = rounds + rounds_per_batch - rounds % rounds_per_batch
    r_n = online_int_zeros(C)
    g_n = online_int_zeros(C)
    w_div = online_int_zeros(C)
    now_round = rounds + 0
    while now_round < next_batch
        now_round = now_round + 1
        next_round = now_round + 1
        for c in 1:C
            advance!(c)
        end
        done = online_tree_done(Ttree)
        for c in 1:C
            if done[c]
                $(TAKE_END.args...)
                if warming[c] > 0.5
                    new_w = w_div[c] + ifelse(Pdiv[c], 1, 0)
                    w_div[c] = new_w
                    slot = (c - 1) * rounds_per_batch + r_n[c] + 1
                    r_round[slot] = now_round
                    acc_c = Pacc[c]
                    acc_r = ifelse(isfinite(acc_c), acc_c, 0.0)
                    r_acc[slot] = acc_r
                    step_r = step[c]
                    r_step[slot] = step_r
                    new_n = r_n[c] + 1
                    r_n[c] = new_n
                    own_c = own_step[c]
                    raw = online_implied(acc_r, step_r, target, growth)
                    own_now = online_own_next(own_c, raw, true, own_gain)
                    own_step[c] = own_now
                    new_step = 1.0 / sqrt(own_now)
                    step[c] = new_step
                else
                    slot = (c - 1) * rounds_per_batch + g_n[c] + 1
                    $(online_statements(KEPT_DRAW)...)
                    g_X[:, slot] = new_kept_X
                    g_F[slot] = new_kept_F
                    g_G[:, slot] = new_kept_G
                    g_round[slot] = now_round
                    new_kept_acc = Pacc[c]
                    g_acc[slot] = new_kept_acc
                    new_kept_steps = Pn[c]
                    g_steps[slot] = new_kept_steps
                    new_kept_div = Pdiv[c]
                    g_div[slot] = new_kept_div
                    new_n = g_n[c] + 1
                    g_n[c] = new_n
                end
                begin!(c, next_round)
            end
        end
    end
end

# What the step and the coordinator do alike before the stream. Asked to stop before it has started, nothing is kept, `X`
# holds the chains' model positions and `next_control` the chart learned so far.
const EARLY_STOP = quote
    if (phase < 3) & stop
        if phase == 1
            n_nuts = n_nuts + online_int_sum(Lsteps) + online_int_sum(Pn)
        end
        phase = 4
        stopped = true
        status = 1
        next_control = online_copy(control)
    end
end
# The first call searches every chain's first step size and starts their first trajectories in round 1.
const LEARN_START = quote
    if phase == 0
        log_step = online_fill(C, log_first_step)
        everyone = online_bools(C, true)
        search!(everyone)
        phase = 1
        first_round = 1
        for c in 1:C
            new_step = exp(log_step[c])
            step[c] = new_step
            begin!(c, first_round)
        end
        rounds = 0
    end
end

@eval @kernel online_step_point($(STEP_PARAMS...)) = begin
    $ROUTINE_SEARCH

    # One batch of learning rounds of every chain, then, once they have ended enough transitions, the window, the
    # refit, the step sizes and the evidence that ends learning.
    learn!() = begin
        $(online_statements(SEGMENT_HEAD, LEARN_ROUNDS)...)
        rounds = next_batch + 0
        trace = online_nan_like(trace)
        if online_int_sum(Lcount) >= n_seg * C
            $(online_statements(learn_barrier(false))...)
        end
    end

    $ROUTINE_BEGIN
    $ROUTINE_ADVANCE
    $ROUTINE_LAND
    $(stream_start(false))
    $ROUTINE_BARRIER

    # The stream to its next barrier: round by round up to the end of the
    # batch, every `rounds_per_batch` rounds, each round one leapfrog step of every chain (`advance!`), then the
    # trajectories that ended in it, in chain order. A warming chain's report goes to
    # the pooled step size and sets its own next step size; a sampling chain's trajectory ends are kept draws. No
    # chain's warm-up ends within a batch: the pool's statistics take every report in round order, the chains pooled
    # in the round the pool settles are kept (`settled_pooled`), and the endings wait for the barrier (`barrier!`). So
    # between barriers a chain reads nothing of the others, and its chains can be stepped in groups.
    stream!() = begin
        C = length(seeds)
        dim = size(R, 1)
        buf = size(kept_X, 2)
        kept_X = online_zeros_matrix(dim, buf)
        kept_F = online_zeros(buf)
        kept_G = online_zeros_matrix(dim, buf)
        nobody_arrived = online_zeros(C)
        member = online_mask_float(in_chart)
        charted = control[1] != 0.0
        fc = online_frame_control(control, effects, shared, form, data)
        yielded = false
        while !yielded
            rounds = rounds + 1
            now_round = rounds + 0
            next_round = now_round + 1
            for c in 1:C
                advance!(c)
            end
            was_warming = online_copy(warming)
            done = online_tree_done(Ttree)
            ended = online_ended(done, was_warming)
            if online_any(ended)
                ended_mask = online_mask_float(ended)
                ended_acc = online_ended_acceptance(ended, Pacc)
                $(pool_reports(:step)...)
            end
            for c in 1:C
                if done[c]
                    $(TAKE_END.args...)
                    if was_warming[c] > 0.5
                        n_divergent = n_divergent + ifelse(Pdiv[c], 1, 0)
                    else
                        kept_count = kept_count + 1
                        $(online_statements(KEPT_DRAW)...)
                        kept_X[:, kept_count] = new_kept_X
                        kept_F[kept_count] = new_kept_F
                        kept_G[:, kept_count] = new_kept_G
                        kept_chain[kept_count] = c
                        kept_round[kept_count] = now_round
                        new_kept_acc = Pacc[c]
                        kept_acc[kept_count] = new_kept_acc
                        new_kept_steps = Pn[c]
                        kept_steps[kept_count] = new_kept_steps
                        new_kept_div = Pdiv[c]
                        kept_div[kept_count] = new_kept_div
                        new_kept = kept[c] + 1
                        kept[c] = new_kept
                    end
                end
            end
            for c in 1:C
                if done[c]
                    if was_warming[c] > 0.5
                        new_step = 1.0 / sqrt(own_step[c])
                        step[c] = new_step
                    end
                    begin!(c, next_round)
                end
            end
            if (now_round % rounds_per_batch) == 0
                barrier!(now_round)
                yielded = true
            end
        end
        $(online_statements(kept_post(false))...)
    end

    $ROUTINE_FINISH
    $ROUTINE_LOOK

    step!() = begin
        chains_checked = $(online_chains_checked(STEP_PARAMS))
        C = length(seeds)
        kept_count = 0
        look_row = online_nan_fill(8)
        $(EARLY_STOP.args...)
        $(LEARN_START.args...)
        if phase == 1
            learn!()
            # the call in which learning ends starts the stream, as the coordinator's does, so that both return the same
            # state after every call
            if phase == 2
                stream_start!()
            end
        else
            learning = 1.0
            trace = online_nan_like(trace)
            if phase == 2
                stream_start!()
                stream!()
                look!(stop)
            else
                if phase == 3
                    if stop
                        look!(stop)
                    else
                        stream!()
                        look!(stop)
                    end
                end
            end
        end
        progress = online_ess_progress(ess_bulk, ess_tail, ess_target)
        finished = phase == 4
    end
end

# A group's step: the chains it is given from the last barrier to the next, from their state and the last
# barrier's values. In learning (phase 1) one segment of each; in the stream (phase 3) the rounds to the end of the
# batch (`GROUP_STREAM`). In any other phase it runs nothing: the coordinator's call before it moves the run on.
@eval @kernel online_group_point($(GROUP_PARAMS...)) = begin
    $ROUTINE_BEGIN
    $ROUTINE_ADVANCE
    $ROUTINE_LAND
    group!() = begin
        chains_checked = $(online_chains_checked(GROUP_PARAMS))
        $(online_statements(SEGMENT_HEAD)...)
        if phase == 1
            $(online_statements(LEARN_ROUNDS)...)
        end
        if phase == 3
            $(online_statements(GROUP_STREAM)...)
        end
        ran = online_bools(C, true)
    end
end

# The coordinator: the work at a barrier, once every chain has run since the last one (`ran`), then
# what the next stretch needs before any group runs. In learning: the window, the refit, the step sizes and the
# evidence (`LEARN_BARRIER`). In the stream: the reports replayed in (round, chain) order through the pooled step
# size, the kept draws merged in that order, the barrier's endings (`barrier!`), the window and the store, and the
# look. Then the first searches (phase 0) or the stream's start (phase 2). A host calls `start` or `carried`, then
# `coordinate`, then each group and, with every group's blocks back in the record, `coordinate`, until `finished`.
const HISTORY_FIELDS = (:WX, :WGX, :WS, :WLP, :WC, :KS, :KF)
const PLACED_STATE = filter(k -> !(k in HISTORY_FIELDS), ONLINE_STATE)
const PLACED_PARAMS = (COORD_PARAMS..., :learn_dest, :order)
for (point, params, placed) in ((:online_coord_point, COORD_PARAMS, false),
                                (:online_placed_point, PLACED_PARAMS, true))
@eval @kernel $point($(params...)) = begin
    $ROUTINE_SEARCH

    learn_barrier!() = begin
        $(online_statements(SEGMENT_HEAD)...)
        next_batch = rounds + rounds_per_batch - rounds % rounds_per_batch
        rounds = next_batch + 0
        trace = online_nan_like(trace)
        if online_int_sum(Lcount) >= n_seg * C
            $(online_statements(learn_barrier(placed))...)
        end
    end

    $ROUTINE_BEGIN
    $(stream_start(placed))
    $ROUTINE_BARRIER

    stream_barrier!() = begin
        C = length(seeds)
        buf = size(kept_X, 2)
        nobody_arrived = online_zeros(C)
        member = online_mask_float(in_chart)
        next_batch = rounds + rounds_per_batch - rounds % rounds_per_batch
        first_round = rounds + 1
        span = next_batch - rounds
        r_used = online_int_zeros(C)
        for j in 1:span
            r = rounds + j
            at = online_reports_at(r_round, r_acc, r_step, r_n, r_used, rounds_per_batch, r, step)
            if at[4]
                ended_mask = online_copy(at[1])
                ended_acc = online_copy(at[2])
                step_at = online_copy(at[3])
                r_used = online_copy(at[5])
                $(pool_reports(:step_at)...)
            end
        end
        n_divergent = n_divergent + online_int_sum(w_div)
        $(online_statements(placed ? quote end : quote
            order_count = online_kept_order(g_round, g_n, rounds_per_batch, first_round, next_batch, buf)
            order = online_copy(order_count[1])
            kept_count = order_count[2] + 0
            kept_chain = online_gather_chains(kept_chain, order, kept_count, rounds_per_batch)
            kept = online_add_counts(kept, g_n)
        end)...)
        kept_X = online_gather_columns(g_X, order, kept_count, buf)
        kept_G = online_gather_columns(g_G, order, kept_count, buf)
        kept_F = online_gather_entries(g_F, order, kept_count, buf)
        kept_round = online_gather_into(kept_round, g_round, order, kept_count)
        kept_acc = online_gather_into(kept_acc, g_acc, order, kept_count)
        kept_steps = online_gather_into(kept_steps, g_steps, order, kept_count)
        kept_div = online_gather_into(kept_div, g_div, order, kept_count)
        rounds = next_batch + 0
        barrier!(next_batch)
        $(online_statements(kept_post(placed))...)
    end

    $ROUTINE_FINISH
    $ROUTINE_LOOK

    coordinate!() = begin
        chains_checked = $(online_chains_checked(COORD_PARAMS))
        C = length(seeds)
        $(online_statements(placed ? quote end : :(kept_count = 0))...)
        look_row = online_nan_fill(8)
        all_ran = online_all(ran)
        $(EARLY_STOP.args...)
        if phase == 1
            if all_ran
                learn_barrier!()
            end
        else
            if phase >= 2
                learning = 1.0
            end
            trace = online_nan_like(trace)
            # in the stream, a stop after the groups have run keeps their stretch
            if phase == 3
                if all_ran
                    stream_barrier!()
                    look!(stop)
                else
                    if stop
                        look!(stop)
                    end
                end
            end
        end
        ran = online_bools(C, false)
        $(LEARN_START.args...)
        if phase == 2
            stream_start!()
        end
        progress = online_ess_progress(ess_bulk, ess_tail, ess_target)
        finished = phase == 4
    end
end
end
# A barrier has to use its incoming rows immediately. First decide what to
# write without reading either history, then coordinate on read-only arrays.
# The same entries serve a single group containing every chain.
const HISTORY_INPUTS = (:phase, :ran, :stop, :n_seg, :transitions, :Lcount, :LX, :LGX, :LLP,
    :rounds, :rounds_per_batch, :g_round, :g_n, :g_X, :g_G, :g_F, :kept_chain, :kept, :kstored, :kstride,
    :wnext, :wfilled, :rows, :store_columns, :look_mark, :look_every)
const HISTORY_RESULTS = (:kept_count, :order, :learn_dest, :learn_stamp, :stream_dest, :store_dest, :compact,
    :kept_chain, :kept, :kstored, :kstride, :wnext, :wfilled, :read_store, :read_window)

@eval @kernel online_history_point($(HISTORY_INPUTS...)) = begin
    history!() = begin
        chains_checked = $(foldl((c, f) -> :(online_same_chains($c, length($f))),
                                  (:ran, :Lcount, :g_n, :kstored); init = :(length(kept))))
        C = length(kept)
        B = length(kept_chain)
        kept_count = 0
        order = online_int_zeros(B)
        learn_dest = online_int_zeros(length(LLP))
        learn_stamp = 0.0
        stream_dest = online_int_zeros(B)
        store_dest = online_int_zeros(B)
        compact = online_bools(B, false)
        # A browser binding marshals even read-only inputs. Tell it which
        # buffers the coordinator can read before it copies them into Wasm.
        read_window = false
        read_store = false
        all_ran = online_all(ran)
        if all_ran & (phase == 1) & !stop
            total = online_int_sum(Lcount)
            if total >= n_seg * C
                read_window = true
                learn_stamp = 1.0 * (transitions + div(total, C))
                natural = online_int_zeros(0)
                learning_rows = online_window_places(LX, LGX, LLP, length(LLP), wnext, wfilled, rows, natural)
                learn_dest = online_copy(learning_rows[1])
                wnext = learning_rows[2] + 0
                wfilled = learning_rows[3] + 0
            end
        end
        # A stop after the groups ran still includes their last batch.
        if all_ran & (phase == 3)
            first_round = rounds + 1
            next_batch = rounds + rounds_per_batch - rounds % rounds_per_batch
            order_count = online_kept_order(g_round, g_n, rounds_per_batch, first_round, next_batch, B)
            order = online_copy(order_count[1])
            kept_count = order_count[2] + 0
            kept_chain = online_gather_chains(kept_chain, order, kept_count, rounds_per_batch)
            kept = online_add_counts(kept, g_n)
            stream_rows = online_window_places(g_X, g_G, g_F, kept_count, wnext, wfilled, rows, order)
            stream_dest = online_copy(stream_rows[1])
            wnext = stream_rows[2] + 0
            wfilled = stream_rows[3] + 0
            writes = online_store_writes(kstored, kstride, kept, kept_chain, kept_count, store_columns)
            store_dest = online_copy(writes[1])
            compact = online_copy(writes[2])
            kstored = online_copy(writes[3])
            kstride = writes[4] + 0
        end
        if phase == 3
            due = online_look_due(kept, look_mark, look_every)
            read_store = stop | (all_ran & due[1])
            read_window = read_store | false
        end
    end
end
