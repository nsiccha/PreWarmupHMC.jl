const MEMORY = 7                                # stored points per lane
const GRADIENT_TOLERANCE = 1e-5                 # a lane ends when no gradient entry is larger, in lane coordinates
const GAIN_TOLERANCE = 2.220446049250313e-9     # or when a step gains less than this, relative to the log density

# One lane: its last MEMORY points, gradients and log densities, all in the model's coordinates, oldest first.
mutable struct Lane
    X::Vector{Vector{Float64}}
    GX::Vector{Vector{Float64}}
    LP::Vector{Float64}
    gradients::Int
    steps::Int
    status::Symbol                              # :moving until the lane stops
    path::Union{Nothing,Vector{Vector{Float64}}}
end

function Lane(t::Target, x0::AbstractVector; record::Bool = false)
    x = collect(Float64, x0)
    gx = similar(x)
    lp = Float64(t.density(gx, x))
    status = isfinite(lp) && all(isfinite, gx) ? :moving : :nonfinite_start
    Lane([x], [gx], [lp], 1, 0, status, record ? [copy(x)] : nothing)
end

function remember!(lane::Lane, x, gx, lp)
    push!(lane.X, x); push!(lane.GX, gx); push!(lane.LP, lp)
    while length(lane.X) > MEMORY
        popfirst!(lane.X); popfirst!(lane.GX); popfirst!(lane.LP)
    end
    lane.steps += 1
    lane.path === nothing || push!(lane.path, copy(x))
    lane
end

# A step length that satisfies the strong Wolfe conditions, or nothing. `value_and_slope(alpha)` is of the minimized
# function along the step.
function wolfe(value_and_slope, value0, slope0)
    search = LineSearches.StrongWolfe(; c_1 = 1e-4, c_2 = 0.9)
    try
        alpha, _ = search(value_and_slope, 1.0, value0, slope0)
        return isfinite(alpha) && alpha > 0 ? Float64(alpha) : nothing
    catch err
        err isa LineSearches.LineSearchException || rethrow()
        return nothing
    end
end

"""
    step!(lane, t, S; search = :wolfe, blocks = nothing, rescue = true) -> Bool

One step of a lane in the lane coordinates that the stand-ins `S` give. Returns `false` when the lane has stopped;
`lane.status` then says why.

The lane's stored points are first written in the current coordinates, so its curvature pairs are exact for the
coordinates it is in. The step is the L-BFGS direction with a line search (`search = :wolfe`: a step length that
satisfies the strong Wolfe conditions; `:backtrack`: the step halved until it gains). With `rescue`, when the Wolfe
search finds nothing along the L-BFGS direction, it is tried along the gradient, the stored points are forgotten
after the step, and the gain tolerance is not applied to it. A search that finds nothing ends in halving the step
until it gains.
"""
function step!(lane::Lane, t::Target, S::StandIns; search::Symbol = :wolfe, blocks::Union{Nothing,AbstractVector{Bool}} = nothing, rescue::Bool = true)
    written = [rewrite(t, S, lane.X[i], lane.GX[i], lane.LP[i]) for i in eachindex(lane.X)]
    finite(w) = all(isfinite, w[1]) && isfinite(w[2]) && all(isfinite, w[3])
    if !all(finite, written)
        written = written[end:end]              # the stored points cannot be written in these coordinates: keep the newest
        if !finite(written[1])
            lane.status = :nonfinite_coordinates
            return false
        end
    end
    Q, G = first.(written), last.(written)
    q, f, g = written[end]
    if maximum(abs, g) <= GRADIENT_TOLERANCE
        lane.status = :gradient_below_tolerance
        return false
    end
    p, pairs = direction(Q, G, blocks)
    if !all(isfinite, p) || dot(p, g) <= 0
        p, pairs = direction(Q[end:end], G[end:end], blocks)
    end

    tried = Dict{Tuple{Int,Float64},Evaluation}()               # every point evaluated in this step: (direction, length)
    which = 1
    at(alpha) = get!(() -> evaluate(t, S, q .+ alpha .* p), tried, (which, Float64(alpha)))
    value(alpha) = (e = at(alpha); e.finite ? -e.f : 1e30)      # not finite: a very high value, so a search backs off
    value_and_slope(alpha) = (e = at(alpha); e.finite ? (-e.f, -dot(e.gq, p)) : (1e30, 0.0))
    try_wolfe() = search === :wolfe ? wolfe(value_and_slope, -f, -dot(g, p)) : nothing

    alpha = try_wolfe()
    fallback = false
    if alpha === nothing && rescue
        fallback = true
        if pairs > 0
            p, pairs = direction(Q[end:end], G[end:end], blocks)
            which = 2
            alpha = try_wolfe()
        end
    end
    if alpha === nothing                                         # halve until the step gains (Armijo)
        a, slope = 1.0, dot(p, g)
        for _ in 1:60
            if value(a) <= -f - 1e-4 * a * slope
                alpha = a
                break
            end
            a *= 0.5
        end
    end
    lane.gradients += length(tried)
    if alpha === nothing || !at(alpha).finite
        lane.status = :no_step_gains
        return false
    end
    e = at(alpha)
    small = !fallback && e.f - f <= GAIN_TOLERANCE * max(abs(f), abs(e.f), 1.0)
    if fallback
        empty!(lane.X); empty!(lane.GX); empty!(lane.LP)
    end
    remember!(lane, e.x, e.gx, e.lp)
    if small
        lane.status = :gain_below_tolerance
        return false
    end
    true
end

"""
    LaneEnds

What [`lanes`](@ref) returns. Per lane (columns of `x`): its last point in the model's coordinates, the log density
there, why it stopped (`status`), how many gradients of the model it took and how many steps. `standins` are the
stand-ins of the last round, `rounds` the rounds run, `solves` how often the stand-ins were solved and
`solves_kept_back` how often a solve was not finite and the stand-ins of the round before were kept. `paths` holds
every lane's points, one per column, when they were recorded.

A lane's `status` is `:gain_below_tolerance` or `:gradient_below_tolerance` when it ended by itself,
`:nonfinite_start` when the log density or its gradient is not finite at its starting point (it takes no step),
`:no_step_gains` or `:nonfinite_coordinates` when it could not go on, and `:still_moving` when the rounds ran out.
"""
struct LaneEnds
    x::Matrix{Float64}
    lp::Vector{Float64}
    status::Vector{Symbol}
    gradients::Vector{Int}
    steps::Vector{Int}
    standins::StandIns
    rounds::Int
    solves::Int
    solves_kept_back::Int
    paths::Union{Nothing,Vector{Matrix{Float64}}}
end

"""
    ended(ends) -> BitVector

Which lanes ended by themselves: by the gain tolerance or the gradient tolerance.
"""
ended(e::LaneEnds) = [s === :gain_below_tolerance || s === :gradient_below_tolerance for s in e.status]

function Base.show(io::IO, e::LaneEnds)
    n = length(e.status)
    print(io, "LaneEnds: ", count(ended(e)), " of ", n, " lanes ended by themselves, ", sum(e.gradients),
          " gradients in ", e.rounds, " rounds")
end

# The points the shared stand-ins are solved from: every lane's last MEMORY points (a lane with fewer repeats its
# oldest), of those the half with the higher log density. `nothing` when too few of them are finite.
function pooled_points(t::Target, all_lanes::Vector{Lane})
    X, GX, LP = Vector{Float64}[], Vector{Float64}[], Float64[]
    for lane in all_lanes
        m = length(lane.LP)
        for i in vcat(fill(1, MEMORY - m), 1:m)
            push!(X, lane.X[i]); push!(GX, lane.GX[i]); push!(LP, lane.LP[i])
        end
    end
    ok = [isfinite(LP[i]) && all(isfinite, GX[i]) && all(isfinite, X[i]) for i in eachindex(LP)]
    half = length(LP) ÷ 2
    order = sortperm([ok[i] ? -LP[i] : Inf for i in eachindex(LP)])
    take = [i for i in order[1:half] if ok[i]]
    length(take) >= 2 * (length(t.shared) + 2) || return nothing
    chosen = [take[mod1(k, length(take))] for k in 1:half]      # always `half` points; finite ones repeat if some are not
    X[chosen], GX[chosen]
end

function shared_standins(t::Target, X, GX)
    M, J = length(X), length(t.effects)
    centered, pull, ls = zeros(M, J), zeros(M, J), zeros(M, J)
    theta, lambda = zeros(M, length(t.shared)), zeros(M)
    for b in 1:M
        centered[b, :], pull[b, :], ls[b, :], lambda[b] = pulls(t, X[b], GX[b])
        theta[b, :] .= view(X[b], t.shared)
    end
    first(solve_standins(centered, pull, ls, theta, lambda))
end

# Call `work(target, i)` for every `i` of `items`, shared out over the targets: the items are cut into as many
# contiguous parts as there are targets, and each part runs in one task with its own target.
function shared_out(work, targets::Vector{<:Target}, items::Vector{Int})
    n = min(length(targets), length(items))
    if n <= 1
        foreach(i -> work(targets[1], i), items)
        return nothing
    end
    bounds = [round(Int, k * length(items) / n) for k in 0:n]
    running = map(1:n) do k
        Threads.@spawn for i in view(items, bounds[k]+1:bounds[k+1])
            work(targets[k], i)
        end
    end
    foreach(fetch, running)
    nothing
end

"""
    lanes(t::Target, x0; coordinates = :shared, metric = :blocks, search = :wolfe, rescue = true,
          max_rounds = Inf, record = false, tasks = Threads.nthreads()) -> LaneEnds

Run one L-BFGS lane from every column of `x0` (points in the model's unconstrained coordinates), all lanes together:
one step per lane and round, until every lane has stopped.

The starting points are supplied from outside; nothing here is random. Within a round the lanes do not depend on
each other, so their steps run on `tasks` tasks, and the result is the same for every number of tasks.

- `coordinates = :shared` (the default): before every round but the first, the stand-ins are solved for all lanes
  together from the lanes' stored points; the first round is noncentered. `:prior`: no stand-ins, every effect
  measured by its prior alone (the noncentered control).
- `metric = :blocks` (the default) or `:scalar`: the optimizer's first scale, see [`direction`](@ref).
- `search` and `rescue`: see [`step!`](@ref).
- `max_rounds`: no limit by default, so the call returns when every lane has stopped. A measurement can set one;
  lanes that have not stopped by then are returned as `:still_moving`.
- `record`: keep every lane's points.
- `tasks`: how many tasks share a round's steps. Each gets its own replicate of the target ([`Target`](@ref)).
"""
function lanes(t::Target, x0::AbstractMatrix; coordinates::Symbol = :shared, metric::Symbol = :blocks, search::Symbol = :wolfe,
               rescue::Bool = true, max_rounds::Real = Inf, record::Bool = false, tasks::Integer = Threads.nthreads())
    coordinates in (:shared, :prior) || throw(ArgumentError("coordinates is :shared or :prior, got :$coordinates"))
    metric in (:blocks, :scalar) || throw(ArgumentError("metric is :blocks or :scalar, got :$metric"))
    search in (:wolfe, :backtrack) || throw(ArgumentError("search is :wolfe or :backtrack, got :$search"))
    d = dimension(t)
    size(x0, 1) == d || throw(DimensionMismatch("the starting points have $(size(x0, 1)) rows, the model has $d coordinates"))
    tasks >= 1 || throw(ArgumentError("tasks must be at least 1, got $tasks"))
    targets = replicates(t, min(tasks, max(size(x0, 2), 1)))
    blocks = metric === :blocks ? [i in t.shared for i in 1:d] : nothing
    all_lanes = Vector{Lane}(undef, size(x0, 2))
    shared_out(targets, collect(eachindex(all_lanes))) do target, i
        all_lanes[i] = Lane(target, view(x0, :, i); record)
    end
    S = StandIns(length(t.effects), length(t.shared))
    active = [i for i in eachindex(all_lanes) if all_lanes[i].status === :moving]
    rounds = solves = kept_back = 0
    while !isempty(active) && rounds < max_rounds
        if rounds > 0 && coordinates === :shared
            pool = pooled_points(t, all_lanes)
            if pool !== nothing
                solved = shared_standins(t, pool...)
                solves += 1
                all(isfinite, solved) ? (S = solved) : (kept_back += 1)
            end
        end
        standins = S                         # the tasks read this round's stand-ins
        moving = fill(false, length(all_lanes))     # one entry per lane, written by the lane's task
        shared_out(targets, active) do target, i
            moving[i] = step!(all_lanes[i], target, standins; search, blocks, rescue)
        end
        active = [i for i in active if moving[i]]
        rounds += 1
    end
    status = [lane.status === :moving ? :still_moving : lane.status for lane in all_lanes]
    LaneEnds(reduce(hcat, [lane.X[end] for lane in all_lanes]), [lane.LP[end] for lane in all_lanes], status,
             [lane.gradients for lane in all_lanes], [lane.steps for lane in all_lanes], S, rounds, solves, kept_back,
             record ? [reduce(hcat, lane.path) for lane in all_lanes] : nothing)
end
