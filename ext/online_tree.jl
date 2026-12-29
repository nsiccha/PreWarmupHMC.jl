# The entries' NUTS one leapfrog step at a time, so that chains never wait for each other. A round is one leapfrog
# step of every chain:
# ReactiveKernelMethods' `nuts_advance_kernel` advances a chain's tree by one leaf a call and reports `done` on the
# call that ends the transition, the same transition the NUTS segment gives for the same variates. So each chain's
# tree lives in the state between calls, beside the integrator's point (`PR`, `PF`, `PG`) and what the tree is pinned
# to while it runs.
#
# The tree is ReactiveKernelMethods' opaque record (`advance_method`, online_nuts.jl): scalars, counts, flags, vectors
# of the dimension and `max_depth`×d checkpoints. The entries hold every chain's tree in one state field, `Ttree`, with
# one column a chain, as the first stage holds its walkers (`first_walker_get`): the scalars, counts and flags first,
# one row each in the slots' order (a count as its value, at most 2^max_depth, and a flag as 1 or 0), then the vectors,
# then the checkpoints, each column-major. A chain's tree is written back by one indexed write of its own column, a
# group takes and returns its chains' columns like any other's, and a fresh tree is `online_fresh_tree`'s column. One
# field keeps the entries small: ReactiveKernelMethods compiles a point into one Julia function with each routine
# written out at every call, so a state field a slot (36 of them) added several statements a slot at every `begin!` and
# `advance!`. The slots' names, number and order are ReactiveKernelMethods' and change with its versions,
# so a saved `Ttree` is read only in the layout it was written in (`tree_layout_matches`).

# The stopping rule the entries' NUTS runs (`nuts_segment_method`'s default, ReactiveKernelMethods' `:dynamichmc`).
const TREE_RULE = :dynamichmc
# A fresh tree of the step the entries run, on a target that is never called.
const TREE_EXEMPLAR = advance_method(online_joint_target(nothing), TREE_RULE, 2, 2, 0, 1).tree
const TREE_SLOTS = keys(TREE_EXEMPLAR)
tree_kind(::Bool) = :flag
tree_kind(::Integer) = :count
tree_kind(::AbstractFloat) = :scalar
tree_kind(::AbstractVector) = :vector
tree_kind(::AbstractMatrix) = :checkpoint
const TREE_KINDS = map(tree_kind, Tuple(TREE_EXEMPLAR))
tree_slots(kinds...) = Tuple(s for (s, k) in zip(TREE_SLOTS, TREE_KINDS) if k in kinds)
# The slots that take one row of a chain's column, `dim` rows and `depth dim` rows, in the column's order.
const TREE_SMALL = tree_slots(:scalar, :count, :flag)
const TREE_VECTORS = tree_slots(:vector)
const TREE_CHECKPOINTS = tree_slots(:checkpoint)
const TREE_N_SMALL, TREE_N_VECTORS, TREE_N_CHECKPOINTS = length(TREE_SMALL), length(TREE_VECTORS), length(TREE_CHECKPOINTS)
tree_row(s) = findfirst(==(s), TREE_SMALL)
# The rows of a chain's column for `d` coordinates and checkpoints of `D` rows.
tree_height(d, D) = TREE_N_SMALL + (TREE_N_VECTORS + TREE_N_CHECKPOINTS * D) * d
# Whether a saved `Ttree` has this layout. `slots` are the names its save recorded, `nothing` before 0.1.74: the height
# alone then tells the layouts of ReactiveKernelMethods 0.1.90 (18 vectors), 0.1.91 (16) and 0.1.99 (16, and the flag
# `standard_momentum`, which says that the momenta are in the metric's own coordinates) apart.
tree_layout_matches(Ttree, slots, d, D) = size(Ttree, 1) == tree_height(d, D) && (slots === nothing || slots == TREE_SLOTS)

# A running tree is pinned to what it started with, since ReactiveKernelMethods requires every input but the point to
# stay as it is until `done`: the variates' number (`Tt`; `search!` moves `next_t` while trees run), the chart's
# control (`Tcontrol`, L×C) and the metric (`Tim` d×C; `TU`, the k directions as a (d k)×C column a chain; `TS`, k×C).
# The step size needs no copy: `step[c]` changes only just before chain c starts its next tree.
const TREE_PINNED = (:Tt, :Tcontrol, :Tim, :TU, :TS)
const TREE_STATE = (TREE_PINNED..., :Ttree)
# The fields that hold one entry a chain, and one column a chain.
const TREE_ENTRIES = (:Tt,)
const TREE_COLUMNS = (:Tcontrol, :Tim, :TU, :TS, :Ttree)

# The one-step NUTS's arguments, in its own order, and its result.
const ADVANCE_ARGUMENTS = (:tree, :variates, :transition, :position, :logdensity, :gradient, :step_size,
                           :inverse_mass, :metric_directions, :metric_variances, :control, :max_depth,
                           :divergence_threshold)
# What the entries call `advance_model` and `advance_frame` with: the same, but for the chart's control, which is chain
# `chain`'s column of the pinned ones (`Tcontrol`) and the fields that go with it (`FRAME_FIELDS`). `trajectory` is the
# number the column was pinned under (`Tt`), which tells a native leaf that it has not changed. The matrix is passed
# as it is: copying the column out would move the whole control several times at each leapfrog step, and a wide chart's is
# much longer than the position.
const LEAF_ARGUMENTS = (ADVANCE_ARGUMENTS[1:10]..., :pinned, :chain, :trajectory, :effects, :shared, :form, :data,
                        ADVANCE_ARGUMENTS[12:13]...)
const ADVANCE_RESULT = (:tree, :position, :logdensity, :gradient, :done, :n_states, :depth, :diverged,
                        :acceptance_rate)

# A matrix as one column (column-major), and back.
@traceable function online_vec(M)
    m = size(M, 1)
    n = size(M, 2)
    v = zeros(m * n)
    for j in 1:n
        for i in 1:m
            v[(j - 1) * m + i] = M[i, j]
        end
    end
    v
end
@traceable function online_unvec(v, m, n)
    M = zeros(m, n)
    for j in 1:n
        for i in 1:m
            M[i, j] = v[(j - 1) * m + i]
        end
    end
    M
end

# Chain c's tree from its column of `Ttree`, for `dim` coordinates, and a tree as such a column. The checkpoints' rows
# a slot (`depth`) follow from the column's, so both are sized by arrays alone.
tree_take_small(s, k) = (x = :(T[$(tree_row(s)), c]); k === :scalar ? x : k === :count ? :(Int(floor($x))) : :($x > 0.5))
@eval @traceable function online_tree_take(T, c, dim)
    height = size(T, 1)
    depth = div(height - $TREE_N_SMALL - $TREE_N_VECTORS * dim, $TREE_N_CHECKPOINTS * dim)
    $((:($s = zeros(dim)) for s in TREE_VECTORS)...)
    for i in 1:dim
        $((:($s[i] = T[$TREE_N_SMALL + $(n - 1) * dim + i, c]) for (n, s) in enumerate(TREE_VECTORS))...)
    end
    $((:($s = zeros(depth, dim)) for s in TREE_CHECKPOINTS)...)
    first_row = $TREE_N_SMALL + $TREE_N_VECTORS * dim
    for j in 1:dim
        for i in 1:depth
            $((:($s[i, j] = T[first_row + ($(n - 1) * dim + j - 1) * depth + i, c])
               for (n, s) in enumerate(TREE_CHECKPOINTS))...)
        end
    end
    (; $((Expr(:kw, s, s in TREE_SMALL ? tree_take_small(s, k) : s) for (s, k) in zip(TREE_SLOTS, TREE_KINDS))...))
end
tree_pack_small(s) = (x = :(tree.$s); k = TREE_KINDS[findfirst(==(s), TREE_SLOTS)];
                      k === :scalar ? x : k === :count ? :(1.0 * $x) : :(ifelse($x, 1.0, 0.0)))
@eval @traceable function online_tree_pack(tree)
    depth = size(tree.$(first(TREE_CHECKPOINTS)), 1)
    dim = size(tree.$(first(TREE_CHECKPOINTS)), 2)
    first_row = $TREE_N_SMALL + $TREE_N_VECTORS * dim
    column = zeros(first_row + $TREE_N_CHECKPOINTS * depth * dim)
    $((:(column[$(tree_row(s))] = $(tree_pack_small(s))) for s in TREE_SMALL)...)
    for i in 1:dim
        $((:(column[$TREE_N_SMALL + $(n - 1) * dim + i] = tree.$s[i]) for (n, s) in enumerate(TREE_VECTORS))...)
    end
    for j in 1:dim
        for i in 1:depth
            $((:(column[first_row + ($(n - 1) * dim + j - 1) * depth + i] = tree.$s[i, j])
               for (n, s) in enumerate(TREE_CHECKPOINTS))...)
        end
    end
    column
end

# The rows of a fresh tree's column that are not 0, with their values: none before ReactiveKernelMethods 0.1.99, and since
# then `standard_momentum`.
const TREE_FRESH = Tuple(row => x for (row, x) in enumerate(online_tree_pack(TREE_EXEMPLAR)) if x != 0)
all(first(entry) <= TREE_N_SMALL for entry in TREE_FRESH) || error(
    "ReactiveKernelMethods $(pkgversion(ReactiveKernelMethods)) starts a NUTS tree with a vector that is not 0, which " *
    "`online_fresh_tree` does not write")
@eval @traceable function online_fresh_tree(height)
    column = zeros(height)
    $((:(column[$row] = $x) for (row, x) in TREE_FRESH)...)
    column
end

# The chains whose tree reported `done` on its last call (it is no longer in a transition).
@eval @traceable function online_tree_done(T)
    C = size(T, 2)
    out = fill(false, C)
    for c in 1:C
        out[c] = T[$(tree_row(:in_transition)), c] < 0.5
    end
    out
end

# The statements that make the tree fields for `C` chains in a start, for checkpoints of `max_depth` rows, after the
# metric: nothing pinned yet, and no tree, which each chain gets with its first trajectory (`begin!`).
const TREE_INIT = quote
    Tt = online_int_zeros(C)
    Tcontrol = online_zeros_matrix(length(default_control), C)
    Tim = online_zeros_matrix(dim, C)
    TU = online_zeros_matrix(dim * length(metric_variances), C)
    TS = online_zeros_matrix(length(metric_variances), C)
    Ttree = online_zeros_matrix($TREE_N_SMALL + ($TREE_N_VECTORS + $TREE_N_CHECKPOINTS * max_depth) * dim, C)
end

# Exemplars of the tree fields, for `d` coordinates, `C` chains, a control of `L` numbers, `k` metric directions and
# checkpoints of `D` rows; and of the values the entries compute from a tree (`tree_hints`).
tree_state_exemplar(d, C, L, k, D) =
    (; Tt = zeros(Int, C), Tcontrol = zeros(L, C), Tim = zeros(d, C), TU = zeros(d * k, C), TS = zeros(k, C),
       Ttree = zeros(tree_height(d, D), C))
function tree_hints(d, k, D)
    column = online_fresh_tree(tree_height(d, D))
    tree = online_tree_take(reshape(column, :, 1), 1, d)
    (; tree_c = tree, tree_new = column, fresh_tree = column,
       leaf_tree = tree, leaf_done = false, leaf_depth = 0)
end
