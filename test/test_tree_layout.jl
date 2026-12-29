# The entries keep each chain's running NUTS tree as a column of `Ttree` (ext/online_tree.jl). The column's layout must be
# that of the step they run, whose metric is low-rank: a layout read from another metric's tree lets a save of another
# ReactiveKernelMethods pass for this one's, and its momenta are then read in the wrong coordinates.
using ReactiveKernelMethods

@testset "a running tree is saved in the layout of the step that continues it" begin
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    d, D = 3, 4
    t = Target(["m", "x[1]", "x[2]"], [2, 3], ones(2), (g, x) -> (g .= -x; -sum(abs2, x) / 2),
               (mu, ls, x) -> (fill!(mu, 0.0); fill!(ls, 0.0); 0.0), (out, x, cmu, cls, clambda) -> fill!(out, 0.0))
    nuts = PreWarmupHMC.segment_online_nuts(t; max_depth = D)
    L = nuts.control_length

    # a fresh tree and its column
    (; tree) = ext.advance_method(ext.online_joint_target(nuts.frame), nuts.rule, d, D, 1, L)
    @test keys(tree) == ext.TREE_SLOTS
    column = ext.online_fresh_tree(ext.tree_height(d, D))
    @test column == ext.online_tree_pack(tree)
    @test isequal(ext.online_tree_take(reshape(column, :, 1), 1, d), tree)
    @test !tree.in_transition && ext.online_tree_done(reshape(column, :, 1)) == [true]

    # A transition with a metric that is not the identity, whose tree goes through its column between the steps as it does
    # in the entries, and in a save: the segment's draw.
    v = ext.nuts_variates(7, 1, 1, d, D)
    mass, U, S = [0.5, 2.0, 1.5], reshape([0.6, 0.0, 0.8], d, 1), [3.0]
    q0 = [0.3, -1.2, 0.8]
    whole = ext.segment_tapes(nuts, v, q0, -sum(abs2, q0) / 2, -q0, 0.4, zeros(L), 1;
                              inverse_mass = mass, metric_directions = U, metric_variances = S)
    q, f, g, steps, done = copy(q0), -sum(abs2, q0) / 2, -q0, 0, false
    while !done && steps < 2^D
        carried = ext.online_tree_take(reshape(copy(column), :, 1), 1, d)
        out = ext.segment_advance(nuts, carried, v, 1, q, f, g, 0.4, mass, U, S, zeros(L), D, 1000.0)
        @test keys(out.tree) == ext.TREE_SLOTS
        column, q, f, g = ext.online_tree_pack(out.tree), copy(out.position), out.logdensity, copy(out.gradient)
        steps, done = steps + 1, out.done
    end
    @test done && steps > 1 && steps == whole.gradient_counts[1]
    @test q == whole.positions[:, 1] && f == whole.logdensities[1] && g == whole.gradients[:, 1]

    # Which saves go on: this layout's, with its names or without (before 0.1.74). Not one of other names, nor one with a
    # number fewer, as ReactiveKernelMethods 0.1.98 has against 0.1.99, nor one with two vectors more (0.1.90).
    n = ext.tree_height(d, D)
    matches(height, slots) = ext.tree_layout_matches(zeros(height, 4), slots, d, D)
    @test matches(n, ext.TREE_SLOTS) && matches(n, nothing)
    @test !matches(n, reverse(ext.TREE_SLOTS)) && !matches(n - 1, ext.TREE_SLOTS[1:end-1])
    @test !any(matches(height, nothing) for height in (n - 1, n + 1, n + 2d))
end
