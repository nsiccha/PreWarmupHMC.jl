# Where the warm-up's randomness comes from. Two sources:
#
# - an `AbstractRNG`: a `UInt64` key per NUTS transition and standard normals for every step-size search, drawn in
#   the loop's order (the stored runs);
# - [`OnlineSeeds`](@ref): counter-based variates, one seed per chain. Every draw of a chain is a numbered transition
#   of that chain's seed, so the same numbers come out however the run is cut into calls, which is what the
#   resumable entries need, and what lets the plain loop and the entries consume the same variates.

"""
    OnlineSeeds(seeds)

Counter-based variates for [`online_warmup`](@ref): chain `c` draws from seed `seeds[c]` and numbers its draws
0, 1, 2, ... in the order it makes them. A NUTS transition takes the next number's variates (ReactiveKernelMethods'
`nuts_variates(seed, number, 1, d, max_depth)`). A step-size search also takes the next number and uses only its
standard normals, as the momentum of its trial step. So the first search of a chain is its number 0, which is what
ReactiveKernelMethods reserves for a chain's initial search.

`next` holds each chain's next number; it is advanced in place.
"""
mutable struct OnlineSeeds
    seeds::Vector{Int64}
    next::Vector{Int}
end
OnlineSeeds(seeds::AbstractVector{<:Integer}) = OnlineSeeds(collect(Int64, seeds), zeros(Int, length(seeds)))

"""
    draw_key!(source, c) -> key

The randomness of chain `c`'s next NUTS transition: a `UInt64` from an `AbstractRNG`, or `(seed, number)` from
[`OnlineSeeds`](@ref) (the chain's number then moves on by one).
"""
draw_key!(rng, c::Integer) = rand(rng, UInt64)
function draw_key!(S::OnlineSeeds, c::Integer)
    key = (S.seeds[c], S.next[c])
    S.next[c] += 1
    key
end

"""
    draw_normals!(source, nuts, d, todo) -> Z

The standard normals of a step-size search, one column per chain (`d` × chains): from an `AbstractRNG` every column
(`randn(rng, d, C)`, as the stored runs drew them); from [`OnlineSeeds`](@ref) the columns of the chains searched
(`todo`), each the normals of the chain's next number ([`online_normals`](@ref)), and zeros elsewhere.
"""
draw_normals!(rng, nuts, d::Integer, todo::AbstractVector{Bool}) = randn(rng, d, length(todo))
function draw_normals!(S::OnlineSeeds, nuts, d::Integer, todo::AbstractVector{Bool})
    Z = zeros(d, length(todo))
    for c in eachindex(todo)
        todo[c] && (Z[:, c] .= online_normals(nuts, draw_key!(S, c), d))
    end
    Z
end

"""
    online_normals(nuts, key, d) -> Vector

The `d` standard normals of the counter-based draw `key = (seed, number)`: the momentum's normals of that number
(ReactiveKernelMethods' `nuts_variates`). Defined for the transitions of the package extension that read counter-based
variates.
"""
function online_normals end

"""
    online_value_and_gradient(nuts, t, control, r) -> (f, g)

The sampler's log density at frame position `r` and its gradient, as the step-size search evaluates it: the
transition's own target when it has one (so that the search and the transitions evaluate the same function), else
[`frame_value_and_gradient`](@ref).
"""
online_value_and_gradient(nuts, t, control, r) = (v = frame_value_and_gradient(t, control, r); (v[1], v[2]))
