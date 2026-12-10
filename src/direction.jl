"""
    direction(Q, G, blocks) -> step, pairs

The L-BFGS direction of ascent at the newest of a lane's stored points, from the stored points `Q` and gradients `G`
(oldest first) written in the current coordinates. `pairs` is the number of curvature pairs used.

A pair of consecutive points is left out unless it shows positive curvature. Without any pair the step is along the
gradient, of unit length at most.

`blocks` chooses the first metric of the two-loop recursion. `nothing`: one number for all coordinates, from the
newest pair. A mask of the shared parameters: 1 for every effect's coordinate (in lane coordinates an effect is a
standard normal given the shared parameters, so that is a Newton step for it) and one number, from the newest
pair's shared part, for the shared parameters.
"""
function direction(Q::AbstractVector{<:AbstractVector}, G::AbstractVector{<:AbstractVector}, blocks::Union{Nothing,AbstractVector{Bool}})
    g = G[end]
    S, Y, sy = Vector{Float64}[], Vector{Float64}[], Float64[]
    for i in 1:length(Q)-1
        s = Q[i+1] - Q[i]
        y = -(G[i+1] - G[i])                       # the minimized function is minus the log density
        c = dot(s, y)
        if isfinite(c) && c > 1e-12 * sqrt(dot(s, s) * dot(y, y))
            push!(S, s); push!(Y, y); push!(sy, c)
        end
    end
    isempty(S) && return g ./ max(norm(g), 1.0), 0
    r = -g
    alpha = zeros(length(S))
    for i in reverse(eachindex(S))
        alpha[i] = dot(S[i], r) / sy[i]
        r .-= alpha[i] .* Y[i]
    end
    whole = sy[end] / dot(Y[end], Y[end])
    if blocks === nothing
        r .*= whole
    else
        sp, yp = S[end][blocks], Y[end][blocks]
        gamma = dot(yp, yp) > 0 && dot(sp, yp) > 0 ? dot(sp, yp) / dot(yp, yp) : whole
        r[blocks] .*= gamma
    end
    for i in eachindex(S)
        beta = dot(Y[i], r) / sy[i]
        r .+= (alpha[i] - beta) .* S[i]
    end
    -r, length(S)
end
