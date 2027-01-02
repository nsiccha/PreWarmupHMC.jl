# Include signed zeros, NaN payloads, and unwritten tails of sampler buffers.
online_same_bits(x::AbstractArray{Float64}, y::AbstractArray{Float64}) =
    size(x) == size(y) && reinterpret(UInt64, vec(x)) == reinterpret(UInt64, vec(y))
online_same_bits(x::Float64, y::Float64) = x === y
online_same_bits(x, y) = isequal(x, y)
