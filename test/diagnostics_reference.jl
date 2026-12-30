# On the same draws as the original nine cases, bulk and tail are the outputs of MCMCDiagnosticTools 0.3.20
# recorded in ReactiveKernelMethods 0.1.99 (test/diagnostics_reference_values.jl, bulk_all and tail_all).
# For x = reshape(v, n, m, 1), ess(x; kind = :bulk, maxlag = n) and ess(x; kind = :tail, maxlag = n)
# split each chain in two. With fewer than five draws per half neither ESS is defined.
# R-hat retains the NumPyro 0.22.0 split_gelman_rubin values recorded on 22 December 2026 in Float64.
#
#   scores(v) = the standard normal quantiles of (r - 3/8) / (m n + 1/4), `r` the average ranks of all of `v`
#   rhat      = the larger split_gelman_rubin of scores(v) and of scores(|v - median(v)|); NaN if either is
#
# The draws are synthetic and are made here, so that the same numbers can be made in any language: whole numbers from
# Park and Miller's generator (48271 modulo 2^31 - 1), and sums and products that a Float64 holds exactly. Only
# `:heavy` rounds, once a draw, in a division. No library's random numbers and no `log` or `cos` are involved.

# Coordinate `kind` of `m` chains of `n` draws, chain by chain. `seed` is a whole number from 1 to 2^31 - 2.
function reference_draws(kind::Symbol, m, n, seed)
    state = seed
    uniform() = (state = mod(48271 * state, 2147483647); state / 2147483648)
    normal() = sum(uniform() for _ in 1:12) - 6              # mean 0, variance 1, nearly normal
    foreach(_ -> uniform(), 1:20)                            # small seeds start alike
    v = zeros(m * n)
    for k in 1:m
        walk = 0.0
        for i in 1:n
            v[(k - 1) * n + i] =
                if kind === :normal
                    normal()
                elseif kind === :short_memory                # x = x / 2 + noise, cut to 20 binary places
                    walk = floor((walk / 2 + normal()) * 1048576) / 1048576
                elseif kind === :long_memory                 # x = 63 x / 64 + noise, likewise
                    walk = floor((walk * 63 / 64 + normal()) * 1048576) / 1048576
                elseif kind === :shifted                     # the chains' means differ
                    normal() + (0.0, 0.25, 1.0, 2.0)[k]
                elseif kind === :tied
                    floor(2 * normal() + 0.5)
                elseif kind === :drifting
                    walk += normal()
                    walk / 4 + normal()
                elseif kind === :constant
                    1.5
                elseif kind === :heavy                       # tails like a Cauchy distribution's
                    u = 2 * uniform() - 1
                    u / (1 - abs(u))
                else
                    throw(ArgumentError("no such kind of draws: $kind"))
                end
        end
    end
    v
end

# Nine cases, each probing one part: `chains` chains of `draws` draws, and per coordinate what `reference_draws` takes
# and the recorded values. The second autocorrelated coordinate needs lags beyond 64, where the ESS changes to an FFT.
const DIAGNOSTICS_REFERENCE = [
    (name = "independent", chains = 4, draws = 100, coordinates = [
     (kind = :normal, seed = 101, bulk = 407.01897617795726, tail = 341.6129958567503,
      rhat = 1.0010078053753213),
     (kind = :normal, seed = 102, bulk = 410.243370429158, tail = 374.0192224379442,
      rhat = 0.9972752101648824),
     (kind = :normal, seed = 103, bulk = 282.58507344568, tail = 356.5082236515974,
      rhat = 1.0113796005659412),
    ]),
    (name = "autocorrelated", chains = 4, draws = 257, coordinates = [
     (kind = :short_memory, seed = 201, bulk = 263.05684098203403, tail = 621.7740889346397,
      rhat = 1.008057314070023),
     (kind = :long_memory, seed = 202, bulk = 14.105600606448993, tail = 35.44562970518291,
      rhat = 1.2025631594361263),
    ]),
    (name = "disagreeing", chains = 4, draws = 60, coordinates = [
     (kind = :shifted, seed = 301, bulk = 14.064648695427096, tail = 141.24748692924382,
      rhat = 1.2547519360255788),
     (kind = :shifted, seed = 302, bulk = 12.8430509904868, tail = 50.356942115094014,
      rhat = 1.2665917201466894),
    ]),
    (name = "ties", chains = 4, draws = 80, coordinates = [
     (kind = :tied, seed = 401, bulk = 340.023499694054, tail = 261.70902846967556,
      rhat = 1.0002175133718023),
     (kind = :tied, seed = 402, bulk = 254.1680908490164, tail = 250.34382450657483,
      rhat = 1.0053551333920823),
    ]),
    (name = "one chain", chains = 1, draws = 50, coordinates = [
     (kind = :drifting, seed = 501, bulk = 4.9110472361943005, tail = 31.57097154403099,
      rhat = 1.2041751182919265),
     (kind = :normal, seed = 502, bulk = 57.44993419997429, tail = 62.536699941280084,
      rhat = 0.9955491620705269),
    ]),
    (name = "shortest", chains = 3, draws = 8, coordinates = [
     (kind = :normal, seed = 601, bulk = NaN, tail = NaN,
      rhat = 1.1172067906500054),
     (kind = :normal, seed = 602, bulk = NaN, tail = NaN,
      rhat = 0.9792182192071965),
    ]),
    (name = "odd", chains = 5, draws = 9, coordinates = [
     (kind = :normal, seed = 701, bulk = NaN, tail = NaN,
      rhat = 1.0138543590263827),
    ]),
    (name = "constant", chains = 4, draws = 40, coordinates = [
     (kind = :constant, seed = 801, bulk = NaN, tail = NaN,
      rhat = NaN),
     (kind = :normal, seed = 802, bulk = 147.89112527560383, tail = 145.74913297905712,
      rhat = 1.022093351179716),
    ]),
    (name = "heavy tails", chains = 4, draws = 200, coordinates = [
     (kind = :heavy, seed = 901, bulk = 559.9264359848602, tail = 685.9186280035408,
      rhat = 1.0051036946866754),
     (kind = :heavy, seed = 902, bulk = 710.6522890630448, tail = 603.6862990408545,
      rhat = 1.0008451628765187),
    ]),
]
