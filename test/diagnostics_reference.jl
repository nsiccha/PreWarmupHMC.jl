# Reference values for ReactiveKernelMethods' ESS and R-hat: numpyro 0.22.0's `effective_sample_size` and
# `split_gelman_rubin` (with numpy 2.5.5 and scipy 1.18.1), recorded on 22 December 2026 in 64-bit arithmetic, on the draws
# `reference_draws` makes. For one coordinate `v` of `m` chains of `n` draws:
#
#   scores(v) = the standard normal quantiles of (r - 3/8) / (m n + 1/4), `r` the average ranks of all of `v`
#   bulk      = effective_sample_size(scores(v))
#   tail      = the smaller effective_sample_size of the indicators `v <= q05` and `v >= q95` (numpy's `quantile`)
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
# and numpyro's values. The second autocorrelated coordinate needs lags beyond 64, where the ESS changes to an FFT.
const DIAGNOSTICS_REFERENCE = [
    (name = "independent", chains = 4, draws = 100, coordinates = [
     (kind = :normal, seed = 101, bulk = 399.2868056085111, tail = 335.08985896555794,
      rhat = 1.0010078053753213),
     (kind = :normal, seed = 102, bulk = 405.4585106422835, tail = 368.0886645715735,
      rhat = 0.9972752101648824),
     (kind = :normal, seed = 103, bulk = 283.5822788548051, tail = 347.95460391516855,
      rhat = 1.0113796005659412),
    ]),
    (name = "autocorrelated", chains = 4, draws = 257, coordinates = [
     (kind = :short_memory, seed = 201, bulk = 263.08157881036624, tail = 614.8968575435122,
      rhat = 1.008057314070023),
     (kind = :long_memory, seed = 202, bulk = 18.084590262966262, tail = 36.39343092600998,
      rhat = 1.2025631594361263),
    ]),
    (name = "disagreeing", chains = 4, draws = 60, coordinates = [
     (kind = :shifted, seed = 301, bulk = 5.628993976140222, tail = 119.37313110206449,
      rhat = 1.2547519360255788),
     (kind = :shifted, seed = 302, bulk = 5.285988735463461, tail = 26.646171741930054,
      rhat = 1.2665917201466894),
    ]),
    (name = "ties", chains = 4, draws = 80, coordinates = [
     (kind = :tied, seed = 401, bulk = 328.43545798350084, tail = 257.89145457020516,
      rhat = 1.0002175133718023),
     (kind = :tied, seed = 402, bulk = 242.4106783707959, tail = 228.7165500708512,
      rhat = 1.0053551333920823),
    ]),
    (name = "one chain", chains = 1, draws = 50, coordinates = [
     (kind = :drifting, seed = 501, bulk = 17.364186030510144, tail = 31.665468918433337,
      rhat = 1.2041751182919265),
     (kind = :normal, seed = 502, bulk = 53.54467155804994, tail = 57.485322896281815,
      rhat = 0.9955491620705269),
    ]),
    (name = "shortest", chains = 3, draws = 8, coordinates = [
     (kind = :normal, seed = 601, bulk = 17.864137707451313, tail = 42.35294117647061,
      rhat = 1.1172067906500054),
     (kind = :normal, seed = 602, bulk = 24.763712069784194, tail = 34.2857142857143,
      rhat = 0.9792182192071965),
    ]),
    (name = "odd", chains = 5, draws = 9, coordinates = [
     (kind = :normal, seed = 701, bulk = 46.02278236520274, tail = 64.3457943925233,
      rhat = 1.0138543590263827),
    ]),
    (name = "constant", chains = 4, draws = 40, coordinates = [
     (kind = :constant, seed = 801, bulk = NaN, tail = NaN,
      rhat = NaN),
     (kind = :normal, seed = 802, bulk = 143.8679301955439, tail = 135.41551423343694,
      rhat = 1.022093351179716),
    ]),
    (name = "heavy tails", chains = 4, draws = 200, coordinates = [
     (kind = :heavy, seed = 901, bulk = 561.1281417102002, tail = 670.9031752634469,
      rhat = 1.0051036946866754),
     (kind = :heavy, seed = 902, bulk = 712.9555806098718, tail = 591.6750926971933,
      rhat = 1.0008451628765187),
    ]),
]
