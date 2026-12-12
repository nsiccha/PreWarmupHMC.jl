# The resumable entries compiled once, while this extension's package image is built.
#
# `online_entries` compiles about thirteen minutes of code in a fresh process, and nearly all of it is the same for every
# model: ReactiveKernelMethods' and ReactiveKernels' compilers running on this package's methods, and their native
# preparation. A process that has built one model's entries builds another model's in a fraction of that (a coupled
# cell with a centre feature, then the same without it, then eight schools: 779 s, then 212 s and 223 s). The workload
# builds the entries for small models, one for each chart family and centre form, and runs their start and one step,
# so a fit compiles only what is its own. It runs when the preference `precompile_workload` of PreWarmupHMC is true
# (src/PreWarmupHMC.jl); it is off by default, as it makes the image take about half an hour and 15 GB to build.

using PrecompileTools: @setup_workload, @compile_workload

# A hand-written hierarchical model of three effects with exact gradients, so the image needs no AD of a model:
# shared values m (the effects' prior location) and l (their prior log scale), effect j with the prior N(m, exp(2l))
# and one observation y[j] ~ N(effect, 1). `form` as in `Target`: 1 the coordinate is the effect, 0 it is
# (effect - m) / exp(l). `coupled` marks the cell coupled; `features` adds one centre feature, m^2.
function workload_target(; coupled::Bool, features::Bool, form = [1.0, 0.0, 1.0])
    y = [0.5, -0.3, 1.2]
    J = length(y)
    function density(g, x)
        m, l = x[1], x[2]
        fill!(g, 0.0)
        lp = -0.5 * (m^2 + l^2)
        g[1], g[2] = -m, -l
        for j in 1:J
            if form[j] == 1
                e = x[2+j]
                z = (e - m) * exp(-l)
                lp += -0.5 * z^2 - l
                g[2+j] += -z * exp(-l)
                g[1] += z * exp(-l); g[2] += z^2 - 1
                de, dm, dl = 1.0, 0.0, 0.0
            else
                z = x[2+j]
                e = m + exp(l) * z
                lp += -0.5 * z^2
                g[2+j] += -z
                de, dm, dl = exp(l), 1.0, exp(l) * z
            end
            r = y[j] - e
            lp += -0.5 * r^2
            g[2+j] += r * de; g[1] += r * dm; g[2] += r * dl
        end
        lp
    end
    prior(mu, ls, x) = (mu .= x[1]; ls .= x[2]; 0.0)
    pullback(out, x, cmu, cls, clambda) = (fill!(out, 0.0); out[1] = sum(cmu); out[2] = sum(cls); nothing)
    centres = features ?
        (; width = 1, values! = (out, x) -> (out .= x[1]^2; nothing),
           pullback! = (out, x, c) -> (fill!(out, 0.0); out[1] = 2 * x[1] * sum(c); nothing)) : nothing
    Target(["m", "l", "x[1]", "x[2]", "x[3]"], [3, 4, 5], form, density, prior, pullback;
           coupled = fill(coupled, J), centres)
end

# Build the entries for each chart family and centre form, then take the cold start and one step, as a fit does.
function precompile_workload()
    chains = 4
    for (coupled, features) in ((false, false), (true, false), (true, true))
        t = workload_target(; coupled, features)
        E = PreWarmupHMC.online_entries(t; chains)
        X0 = [0.1 * (i + 2k) / chains for i in 1:dimension(t), k in 1:chains]
        s = PreWarmupHMC.online_start(E, X0)
        PreWarmupHMC.online_step(E, collect(1:chains), s; stop = true)
        # each entry is compiled and prepared on its first use (0.1.20): also those a run from draws and the daily
        # update use, and `frame` compiled, as building the entries did before
        foreach(k -> getproperty(E, k), (:carried_prepared, :draws_prepared, :weigh_prepared, :result_prepared, :frame))
    end
    nothing
end

if PreWarmupHMC.PRECOMPILE_WORKLOAD
    @setup_workload begin
        @compile_workload precompile_workload()
    end
end
