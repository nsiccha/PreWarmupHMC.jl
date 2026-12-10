# A hand-written hierarchical model with exact gradients, for checking the arithmetic without a model compiler.
# Shared parameters: m, l (the effects' log prior scale), b and, with `noisy`, n (the log of a factor on the noise).
# Effect j has the prior N(m + c[j] b, exp(2 l)) and one observation y[j] ~ N(effect, (s[j] exp(n))^2). `form` says
# how the model's coordinates hold each effect: 1 as it is, 0 as (effect - prior location) / prior scale.
# Above `stuck_above` in m the model cannot be evaluated: its log density is -Inf and its gradient is not finite (a
# chain started there never moves). The default, Inf, is never above.
function toy_target(y, s, c, form; noisy = false, stuck_above = Inf)
    J = length(y)
    p = noisy ? 4 : 3
    effects = collect(p+1:p+J)
    names = vcat(noisy ? ["m", "l", "b", "n"] : ["m", "l", "b"], ["x[$j]" for j in 1:J])
    function density(g, x)
        x[1] > stuck_above && (fill!(g, NaN); return -Inf)
        m, l, b = x[1], x[2], x[3]
        n = noisy ? x[4] : 0.0
        fill!(g, 0.0)
        lp = -0.5 * (m^2 / 25 + l^2 / 4 + b^2 + n^2)
        g[1], g[2], g[3] = -m / 25, -l / 4, -b
        noisy && (g[4] = -n)
        for j in 1:J
            loc = m + c[j] * b
            if form[j] == 1
                e = x[p+j]
                z = (e - loc) * exp(-l)
                lp += -0.5 * z^2 - l
                g[p+j] += -z * exp(-l)                    # through the prior
                g[1] += z * exp(-l); g[3] += z * exp(-l) * c[j]; g[2] += z^2 - 1
                de = 1.0; dm = 0.0; dl = 0.0; db = 0.0     # how the effect moves with the coordinates
            else
                z = x[p+j]
                e = loc + exp(l) * z
                lp += -0.5 * z^2
                g[p+j] += -z
                de = exp(l); dm = 1.0; dl = exp(l) * z; db = c[j]
            end
            sd = s[j] * exp(n)
            r = (y[j] - e) / sd^2
            lp += -0.5 * (y[j] - e)^2 / sd^2 - n
            g[p+j] += r * de; g[1] += r * dm; g[2] += r * dl; g[3] += r * db
            noisy && (g[4] += (y[j] - e)^2 / sd^2 - 1)
        end
        lp
    end
    prior(mu, ls, x) = (mu .= x[1] .+ c .* x[3]; ls .= x[2]; noisy ? x[4] : 0.0)
    function pullback(out, x, cmu, cls, clambda)
        fill!(out, 0.0)
        out[1] = sum(cmu); out[2] = sum(cls); out[3] = dot(c, cmu)
        noisy && (out[4] = clambda)
        nothing
    end
    Target(names, effects, form, density, prior, pullback)
end

# Central differences of a scalar function.
function numerical_gradient(f, x; h = 1e-6)
    map(eachindex(x)) do i
        up, down = copy(x), copy(x)
        up[i] += h; down[i] -= h
        (f(up) - f(down)) / (2h)
    end
end

# The same model as a ReactiveKernelsPPL program (centered), with made-up data.
const TOY_PROGRAM = @rkppl begin
    m ~ Normal(0, 5)
    s ~ HalfCauchy(5)
    x[axes(y, 1)] .~ Normal.(m, s)
    y .~ Normal.(x, noise)
    x_ls = log(s)
end
const TOY_Y = [2.0, -1.0, 0.5, 3.0, 1.5, -0.5]
const TOY_NOISE = [1.0, 2.0, 0.5, 1.5, 1.0, 3.0]
function toy_model()
    binding = TOY_PROGRAM(; noise = TOY_NOISE) | (; y = TOY_Y)
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    plan, build_kernel(plan)
end

# The same with a noise scale that is a parameter, named for the method by its logarithm.
const TOY_NOISY_PROGRAM = @rkppl begin
    m ~ Normal(0, 5)
    s ~ HalfCauchy(5)
    sigma ~ HalfNormal(2)
    x[axes(y, 1)] .~ Normal.(m, s)
    y .~ Normal.(x, sigma)
    x_ls = log(s)
    sigma_ls = log(sigma)
end
function toy_noisy_model()
    binding = TOY_NOISY_PROGRAM() | (; y = TOY_Y)
    plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding : bind_data(binding)
    plan, build_kernel(plan)
end

# Starting points for a model: the shared parameters spread over (-2, 2), every effect at its prior mean.
function toy_starts(t, n)
    d, J = length(t.names), length(t.effects)
    x0 = zeros(d, n)
    mu, ls = zeros(J), zeros(J)
    for i in 1:n
        x0[t.shared, i] .= [-2 + 4 * mod(0.37i + 0.23k, 1) for k in eachindex(t.shared)]
        t.prior(mu, ls, x0[:, i])
        x0[t.effects, i] .= t.form .* mu
    end
    x0
end
