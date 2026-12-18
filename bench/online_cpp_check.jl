# The warm-up's pieces (ext/online_methods.jl) emitted as portable C++, compiled, and called beside the same closed
# method run natively.
#
#     online_cpp_check(; seed, compiler) -> Dict(method => largest relative difference per output)
#
# The methods: the segment's bookkeeping, the charted step sizes, the end of learning, the pooled round and dual averaging of
# the step size, and the frame and the refit on a
# small hierarchical model written as ReactiveKernels graphs (C++ cannot call a Julia or JAX model). The model: x =
# [mu, log tau, theta_1..J], mu ~ N(0, 5), log tau ~ N(0, 1), theta_j ~ N(mu, tau), and the count j observed with the
# Poisson log rate theta_j (so no chart fits exactly); its cells give every theta_j the location mu and the log scale
# log tau, with no noise term.
#
# Every C++ call goes through ReactiveKernels' record ABI: the inputs and outputs are C records (a pointer with a length,
# or rows and columns, an integer, a float or a bool), laid out by C's rules from the header the emission writes. The
# C++ is built without floating-point contraction.
using Libdl, LinearAlgebra, Random
using PreWarmupHMC, ReactiveKernels, ReactiveKernelMethods
using PreWarmupHMC: online_chart_steps
using ReactiveKernels: @traceable
using ReactiveKernelMethods: @kernel, PureKernel

# ------------------------------------------------------------------------------------------------- the model as graphs
@traceable function toyc_vg(x)
    n = length(x)
    m = x[1]
    tl = x[2]
    tau2 = exp(2 * tl)
    lp = -0.5 * m^2 / 25 - 0.5 * tl^2
    g = zeros(n)
    g1 = -m / 25
    g2 = -tl
    for i in 3:n
        z = x[i] - m
        y = i - 2.0
        lp = lp - 0.5 * z^2 / tau2 - tl + y * x[i] - exp(x[i])
        g[i] = -z / tau2 + y - exp(x[i])
        g1 = g1 + z / tau2
        g2 = g2 + z^2 / tau2 - 1
    end
    g[1] = g1
    g[2] = g2
    (lp, g)
end
@traceable function toyc_prior_f(q)
    n = length(q)
    mu = zeros(n - 2)
    ls = zeros(n - 2)
    for j in 1:n-2
        mu[j] = q[1]
        ls[j] = q[2]
    end
    (mu, ls)
end
@traceable function toyc_pull(q, cmu, cls)
    out = zeros(length(q))
    for j in 1:length(cmu)
        out[1] = out[1] + cmu[j]
        out[2] = out[2] + cls[j]
    end
    out
end
@traceable function toyc_prior_rows_f(X)
    N = size(X, 1)
    J = size(X, 2) - 2
    MU = zeros(N, J)
    LS = zeros(N, J)
    for b in 1:N
        for j in 1:J
            MU[b, j] = X[b, 1]
            LS[b, j] = X[b, 2]
        end
    end
    (MU, LS, zeros(N))
end
@traceable function toyc_pull_rows(X, CMU, CLS)
    N = size(X, 1)
    OUT = zeros(N, size(X, 2))
    for b in 1:N
        for j in 1:size(CMU, 2)
            OUT[b, 1] = OUT[b, 1] + CMU[b, j]
            OUT[b, 2] = OUT[b, 2] + CLS[b, j]
        end
    end
    OUT
end
@kernel toyc_density(x, data) = begin
    res = toyc_vg(x)
    lp = res[1]
    gx = res[2]
end
@kernel toyc_prior(q, data) = begin
    pr = toyc_prior_f(q)
    mu = pr[1]
    ls = pr[2]
    lambda = 0.0
end
@kernel toyc_pullback(q, cmu, cls, clambda, data) = begin
    out = toyc_pull(q, cmu, cls)
end
@kernel toyc_prior_rows(X, data) = begin
    pr = toyc_prior_rows_f(X)
    MU = pr[1]
    LS = pr[2]
    LAMBDA = pr[3]
end
@kernel toyc_pullback_rows(X, CMU, CLS, CL, data) = begin
    OUT = toyc_pull_rows(X, CMU, CLS)
end

const TOYC_BINDINGS = (;
    density = PureKernel(toyc_density; have = (:x, :data), want = (:lp, :gx)),
    prior = PureKernel(toyc_prior; have = (:q, :data), want = (:mu, :ls, :lambda)),
    pullback = PureKernel(toyc_pullback; have = (:q, :cmu, :cls, :clambda, :data), want = :out),
    prior_rows = PureKernel(toyc_prior_rows; have = (:X, :data), want = (:MU, :LS, :LAMBDA)),
    pullback_rows = PureKernel(toyc_pullback_rows; have = (:X, :CMU, :CLS, :CL, :data), want = :OUT))

# The same model as the plain Julia's `Target` takes it, for building the methods (their bindings are replaced by the
# graphs above when emitted or run closed).
function toyc_target(J)
    density(g, x) = (r = toyc_vg(x); g .= r[2]; r[1])
    prior(mu, ls, q) = (mu .= q[1]; ls .= q[2]; 0.0)
    pullback(out, q, cmu, cls, clambda) = (fill!(out, 0.0); out[1] = sum(cmu); out[2] = sum(cls); nothing)
    PreWarmupHMC.Target(["mu"; "log_tau"; ["theta[$j]" for j in 1:J]], collect(3:J+2), ones(J), density, prior, pullback)
end

# ------------------------------------------------------------------------------------------------ the record ABI
# struct name => [(C type, field name)], from the header between `RK_CPP_C_HEADER` and `*/`
function abi_structs(source)
    header = split(split(source, "/* RK_CPP_C_HEADER")[2], "*/")[1]
    structs = Dict{String,Vector{Tuple{String,String}}}()
    for m in eachmatch(r"typedef struct (\w+) \{\n(.*?)\n\} \1;"s, header)
        structs[m[1]] = [let parts = split(strip(line))
                             (join(parts[1:end-1], " "), rstrip(parts[end], ';'))
                         end for line in split(m[2], '\n')]
    end
    structs
end

element(ctype) = occursin("double", ctype) ? Float64 : occursin("bool", ctype) ? Bool : occursin("uint8_t", ctype) ? UInt8 : Int64

is_array_struct(fields) =
    last.(fields) in (["data", "length"], ["data", "rows", "cols"], ["data", "capacity", "length"],
                      ["data", "capacity", "rows", "cols"])

function abi_type_size_align(structs, ctype)
    if haskey(structs, ctype)
        _, total, align = abi_layout(structs, structs[ctype])
        return total, align
    end
    (occursin("bool", ctype) || occursin("uint8_t", ctype)) ? (1, 1) : (8, 8)
end

# C's layout of a record with these fields: each at the next multiple of its alignment (a `bool` or `uint8_t` takes one
# byte, a nested struct aligns to its largest member's alignment, and every pointer/double/int64 aligns to eight), the
# whole rounded up to the struct's alignment. Returns the fields' byte offsets, the record's size, and its alignment.
function abi_layout(structs, fields)
    offsets, at, max_align = Int[], 0, 1
    for (ctype, _) in fields
        size, align = abi_type_size_align(structs, ctype)
        max_align = max(max_align, align)
        at = cld(at, align) * align
        push!(offsets, at)
        at += size
    end
    offsets, cld(at, max_align) * max_align, max_align
end
put!(buf, at, x::UInt64) = (buf[at+1:at+8] .= reinterpret(UInt8, [x]); buf)
put!(buf, at, x::Float64) = put!(buf, at, reinterpret(UInt64, x))
put!(buf, at, x::Integer) = put!(buf, at, reinterpret(UInt64, Int64(x)))
put!(buf, at, x::Bool) = (buf[at+1] = UInt8(x); buf)
put!(buf, at, x::UInt8) = (buf[at+1] = x; buf)
word(buf, at) = reinterpret(UInt64, buf[at+1:at+8])[1]

function abi_pack_value!(buf, at, keep, structs, ctype, v)
    if haskey(structs, ctype)
        fields = structs[ctype]
        names = last.(fields)
        if fields == [("uint8_t", "reserved")]
            put!(buf, at, UInt8(0))
        elseif is_array_struct(fields)
            a = Array{element(first(fields)[1])}(v)
            push!(keep, a)
            put!(buf, at, UInt64(UInt(pointer(a))))
            names == ["data", "length"] ? put!(buf, at + 8, length(a)) :
            names == ["data", "rows", "cols"] ? (put!(buf, at + 8, size(a, 1)); put!(buf, at + 16, size(a, 2))) :
            error("input struct $ctype: $names")
        else
            offsets, _, _ = abi_layout(structs, fields)
            for ((fctype, ffield), foff) in zip(fields, offsets)
                fv = v[Symbol(chopprefix(ffield, "rk_"))]
                abi_pack_value!(buf, at + foff, keep, structs, fctype, fv)
            end
        end
    else
        put!(buf, at, element(ctype)(v))
    end
    buf
end

# Calls the compiled `transition` with `inputs` (a NamedTuple by name); `sizes` gives every array output's size. The
# result record's fields are the outputs' names with the `rk_` prefix (since ReactiveKernelMethods 0.1.40 also for a
# free update's `SamplerTransition`).
function abi_call(f, structs, inputs::NamedTuple, sizes::NamedTuple)
    r = abi_try(f, structs, inputs, sizes)
    r.status == 0 || error("the C++ transition returned status $(r.status)")
    r.out
end

# As `abi_call`, but returns the status with the outputs (`nothing` unless it is 0) and whether the call left the
# output record and every output buffer as they were (a refusal must: RK's portable runtime writes nothing then).
function abi_try(f, structs, inputs::NamedTuple, sizes::NamedTuple)
    keep = Any[]
    fields = structs["transition_inputs"]
    offsets, total, _ = abi_layout(structs, fields)
    inbuf = zeros(UInt8, total)
    for ((ctype, field), at) in zip(fields, offsets)
        v = inputs[Symbol(chopprefix(field, "rk_"))]
        abi_pack_value!(inbuf, at, keep, structs, ctype, v)
    end
    result = structs["transition_outputs"]
    length(result) == 1 && result[1][2] == "rk_result" || error("outputs: $result")
    fields = structs[result[1][1]]
    offsets, total, _ = abi_layout(structs, fields)
    outbuf, buffers = zeros(UInt8, total), Dict{Symbol,Any}()
    for ((ctype, field), at) in zip(fields, offsets)
        name = Symbol(chopprefix(field, "rk_"))
        haskey(structs, ctype) || continue
        names = last.(structs[ctype])
        a = zeros(element(first(structs[ctype])[1]), sizes[name]...)
        buffers[name] = a
        put!(outbuf, at, UInt64(UInt(pointer(a))))
        put!(outbuf, at + 8, length(a))
        names in (["data", "capacity", "length"], ["data", "capacity", "rows", "cols"]) || error("output $field: $names")
    end
    before = copy(outbuf)
    status = GC.@preserve keep buffers inbuf outbuf ccall(f, Cint, (Ptr{UInt8}, Ptr{UInt8}), inbuf, outbuf)
    untouched = outbuf == before && all(a -> all(iszero, a), values(buffers))
    status == 0 || return (; status, out = nothing, untouched)
    out = Dict{Symbol,Any}()
    for ((ctype, field), at) in zip(fields, offsets)
        name = Symbol(chopprefix(field, "rk_"))
        if haskey(structs, ctype)
            names = last.(structs[ctype])
            a = buffers[name]
            if names[end] == "length"
                n = Int(word(outbuf, at + 16))
                n == length(a) || error("output $field: length $n, expected $(length(a))")
            else
                rows, cols = Int(word(outbuf, at + 16)), Int(word(outbuf, at + 24))
                (rows, cols) == size(a) || error("output $field: $rows x $cols, expected $(size(a))")
            end
            out[name] = a
        else
            T = element(ctype)
            out[name] = T === Bool ? outbuf[at+1] != 0 : reinterpret(T, word(outbuf, at))
        end
    end
    (; status, out, untouched)
end

# The refit's matrix-vector products are compiled as ReactiveKernels' plain loops (`RK_CPP_MATVEC_LOOP`, the C target's
# default), so the check needs no Eigen headers; without the macro the portable source includes Eigen/Core.
function with_compiled(f, source; compiler = something(Sys.which("clang++-21"), Sys.which("c++")))
    mktempdir() do dir
        file, lib = joinpath(dir, "method.cpp"), joinpath(dir, "method." * Libdl.dlext)
        write(file, source)
        run(`$compiler -std=c++17 -DRK_CPP_MATVEC_LOOP -shared -fPIC -O1 -ffp-contract=off $file -o $lib`)
        handle = Libdl.dlopen(lib)
        try
            f(Libdl.dlsym(handle, :transition))
        finally
            Libdl.dlclose(handle)
        end
    end
end

relative(a, b) = (a = Float64.(collect(a)); b = Float64.(collect(b));
                  maximum(ifelse.(isequal.(a, b), 0.0, abs.(a .- b) ./ max.(abs.(a), abs.(b), 1.0)); init = 0.0))

# One method: its C++ at every input of `cases` beside the same closed method run natively, and beside `plain(inputs)`
# (the plain Julia's outputs of the same names, where given).
function check_method(s, cases; bindings = NamedTuple(), plain = nothing)
    source = string(ReactiveKernelMethods.cpp_source(s; bindings))
    structs = abi_structs(source)
    order = Tuple(Symbol(chopprefix(f, "rk_")) for (_, f) in structs["transition_inputs"])
    native = prepare(ReactiveKernelMethods.resolved_kernel(s; bindings); want = :result)
    worst, beside_plain, scale = Dict{Symbol,Float64}(), Dict{Symbol,Float64}(), Dict{Symbol,Float64}()
    with_compiled(source) do f
        for inputs in cases
            want = native((inputs[k] for k in order)...)
            want = want isa NamedTuple ? want : NamedTuple{Tuple(Symbol(chopprefix(f, "rk_")) for (_, f) in
                                                                  structs[structs["transition_outputs"][1][1]])}(want)
            sizes = map(v -> v isa AbstractArray ? size(v) : (), want)
            got = abi_call(f, structs, inputs, sizes)
            for (k, v) in pairs(want)
                worst[k] = max(get(worst, k, 0.0), relative(got[k], v))
                scale[k] = max(get(scale, k, 0.0), maximum(abs, Float64.(collect(v)); init = 0.0))
            end
            if plain !== nothing
                for (k, v) in pairs(plain(inputs))
                    beside_plain[k] = max(get(beside_plain, k, 0.0), relative(got[k], v))
                end
            end
        end
    end
    (; lines = count(==('\n'), source), worst, beside_plain, scale)
end

# The update called by both learning barriers, including a chain about to search again.
@kernel toyc_chart_steps(log_step, acceptance, again, target, gain, growth, own_gain, floor_log_step) = begin
    seed = max.(log_step .+ gain .* (acceptance .- target), floor_log_step)
    next_log_step = online_chart_steps(log_step, seed, again, acceptance, target, growth, own_gain, floor_log_step)
end

function online_cpp_check(; seed = 1, J = 5, rows = 40, chains = 6, window = 30)
    rng = Xoshiro(seed)
    t = toyc_target(J)
    p, d = 2, J + 2
    m = PreWarmupHMC.online_methods(t; rows)
    steps = PreWarmupHMC.online_step_methods(d, chains, window)
    some_chart() = (; cd = randn(rng, J), cbeta = randn(rng, J, p), crho = randn(rng, J), cm = randn(rng, p),
                     cL = Matrix(1.0I, p, p) .+ 0.2 .* Matrix(LowerTriangular(randn(rng, p, p))))
    fixed = (; effects = collect(3:d), shared = [1, 2], form = ones(J))
    frame_cases = [(; r = randn(rng, d), some_chart()..., fixed..., data = NamedTuple()) for _ in 1:20]
    refit_cases = map(1:5) do _
        X = randn(rng, rows, d)
        GX = reduce(vcat, (transpose(toyc_vg(X[b, :])[2]) for b in 1:rows))
        w = rand(rng, rows)
        w[rand(rng, 1:rows, 4)] .= 0
        c = some_chart()
        (; X, GX, w, od = c.cd, obeta = c.cbeta, orho = c.crho, om = c.cm, oL = c.cL, fixed...,
         grid = collect(PreWarmupHMC.ONLINE_GRID), levels = 4, lambda_bam = PreWarmupHMC.FULL_STEP,
         data = NamedTuple())
    end
    settings = PreWarmupHMC.OnlineSettings()
    segment_cases = map(1:12) do k
        lp_now = k % 3 == 0 ? fill(-3.0, chains) : -50 .* rand(rng, chains)       # every third: every chain has arrived
        lp_now[1] = k % 4 == 0 ? -1e4 : lp_now[1]
        (; lp_now, acceptance = rand(rng, chains), log_step = randn(rng, chains),
         S = Float64.(1:window), LP = -50 .* rand(rng, window), now = 40.0, in_since = k % 2 == 0 ? 15.0 : -1.0,
         evidence = k % 5 != 0, keep = settings.keep, forget = settings.forget, band = PreWarmupHMC.arrival_band(d),
         bulk_band = settings.bulk * sqrt(d / 2), target = PreWarmupHMC.ONLINE_TARGET, gain = PreWarmupHMC.ONLINE_GAIN,
         floor_log_step = log(1e-290), learn_bulk = isodd(k))                  # the bulk's edge or the arrival edge
    end
    F = settings.flat_segments
    ending_cases = map(1:16) do k
        losses = Float64(rand(rng, (0, 3, 8, 12, 20)))
        since = rand(rng) < 0.3 ? -1.0 : 5.0 * rand(rng, 1:10)
        (; transitions = 100.0, most = k % 4 != 0, was_most = k % 5 != 0, n_in = Float64(rand(rng, 0:4)),
         held = Float64(rand(rng, 0:4)), held_since = rand(rng, (10.0, 50.0, 95.0)), taken = k % 3 != 0, loss = k % 7 == 0 ? NaN : rand(rng),
         in_since = rand(rng, (-1.0, 5.0, 40.0)), ring = rand(rng, F), losses, mark = rand(rng), since,
         last_move = rand(rng, (-1.0, 45.0)), flat_segments = Float64(F), flat_tol = settings.flat_tol)
    end
    pooled_inputs(P, ended, acceptance, step; arrived = ones(length(ended)), member = ones(length(ended))) =
        (; ended, acceptance, step, P.count, P.metric_since, P.step_count, P.step_weight, P.inverse_step, P.log_step,
         P.step_lag, P.step_since, own_reports = copy(P.own_reports), own_steps = copy(P.own_steps),
         own_metric_since = Float64.(P.own_metric_since), own_step_since = Float64.(P.own_step_since),
         own_start = Float64.(P.own_start), completed = Float64.(P.completed), own_step = copy(P.own_step),
         P.anchor, P.pool_settled, warming = Float64.(P.warming), arrived, member, own_gain = PreWarmupHMC.POOLED_OWN_GAIN,
         tolerance = settings.tolerance,
         target = PreWarmupHMC.ONLINE_TARGET, growth = PreWarmupHMC.POOLED_STEP_GROWTH)
    pooled_cases = map(1:16) do k
        P = PreWarmupHMC.PooledStep(randn(rng, chains))
        if k % 4 == 1 || k % 4 == 2
            start = k % 4 == 1 ? [0.003; fill(0.3, chains - 1)] : fill(0.3, chains)
            P = PreWarmupHMC.PooledStep(log.(start))
            for _ in 1:2
                PreWarmupHMC.pooled_round!(P, fill(true, chains), fill(0.8, chains), start)
            end
        end
        for _ in 1:rand(rng, 0:6)                                          # a state some rounds in
            PreWarmupHMC.pooled_round!(P, rand(rng, chains) .< 0.5, rand(rng, chains), exp.(randn(rng, chains)))
        end
        pooled_inputs(P, Float64.(rand(rng, chains) .< (k % 4 == 0 ? 0.0 : 0.5)), min.(1.2 .* rand(rng, chains), 1.0),
                      exp.(randn(rng, chains)); arrived = Float64.(rand(rng, chains) .< 0.8))   # some not in the bulk
    end
    # Two chains stuck at a non-finite log density: at learning's floor step size their
    # own 1 / step^2 is infinite and every trajectory of theirs is rejected; the others settle, 0 to 3 rounds in.
    stuck_acceptance, stuck_step = [0.0; 0.0; fill(0.8, chains - 2)], [0.0; 0.0; fill(0.3, chains - 2)]
    stuck_cases = map(0:3) do rounds
        P = PreWarmupHMC.PooledStep(log.([fill(1e-290, 2); fill(0.3, chains - 2)]))
        foreach(_ -> PreWarmupHMC.pooled_round!(P, fill(true, chains), stuck_acceptance, stuck_step), 1:rounds)
        pooled_inputs(P, ones(chains), stuck_acceptance, stuck_step)
    end
    # One chain outside the chart the others sample in (`member` 0): it adapts its own step size, gives the pool nothing
    # and does not end its warm-up, 0 to 5 rounds in. Its own step size would let it end with the others if it were a
    # member. Nothing is drawn from `rng`, so the other cases stay as they were.
    outside_member = [trues(chains - 1); false]
    outside_acceptance, outside_step = [fill(0.8, chains - 1); 0.1], [fill(0.3, chains - 1); 3.0]
    outside_cases = map(0:5) do rounds
        P = PreWarmupHMC.PooledStep(log.(outside_step); member = outside_member)
        foreach(_ -> PreWarmupHMC.pooled_round!(P, trues(chains), outside_acceptance, outside_step; member = outside_member),
                1:rounds)
        pooled_inputs(P, ones(chains), outside_acceptance, outside_step; member = Float64.(outside_member))
    end
    pooled_cases = vcat(pooled_cases, stuck_cases, outside_cases)
    dual_cases = map(0:9) do iteration
        (; center = randn(rng, chains), iteration, error_sum = randn(rng, chains), log_average = randn(rng, chains),
         acceptance = rand(rng, chains), target = PreWarmupHMC.ONLINE_TARGET, lowest = log(floatmin(Float64)) + 1,
         highest = log(floatmax(Float64)) - 1)
    end
    chart_of(c) = PreWarmupHMC.Chart(c.cd, c.cbeta, c.crho, c.cm, c.cL)
    function plain_frame(c)
        g = zeros(d)
        f, x, lp, gx = PreWarmupHMC.frame_density!(g, t, chart_of(c), c.r)
        (; f, g, x, lp, gx)
    end
    function plain_refit(c)
        new, info = PreWarmupHMC.refit_chart(t, c.X, c.GX, c.w, PreWarmupHMC.Chart(c.od, c.obeta, c.orho, c.om, c.oL))
        (; nd = new.d, nbeta = new.beta, nrho = new.rho, nm = new.m, nL = new.L, effect_loss = info.effect_loss,
         pop_loss = info.pop_loss, effects_kept = info.effects_kept, gaussian_kept = info.gaussian_kept)
    end
    function plain_segment(c)
        edge = PreWarmupHMC.arrival_edge(c.lp_now, d)
        E = PreWarmupHMC.OnlineEnd()
        E.in_since = c.in_since >= 0 ? Int(c.in_since) : nothing
        E.most = E.in_since !== nothing
        inside, most = PreWarmupHMC.in_bulk(c.lp_now, d, settings.bulk)
        learn_from = c.evidence ? PreWarmupHMC.learn_from(E, Int(c.now), most) : 0
        (; edge, arrived = c.lp_now .>= edge, inside, most, learn_from,
         next_log_step = PreWarmupHMC.gain_step.(c.log_step, c.acceptance))
    end
    function plain_pooled(c)
        P = PreWarmupHMC.PooledStep(c.tolerance, c.target, c.count, c.metric_since, c.step_count, c.step_weight,
                                    c.inverse_step, c.log_step, c.step_lag, c.step_since, copy(c.own_reports),
                                    copy(c.own_steps), round.(Int, c.own_metric_since), round.(Int, c.own_step_since),
                                    round.(Int, c.own_start), round.(Int, c.completed), NaN, NaN,
                                    copy(c.own_step), c.anchor, c.pool_settled, collect(Bool, c.warming))
        settled = PreWarmupHMC.pooled_round!(P, c.ended .> 0.5, c.acceptance, c.step; arrived = c.arrived .> 0.5,
                                             member = c.member .> 0.5)
        (; next_count = P.count, next_step_count = P.step_count, next_step_weight = P.step_weight,
         next_inverse_step = P.inverse_step, next_log_step = P.log_step, next_step_since = P.step_since,
         next_own_reports = P.own_reports, next_own_steps = P.own_steps,
         next_own_metric_since = Float64.(P.own_metric_since), next_own_step_since = Float64.(P.own_step_since),
         next_own_start = Float64.(P.own_start),
         next_completed = Float64.(P.completed), next_own_step = P.own_step, next_anchor = P.anchor,
         next_pool_settled = P.pool_settled, next_warming = Float64.(P.warming), change = P.change, settled)
    end
    chart_cases = [(; log_step = log.([0.05, 0.15, 0.3, 0.1, 1e-290]), acceptance = [0.998, 0.0, target, 1.0, 0.0],
                    again = [false, false, false, true, false], target, gain = PreWarmupHMC.ONLINE_GAIN,
                    growth = PreWarmupHMC.POOLED_STEP_GROWTH, own_gain = PreWarmupHMC.POOLED_OWN_GAIN,
                    floor_log_step = log(1e-290)) for target in (0.8, 0.95)]
    ext = Base.get_extension(PreWarmupHMC, :PreWarmupHMCReactiveKernelMethodsExt)
    chart_steps = ReactiveKernelMethods.compile_state_transition(toyc_chart_steps, ext.online_evaluate!,
        first(chart_cases); hints = (; next_log_step = first(chart_cases).log_step), outputs = (:seed, :next_log_step))
    function plain_chart_steps(c)
        initial = PreWarmupHMC.gain_step.(c.log_step, c.acceptance, c.target)
        (; seed = initial, next_log_step = online_chart_steps(c.log_step, initial, c.again, c.acceptance, c.target,
                                                              c.growth, c.own_gain, c.floor_log_step))
    end
    Dict("segment" => check_method(steps.segment, segment_cases; plain = plain_segment),
         "chart_steps" => check_method(chart_steps, chart_cases; plain = plain_chart_steps),
         "ending" => check_method(steps.ending, ending_cases),
         "pooled" => check_method(steps.pooled, pooled_cases; plain = plain_pooled),
         "dual" => check_method(steps.dual, dual_cases),
         "frame" => check_method(m.frame, frame_cases; bindings = TOYC_BINDINGS, plain = plain_frame),
         "refit" => check_method(m.refit, refit_cases; bindings = TOYC_BINDINGS, plain = plain_refit))
end
