# Kernels built while a program runs: for one model, one chart family or a number of chart levels. Every one is made
# here, as a value: nothing is evaluated and no method or global is defined, so the function that builds a model can also
# run it (Julia's world age: a method defined while a function runs is too new for that function to call).

# A value for the bodies of other definitions, which hold it where they would hold a name: `:(y = $kernel(x))`. `label`
# is what it is called in them. ReactiveKernels names a function (`runtime_function`) by its type in the JAX and C++
# source it emits, not by the label.
struct RuntimeValue
    label::Symbol
    value::Any
end

# `body` with a name for every `RuntimeValue` in it, and what these names stand for. The names depend on the body alone,
# so building a model again gives the same source, which is compiled once. They hold `##`, as no name a body writes.
function named_values(body)
    names = IdDict{Any,Symbol}()
    labels = Symbol[]
    values = Pair{Symbol,Any}[]
    name!(x) = x
    name!(x::Expr) = Expr(x.head, map(name!, x.args)...)
    name!(x::RuntimeValue) = get!(names, x.value) do
        n = count(v -> v === x.label, labels) + 1
        push!(labels, x.label)
        name = Symbol("##", x.label, n == 1 ? "" : "_$n")
        push!(values, name => x.value)
        name
    end
    named = name!(body)
    named, (; values...)
end

# A function as a body calls it: by its name if it is one of this module's, else as a value.
function called(f::Function)
    name = nameof(f)
    isdefined(@__MODULE__, name) && getfield(@__MODULE__, name) === f ? name : RuntimeValue(:helper, f)
end

# A function that is part of the graphs calling it, as a @traceable one is: from its arguments and its body (the
# statements, or a quoted block of them).
runtime_function(label::Symbol, args, body::Expr) = runtime_function(label, args, body.args)
function runtime_function(label::Symbol, args, body)
    block, bindings = named_values(Expr(:block, body...))
    RuntimeValue(label, ReactiveKernels.compile_helper(Expr(:function, Expr(:call, label, args...), block);
                                                       mod = @__MODULE__, bindings))
end

# Such functions from their whole definitions, each of which calls the ones before it, and what `scope` holds, by name:
# `scope` with them.
function runtime_functions(definitions, scope::NamedTuple)
    for definition in definitions
        name = definition.args[1].args[1]
        fn = ReactiveKernels.compile_helper(definition; mod = @__MODULE__, bindings = scope)
        scope = merge(scope, NamedTuple{(name,)}((fn,)))
    end
    scope
end

# A @kernel of the arguments `args` with the statements `body`.
function runtime_kernel(label::Symbol, args, body)
    block, bindings = named_values(Expr(:block, body...))
    RuntimeValue(label, ReactiveKernels.KernelSpec(Expr(:(=), Expr(:call, label, args...), block);
                                                   mod = @__MODULE__, bindings))
end

# Such a @kernel as a pure kernel of all its arguments that gives `want`.
closed_kernel(label::Symbol, args, body; want) =
    PureKernel(runtime_kernel(label, args, body).value; have = Tuple(args), want)

# The kernel `K`, whose result is a record with the fields `fields`, as a pure kernel of `have` that gives them as the
# outputs `want`. `before` are the statements that make `args`, what `K` is called with, from `have`.
function closed_call(label::Symbol, K, have, fields; want = Tuple(Symbol(:out_, f) for f in fields), before = (),
                     args = have)
    kernel = RuntimeValue(Symbol(label, :_kernel), K)
    closed_kernel(label, have, Any[before..., :(res = $kernel($(args...))),
                                   (:($w = res.$f) for (w, f) in zip(want, fields))...]; want)
end
