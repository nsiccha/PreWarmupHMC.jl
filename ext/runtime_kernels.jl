# Kernels built while a program runs: for one model, one chart family or a number of chart levels. Every one is defined
# here, under a fresh name (`gensym(label)`), and the functions give that name: the body of another definition calls it
# by the name. What is defined this way is too new for the function that built it, so a host calls it, or what holds
# it, through `Base.invokelatest` (docstring of `online_rkppl_model`).

# `value`, such as another kernel, as a constant.
function define_constant(label::Symbol, value)
    name = gensym(label)
    Core.eval(@__MODULE__, :(const $name = $value))
    name
end

# A @traceable function: from its arguments and its body (the statements, or a quoted block of them), or from its whole
# definition.
define_traceable(definition::Expr) = Core.eval(@__MODULE__, :(ReactiveKernels.@traceable $definition))
define_traceable(label::Symbol, args, body::Expr) = define_traceable(label, args, body.args)
function define_traceable(label::Symbol, args, body)
    name = gensym(label)
    define_traceable(:(function $name($(args...))
        $(body...)
    end))
    name
end

# A @kernel of the arguments `args` with the statements `body`.
function define_kernel(label::Symbol, args, body)
    name = gensym(label)
    Core.eval(@__MODULE__, :(ReactiveKernels.@kernel $name($(args...)) = begin
        $(body...)
    end))
    name
end

# What a name stands for.
defined(name::Symbol) = getfield(@__MODULE__, name)

# Such a @kernel as a pure kernel of all its arguments that gives `want`.
closed_kernel(label::Symbol, args, body; want) =
    PureKernel(defined(define_kernel(label, args, body)); have = Tuple(args), want)

# The kernel `K`, whose result is a record with the fields `fields`, as a pure kernel of `have` that gives them as the
# outputs `want`. `before` are the statements that make `args`, what `K` is called with, from `have`.
function closed_call(label::Symbol, K, have, fields; want = Tuple(Symbol(:out_, f) for f in fields), before = (),
                     args = have)
    kernel = define_constant(Symbol(label, :_kernel), K)
    closed_kernel(label, have, Any[before..., :(res = $kernel($(args...))),
                                   (:($w = res.$f) for (w, f) in zip(want, fields))...]; want)
end
