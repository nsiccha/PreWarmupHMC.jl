# How the benches compile emitted C++ that calls Eigen: the refits' eigenproblems, QR factorizations and least squares.
import Eigen_jll
const EIGEN = joinpath(Eigen_jll.artifact_dir, "include", "eigen3")

# A wasm32 module that calls Eigen, without a WASI host. Eigen's assertions and libc++abi's `operator new` print to
# standard error, so a module with either imports WASI functions. ReactiveKernels' export.py leaves the assertions out and
# links an `operator new` that traps where no memory is left; these are the same two steps for the benches that call
# clang themselves: the flags of every C++ file, and the object to link before libc++abi.
const EIGEN_WASM_FLAGS = ["-isystem", EIGEN, "-DEIGEN_NO_DEBUG"]
function eigen_wasm_new(dir, clangxx, target)
    source, object = joinpath(dir, "operator_new.cpp"), joinpath(dir, "operator_new.o")
    write(source, """
        extern "C" void *malloc(decltype(sizeof 0) size);
        __attribute__((weak)) void *operator new(decltype(sizeof 0) size) {
          if (void *p = malloc(size ? size : 1))
            return p;
          __builtin_trap();
        }
        """)
    run(`$clangxx $target -std=c++17 -fno-exceptions -c $source -o $object`)
    object
end
