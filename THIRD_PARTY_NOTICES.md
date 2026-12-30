# Third-party notices

PreWarmupHMC is licensed under the MIT licence ([LICENSE](LICENSE)). Some of its routines follow another project's
code step by step, so that the results agree with that project's to rounding. Those projects, what follows them, and
their licences (full texts in [licenses/](licenses)):

| Project | What follows it | Where | Licence |
| --- | --- | --- | --- |
| [LineSearches.jl](https://github.com/JuliaNLSolvers/LineSearches.jl) 7.8 | the strong Wolfe line search (`StrongWolfe`) and its cubic interpolation, written out in the ReactiveKernelMethods method of one lane's step | `ext/PreWarmupHMCReactiveKernelMethodsExt.jl` | MIT ([licenses/LineSearches.jl.md](licenses/LineSearches.jl.md)) |
| [SciPy](https://github.com/scipy/scipy) 1.18 | L-BFGS-B without bounds as `minimize(method="L-BFGS-B")` drives it, with its Moré–Thuente line search (`lnsrlb`, `dcsrch`, `dcstep`); isotonic regression by pool adjacent violators (`isotonic_regression`, `_pava/pava_pybind.cpp`) | `ext/first_stage.jl` | BSD 3-Clause ([licenses/SciPy.txt](licenses/SciPy.txt); SciPy's `LICENSES_bundled.txt` lists L-BFGS-B under BSD-3-Clause) |
| [BlackJAX](https://github.com/blackjax-devs/blackjax) 1.7 | Pathfinder's diagonal recursion of the L-BFGS memory and the factors of its inverse Hessian (`lbfgs_recover_alpha`, `lbfgs_inverse_hessian_factors`) | `ext/first_stage.jl` | Apache 2.0, Copyright 2020- The Blackjax Authors ([licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)) |
| [arviz-stats](https://github.com/arviz-devs/arviz-stats) 1.3 | the reference values of Pareto-smoothed importance sampling are its output (`psislw`) | `test/psis_reference.jl` | Apache 2.0 ([licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)) |
| [MCMCDiagnosticTools.jl](https://github.com/TuringLang/MCMCDiagnosticTools.jl) 0.3.20 | reference values of bulk and tail effective sample size (`ess` with all lags) | `test/diagnostics_reference.jl` | MIT ([licenses/MCMCDiagnosticTools.txt](licenses/MCMCDiagnosticTools.txt)) |
| [NumPyro](https://github.com/pyro-ppl/numpyro) 0.22 | the reference values of split R-hat are its output (`split_gelman_rubin`) | `test/diagnostics_reference.jl` | Apache 2.0, Copyright Contributors to the Pyro project ([licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)) |
| [NumPy](https://github.com/numpy/numpy) 2.5 | `quantile` with linear interpolation, as its `_lerp` interpolates | `src/online/stepsize.jl`, `ext/online_methods.jl` | BSD 3-Clause ([licenses/NumPy.txt](licenses/NumPy.txt)) |
| [batched-nuts](https://github.com/nsiccha/batched-nuts) 0.1.24 | the pooled step-size warm-up (`PooledStreaming`, `src/batched_nuts/warmup.py`) and the dual averaging of the step size as it runs it | `src/online/pooled.jl`, `src/online/stepsize.jl` | MIT ([licenses/batched-nuts.txt](licenses/batched-nuts.txt)) |

The algorithms themselves are those of their papers: the strong Wolfe search and its interpolation (Nocedal and Wright,
*Numerical Optimization*, 2nd edition), L-BFGS-B (Byrd, Lu, Nocedal and Zhu 1995; Zhu, Byrd, Lu and Nocedal 1997;
Morales and Nocedal 2011), the line search of Moré and Thuente (1994), isotonic regression by pool adjacent violators
(Busing 2022), the dual averaging of the No-U-Turn Sampler (Hoffman and Gelman 2014), and Pathfinder (Zhang, Carpenter,
Gelman and Vehtari 2022). The rank-normalized ESS and R-hat and the Pareto-smoothed importance sampling the warm-up uses
are ReactiveKernelMethods', whose notices name what they follow.
