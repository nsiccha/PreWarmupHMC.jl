using Test
using LinearAlgebra
using Statistics
using PreWarmupHMC
using ReactiveKernels, ReactiveKernelsPPL

include("toy.jl")

@testset "PreWarmupHMC" begin
    include("test_coordinates.jl")
    include("test_standins.jl")
    include("test_direction.jl")
    include("test_model.jl")
    include("test_lanes.jl")
    include("test_threads.jl")
    include("test_reactive.jl")
    include("test_online.jl")
    include("test_available_memory.jl")
    if Base.find_package("ReactiveKernelMethods") !== nothing
        include("test_diagnostics.jl")
        include("test_refit_groups.jl")
        include("test_chart_memory.jl")
        include("test_frame_callback.jl")
        include("test_tree_layout.jl")
        include("test_saved_metric.jl")
        include("test_centre_features.jl")
        include("test_matrix_columns.jl")
        include("test_no_cells.jl")
        include("test_native_specialization.jl")
        include("test_precompile_workload.jl")
        include("test_online_metric.jl")
        include("test_metric_entries.jl")
    end
    include("test_first.jl")
    include("test_completion.jl")
    include("test_online_mass.jl")
end
