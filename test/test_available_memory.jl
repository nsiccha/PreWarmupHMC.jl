using Test

# Only the file that reads the memory, so this also runs on a Mac without the package's environment:
# `julia test/test_available_memory.jl`.
module MemoryReading
include(joinpath(@__DIR__, "..", "ext", "available_memory.jl"))
end

@testset "the memory a chart run may count on" begin
    M = MemoryReading
    counts(; pages...) = M.MacPageCounts((get(pages, f) do
        T = fieldtype(M.MacPageCounts, f)
        T <: Tuple ? ntuple(_ -> UInt64(0), fieldcount(T)) : zero(T)
    end for f in fieldnames(M.MacPageCounts))...)

    # The layout in Apple's mach/vm_statistics.h.
    at(f) = Int(fieldoffset(M.MacPageCounts, Base.fieldindex(M.MacPageCounts, f)))
    @test sizeof(M.MacPageCounts) == 152
    @test at.((:free, :inactive, :purgeable, :speculative, :compressor, :file_backed)) == (0, 8, 88, 92, 128, 136)

    # A 64 GiB Mac whose unused pages alone gave a budget below 110 MB, in pages of 16 KiB. Its inactive pages are
    # mostly memory that programs hold, so they do not count.
    busy = counts(; free = 13_266, inactive = 1_674_947, file_backed = 521_009, purgeable = 933)
    @test M.mac_unclaimed_pages(busy) == 13_266 + 521_009 + 933
    # macOS counts pages read ahead both as free and as file-backed.
    @test M.mac_unclaimed_pages(counts(; free = 100, speculative = 40, file_backed = 70)) == 130
    most = typemax(UInt32)
    @test M.mac_unclaimed_pages(counts(; free = most, file_backed = most)) == 2 * Int(most)

    withenv("KB_COMPUTE_MEMORY_GIB" => nothing) do
        @test 0 < M.available_memory() <= Sys.total_physical_memory()
    end
    withenv(() -> (@test M.available_memory() == 0), "KB_COMPUTE_MEMORY_GIB" => "0.001")

    if Sys.isapple()
        # `vm_stat` prints the same counters, its free pages without those read ahead. They move between two readings.
        text = read(`vm_stat`, String)
        pages(name) = parse(Int, match(Regex(name * raw":\s+(\d+)"), text)[1])
        c, page = M.mac_page_counts(), Int(ccall(:getpagesize, Cint, ()))
        near(a, b) = abs(a - b) * page <= 0.02 * Sys.total_physical_memory()
        @test occursin("page size of $page bytes", text)
        @test near(Int(c.free) - Int(c.speculative), pages("Pages free"))
        @test near(c.inactive, pages("Pages inactive"))
        @test near(c.file_backed, pages("File-backed pages"))
        @test near(c.purgeable, pages("Pages purgeable"))
        @test near(c.compressor, pages("Pages occupied by compressor"))
        gib(bytes) = round(bytes / 2^30; digits = 2)
        println("macOS memory in GiB: unused ", gib(Sys.free_memory()), ", available ", gib(M.unclaimed_memory()),
                ", inactive ", gib(c.inactive * page), ", total ", gib(Sys.total_physical_memory()))
    end
end
