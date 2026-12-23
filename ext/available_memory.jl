# This file uses Base alone, so `julia test/test_available_memory.jl` checks it on a Mac without the package's
# environment.

# macOS's `struct vm_statistics64` (mach/vm_statistics.h) up to its first revision, 38 32-bit words. It counts pages.
struct MacPageCounts
    free::UInt32                    # includes the speculative pages
    active::UInt32
    inactive::UInt32
    wired::UInt32
    totals::NTuple{9, UInt64}       # events since start-up
    purgeable::UInt32
    speculative::UInt32             # read ahead from files and not used yet
    compressor_totals::NTuple{4, UInt64}
    compressor::UInt32
    throttled::UInt32
    file_backed::UInt32             # includes the speculative pages
    anonymous::UInt32
    compressed::UInt64
end

function mac_page_counts()
    counts, words = Ref{MacPageCounts}(), Ref(Cuint(sizeof(MacPageCounts) ÷ sizeof(Cint)))
    host_vm_info64 = Cint(4)
    status = ccall(:host_statistics64, Cint, (Cuint, Cint, Ptr{MacPageCounts}, Ptr{Cuint}),
                   ccall(:mach_host_self, Cuint, ()), host_vm_info64, counts, words)
    status == 0 && return counts[]
    error("macOS did not report its memory use (host_statistics64 returned $status). Pass `memory_limit_bytes` to " *
          "set the sampler's budget yourself.")
end

# Memory that can be handed out without taking any from a running program: unused pages, cached files and purgeable
# pages. `kern.memorystatus_level` and the inactive pages also count memory that programs hold.
mac_unclaimed_pages(c) = Int(c.free) - Int(c.speculative) + Int(c.file_backed) + Int(c.purgeable)

# On Linux `Sys.free_memory` is that reading (MemAvailable), also in a container. On macOS it leaves out cached files,
# and macOS keeps few pages unused.
unclaimed_memory() = Sys.isapple() ? mac_unclaimed_pages(mac_page_counts()) * Int(ccall(:getpagesize, Cint, ())) :
                     Int(Sys.free_memory())

# A job may also have an anonymous memory allowance below the machine's. Use peak RSS as a conservative charge for the
# model and runtime already in the process.
function available_memory()
    free = unclaimed_memory()
    job = tryparse(Float64, get(ENV, "KB_COMPUTE_MEMORY_GIB", ""))
    if job !== nothing && 0 < job < typemax(Int) / 2.0^30
        free = min(free, max(0, floor(Int, job * 2.0^30) - Int(Sys.maxrss())))
    end
    free
end
