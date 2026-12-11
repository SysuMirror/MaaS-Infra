// src/program/serve_telemetry/serve_telemetry.cpp - the serve watchdog telemetry and stall report.
// [SSE decouple 2026-12-09] extracted VERBATIM from src/program/generate.cpp; behaviour unchanged.
#include "strata/program/serve_telemetry.hpp"
#include "strata/program/serve_env.hpp"   // spill_discrete_gpu (uma_refuse_chunk_if_full)
#include "strata/core/gfx12_chunk.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/stream_watch.hpp"
#include <cuda_runtime.h>
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#include <tlhelp32.h>
#include <dbghelp.h>
#include <io.h>
#else
#include <unistd.h>
#include <cerrno>
#include <sys/stat.h>
#if !defined(__APPLE__)
#include <sys/sysmacros.h>
#endif
#endif
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace strata::program {

std::string ram_note(const std::optional<strata::core::HostMemoryReading>& mem) {
    if (!mem) return "RAM telemetry unavailable";
    return std::to_string(mem->available >> 20) + " MiB available, source " + strata::core::memory_source_name(mem->source);
}

MemSample mem_sample() {
    MemSample m;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        m.faults = pmc.PageFaultCount;
        m.rss_mib = pmc.WorkingSetSize >> 20;
        m.commit_mib = pmc.PagefileUsage >> 20;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) m.avail_mib = ms.ullAvailPhys >> 20;
#else
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        const char* s = std::strrchr(buf, ')');   // fields after the command name: 3 state ... 12 majflt
        for (int field = 2; s && field < 12; ++field) s = std::strchr(s + 1, ' ');
        if (s) m.faults = std::strtoull(s + 1, nullptr, 10);
    }
    auto kb = [](const char* path, const char* key) -> unsigned long long {
        unsigned long long v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f))
                if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
            std::fclose(f);
        }
        return v;
    };
    m.rss_mib = kb("/proc/self/status", "VmRSS:") >> 10;
    m.commit_mib = kb("/proc/self/status", "VmSwap:") >> 10;
    m.avail_mib = kb("/proc/meminfo", "MemAvailable:") >> 10;
#endif
    return m;
}

// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in (#251)
// #1407: the file tier's activity as the OS counts it (Linux: major page faults and bytes read from storage). The #29
// watchdog treats a growing count as "the step is slow, not stuck": a prompt layer whose experts are re-read from the
// pack (low RAM, mmap experts) can take minutes while the heartbeat stands still. Zero where unavailable.
uint64_t file_tier_activity() {
#if defined(__linux__)
    uint64_t total = 0;
    if (FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        const char* p = std::strrchr(buf, ')');
        if (p != nullptr && n > 0) {
            // after "(comm)": state ppid pgrp session tty tpgid flags minflt cminflt majflt
            unsigned long long majflt = 0;
            if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %llu", &majflt) == 1) total += majflt;
        }
    }
    if (FILE* f = std::fopen("/proc/self/io", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            unsigned long long v = 0;
            if (std::sscanf(line, "read_bytes: %llu", &v) == 1) total += v >> 20;   // MiB
        }
        std::fclose(f);
    }
    return total;
#elif defined(_WIN32)
    // #1984 #1971: Windows had no measure here, so a prompt waiting on mapped-file page-ins never got the I/O allowance.
    // Bytes read (MiB) plus page faults / 8 (Windows counts soft faults too; a stuck engine makes almost none).
    uint64_t total = 0;
    IO_COUNTERS io{};
    if (GetProcessIoCounters(GetCurrentProcess(), &io)) total += io.ReadTransferCount >> 20;
    PROCESS_MEMORY_COUNTERS pmc{};
    // >> 3, not >> 6: a host that pages hard reads from the pagefile at ~200 faults a second (#2049: 190/s, one
    // thread waiting on one page at a time), which at >> 6 is 3 a second and never counted as busy
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) total += pmc.PageFaultCount >> 3;
    return total;
#else
    return 0;
#endif
}

std::string stage_text() {
    const strata::core::Progress& p = strata::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

#if !defined(_WIN32)
// #605: whether `path` is on a rotational disk (1), not (0) or unknown (-1), from sysfs; `dev` is the disk's name
int on_rotational_disk(const std::string& path, std::string& dev) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return -1;
    char sys[64];
    std::snprintf(sys, sizeof sys, "/sys/dev/block/%u:%u", (unsigned) major(st.st_dev), (unsigned) minor(st.st_dev));
    std::error_code ec;
    std::filesystem::path p = std::filesystem::canonical(sys, ec);
    for (int up = 0; !ec && up < 2; ++up, p = p.parent_path()) {   // a partition has its disk's queue
        std::ifstream q(p / "queue" / "rotational");
        int r = -1;
        if (q >> r) {
            dev = p.filename().string();
            return r;
        }
    }
    return -1;
}

// #605: the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): 16 threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) {
    std::map<std::string, int> where;
    int waiting = 0, threads = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        ++threads;
        std::ifstream st(e.path() / "stat");
        std::string line;
        std::getline(st, line);
        const size_t rp = line.rfind(')');
        if (rp == std::string::npos || rp + 2 >= line.size() || line[rp + 2] != 'D') continue;
        ++waiting;
        std::ifstream w(e.path() / "wchan");
        std::string wc;
        std::getline(w, wc);
        ++where[wc.empty() || wc == "0" ? "?" : wc];
    }
    if (threads == 0) return;
    std::string list;
    for (const auto& [name, n] : where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", waiting, threads, list.c_str(),
                 waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (#605: --ple-io ram), or a drive too slow for the reads asked of it" : "");
}
#endif

// #2824: what the drive under `path` reads at, GB/s, for the prompt planner (it prices the file set a chunk re-reads).  Linux:
// rotational disk 0.15, NVMe 2.5, other 0.45 (SATA); elsewhere 1.5.  STRATA_SSD_GBPS overrides.  `why` says where it came from.
double drive_read_gbps(const std::string& path, std::string& why) {
    if (const char* e = std::getenv("STRATA_SSD_GBPS"); e != nullptr && std::atof(e) > 0.0) {
        why = "STRATA_SSD_GBPS";
        return std::atof(e);
    }
#if !defined(_WIN32)
    std::string dev;
    const int rot = on_rotational_disk(path, dev);
    if (rot == 1) { why = dev + " is a rotational disk"; return 0.15; }
    if (rot == 0 && dev.rfind("nvme", 0) == 0) { why = dev + " is NVMe"; return 2.5; }
    if (rot == 0) { why = dev + " is a SATA-class SSD (assumed)"; return 0.45; }
#endif
    why = "assumed";
    return 1.5;
}

PlDiag g_pl_diag;
void pl_diag_print(std::FILE* f) {
    PlDiag& d = g_pl_diag;
    auto bits = [](int b, char* o) {
        std::snprintf(o, 16, "%c%c%c%c%c%c", b & 1 ? 'R' : '-', b & 2 ? 'L' : '-', b & 4 ? 'F' : '-', b & 8 ? 'C' : '-',
                      b & 16 ? 'S' : '-', b & 32 ? 'V' : '-');
        return (const char*) o;
    };
    char ba[16], bb[16], bd[16];
    std::fprintf(f, "  pipelined loop: %lld iterations; A seq %d [%s] B [%s] D [%s] (Ready Launched Finished Committed "
                    "S1-launched S1-done); chain kind %d live %d; doomed %d ending %d\n", d.iters.load(), d.a_seq.load(),
                 bits(d.a_bits.load(), ba), bits(d.b_bits.load(), bb), bits(d.d_bits.load(), bd), d.chain_kind.load(),
                 d.chain_live.load(), d.doomed.load(), d.ending.load());
    const char* names[2][2] = {{"stage 0 even", "stage 0 odd"}, {"stage 1 even", "stage 1 odd"}};
    for (int st = 0; st < 2; ++st)
        for (int par = 0; par < 2; ++par)
            if (d.v[st][par] != nullptr) d.v[st][par]->diag_pipelined(f, names[st][par]);
}

// #1341 #964: CUDA_LAUNCH_BLOCKING=1 in the environment.  A verify window's graph waits on the GPU for flags the host
// raises once cudaGraphLaunch has returned, and a blocking launch returns only when the graph has finished, so the
// first window never ends (the batched prompt path has no such wait and runs).  HIP's own switches are not checked.
bool launch_blocking() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("CUDA_LAUNCH_BLOCKING");
    return v != nullptr && std::atoi(v) != 0;
#endif
}

/// #2065: the VRAM free when the current request began (-1 before the first); the stall report prints it, because a
/// card this full is the one measured cause of a window that never finishes (the driver pages GPU memory).
std::atomic<int64_t> g_req_vram_free_mib{-1};
/// AMD on Linux: the driver's paused-GPU counter (ms, strata/core/gpu_pause_time.hpp) when the current request began;
/// -1 before the first request, when not available, and in every other build.  Read once per request, never per step.
std::atomic<int64_t> g_req_gpu_pause_ms{-1};
int64_t gpu_pause_now() {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    return strata::core::gpu_pause_ms_self();
#else
    return -1;
#endif
}
/// The same counter when the engine last went idle (READY, then the end of every request): the next request's begin reports a pause that
/// happened in between.  Only the request loop's thread touches it.
strata::core::GpuPauseIdle g_gpu_pause_idle;   // [SSE decouple] exported (was static)

/// Round 0216 (STRIX-NEXT): true on an integrated GPU (a Strix Halo) whose expert complement is page-locked in RAM.  There the free figure the
/// serve checks read counts that pinned memory about twice (the figure is the driver's hipMemGetInfo, src/core/device.cu only lowers it by the DXGI
/// budget gap: 12,244 MiB after the cache, then 2.0 x the complement + 691 MiB less once it is pinned; RESULTS-STRIX2.md), so it reads 0 on a start
/// that works and a larger --vram-reserve-mib only moves experts from the cache into the complement.  The checks say so instead of advising a reserve.
std::atomic<bool> g_uma_pinned_complement{false};

#if defined(_WIN32)
// STRATA_STALL_STACKS=1: the call stack of every other thread, in the stall report.  The other threads are suspended while
// their stacks are unwound with the unwind tables (RtlLookupFunctionEntry / RtlVirtualUnwind: no heap, no loader lock, no
// stdio), into static storage; the threads run again before anything is looked up or printed.  Frames in strata.exe are then
// named from its PDB (dbghelp, when the PDB is beside the exe); other modules are printed as module+offset.
namespace stall_stacks {
constexpr int kMaxThreads = 256, kMaxFrames = 32, kMaxMods = 128;
struct Mod { uint64_t base; uint64_t size; char name[64]; };
struct Stack { DWORD tid; int n; uint64_t pc[kMaxFrames]; };
static Mod g_mods[kMaxMods];
static Stack g_stacks[kMaxThreads];
static int g_nmods = 0, g_nstacks = 0;

static void collect() {
    g_nmods = g_nstacks = 0;
    HMODULE hm[kMaxMods];
    DWORD need = 0;
    if (K32EnumProcessModules(GetCurrentProcess(), hm, sizeof hm, &need)) {
        const int n = std::min<int>(kMaxMods, (int) (need / sizeof(HMODULE)));
        for (int i = 0; i < n; ++i) {
            MODULEINFO mi{};
            char path[MAX_PATH] = {};
            if (!K32GetModuleInformation(GetCurrentProcess(), hm[i], &mi, sizeof mi)) continue;
            K32GetModuleFileNameExA(GetCurrentProcess(), hm[i], path, MAX_PATH);
            const char* base = path;
            for (const char* p = path; *p; ++p) if (*p == '\\' || *p == '/') base = p + 1;
            Mod& m = g_mods[g_nmods++];
            m.base = (uint64_t) (uintptr_t) mi.lpBaseOfDll;
            m.size = mi.SizeOfImage;
            std::snprintf(m.name, sizeof m.name, "%s", base);
        }
    }
    const DWORD me = GetCurrentThreadId(), pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te{};
    te.dwSize = sizeof te;
    static DWORD tids[kMaxThreads];
    int nt = 0;
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID == pid && te.th32ThreadID != me && nt < kMaxThreads) tids[nt++] = te.th32ThreadID;
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
    for (int i = 0; i < nt; ++i) {
        HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, tids[i]);
        if (th == nullptr) continue;
        if (SuspendThread(th) == (DWORD) -1) { CloseHandle(th); continue; }
        Stack& s = g_stacks[g_nstacks];
        s.tid = tids[i];
        s.n = 0;
        alignas(16) CONTEXT ctx;
        std::memset(&ctx, 0, sizeof ctx);
        ctx.ContextFlags = CONTEXT_FULL;
        if (GetThreadContext(th, &ctx)) {
            for (int k = 0; k < kMaxFrames && ctx.Rip != 0; ++k) {
                s.pc[s.n++] = ctx.Rip;
                DWORD64 base = 0;
                RUNTIME_FUNCTION* fe = RtlLookupFunctionEntry(ctx.Rip, &base, nullptr);
                if (fe == nullptr) {                       // a leaf: the return address is at the stack pointer
                    if (ctx.Rsp == 0) break;
                    ctx.Rip = *(const DWORD64*) ctx.Rsp;
                    ctx.Rsp += 8;
                } else {
                    PVOID hd = nullptr;
                    DWORD64 est = 0;
                    RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, ctx.Rip, fe, &ctx, &hd, &est, nullptr);
                }
            }
            ++g_nstacks;
        }
        ResumeThread(th);
        CloseHandle(th);
    }
}

static void print(std::FILE* f) {
    using SymInitializeFn = BOOL(WINAPI*)(HANDLE, const char*, BOOL);
    using SymFromAddrFn = BOOL(WINAPI*)(HANDLE, DWORD64, DWORD64*, SYMBOL_INFO*);
    using SymSetOptionsFn = DWORD(WINAPI*)(DWORD);
    SymFromAddrFn sym_from = nullptr;
    if (HMODULE dbg = LoadLibraryA("dbghelp.dll")) {
        auto init = (SymInitializeFn) GetProcAddress(dbg, "SymInitialize");
        auto setopt = (SymSetOptionsFn) GetProcAddress(dbg, "SymSetOptions");
        sym_from = (SymFromAddrFn) GetProcAddress(dbg, "SymFromAddr");
        if (setopt) setopt(0x2 /*SYMOPT_UNDNAME*/ | 0x10 /*SYMOPT_DEFERRED_LOADS*/ | 0x20000 /*SYMOPT_NO_PROMPTS*/);
        if (init == nullptr || !init(GetCurrentProcess(), nullptr, TRUE)) sym_from = nullptr;
    }
    std::fprintf(f, "  thread stacks (STRATA_STALL_STACKS=1; innermost first; strata.exe frames named from its PDB when it is beside the exe):\n");
    for (int i = 0; i < g_nstacks; ++i) {
        const Stack& s = g_stacks[i];
        std::fprintf(f, "  thread %lu:\n", (unsigned long) s.tid);
        for (int k = 0; k < s.n; ++k) {
            const uint64_t pc = s.pc[k];
            const Mod* m = nullptr;
            for (int j = 0; j < g_nmods; ++j) if (pc >= g_mods[j].base && pc < g_mods[j].base + g_mods[j].size) { m = &g_mods[j]; break; }
            char nm[200] = {};
            if (m != nullptr && sym_from != nullptr && std::strcmp(m->name, "strata.exe") == 0) {
                alignas(8) char buf[sizeof(SYMBOL_INFO) + 160] = {};
                SYMBOL_INFO* si = (SYMBOL_INFO*) buf;
                si->SizeOfStruct = sizeof(SYMBOL_INFO);
                si->MaxNameLen = 160;
                DWORD64 disp = 0;
                if (sym_from(GetCurrentProcess(), pc, &disp, si)) std::snprintf(nm, sizeof nm, " %s+0x%llx", si->Name, (unsigned long long) disp);
            }
            if (m != nullptr) std::fprintf(f, "    %s+0x%llx%s\n", m->name, (unsigned long long) (pc - m->base), nm);
            else std::fprintf(f, "    0x%llx\n", (unsigned long long) pc);
        }
    }
}
}  // namespace stall_stacks
#endif

void stall_report(std::FILE* f, uint64_t layers_during) {
#if defined(_WIN32)
    const bool want_stacks = [] { const char* e = std::getenv("STRATA_STALL_STACKS"); return e != nullptr && e[0] == '1'; }();
    if (want_stacks) stall_stacks::collect();   // first: the stacks as they were when the stall was noticed
#endif
    strata::core::Progress& p = strata::core::progress();
    std::fprintf(f, "strata serve: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", STRATA_VERSION, stage_text().c_str(),
                 (long long) ((strata::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    if (const int64_t vf = g_req_vram_free_mib.load(); vf >= 0) {
        std::fprintf(f, "  VRAM free when this request began: %lld MiB%s\n", (long long) vf,
                     vf >= kVramSafeMib ? "" : " - LOW: a card this full can page GPU memory to system RAM (decode "
                     "falls to a few tok/s, then a window never finishes, #2065); a larger --vram-reserve-mib, a "
                     "smaller --max-context, or 'Prefer No Sysmem Fallback' for the engine in the NVIDIA control panel "
                     "(docs/DETAILS.md) leaves room");
    }
#if defined(_WIN32)
    if (want_stacks) stall_stacks::print(f);
#endif
    int64_t pause_before = -1;   // the GPU pause counter at the first pass, for the change over the 2 s
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        // #5718 follow-up: the streams a host may be blocked on (the prompt path's), asked without blocking - before the
        // release below, so "finished" here means the GPU was done and the waiting host was not woken
        strata::core::stream_watch().report(f, [](void* s, int dev, std::string& why) {
            const strata::core::OnDevice on(dev);
            const cudaError_t e = cudaStreamQuery((cudaStream_t) s);
            if (e == cudaSuccess) return strata::core::StreamState::finished;
            if (e == cudaErrorNotReady) return strata::core::StreamState::working;
            why = cudaGetErrorString(e);
            (void) cudaGetLastError();
            return strata::core::StreamState::failed;
        });
        if (auto fn = strata::core::diag_pool_fn().load()) fn(f);
        if (auto fn = strata::core::diag_verify_fn().load()) fn(f);
        if (auto fn = strata::core::diag_pipeline_fn().load()) fn(f);
#if !defined(_WIN32)
        disk_wait_threads(f);
#endif
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
#if defined(_WIN32)
                     "committed", m.avail_mib, m.faults, "page faults so far"
#else
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
#endif
        );
        // AMD on Linux: how long the driver kept the GPU work paused (no line where the counter cannot be read)
        const int64_t pause_now = gpu_pause_now();
        const std::string pause_line = strata::core::gpu_pause_stall_line(pause_now, g_req_gpu_pause_ms.load(),
                                                                           pass == 1 ? pause_before : -1);
        if (!pause_line.empty()) std::fprintf(f, "%s\n", pause_line.c_str());
        pause_before = pause_now;
        std::fflush(f);
    }
#if defined(_WIN32)
    // every thread's stack, to read against this build's PDB: a few MB beside the engine's working directory
    if (HMODULE dbg = LoadLibraryA("dbghelp.dll")) {
        using Fn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, int, void*, void*, void*);
        if (auto write = (Fn) GetProcAddress(dbg, "MiniDumpWriteDump")) {
            char path[64];
            std::snprintf(path, sizeof path, "strata-stall-%lu.dmp", (unsigned long) GetCurrentProcessId());
            HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                const int kThreadInfo = 0x1000 | 0x100 | 0x4 | 0x800 | 0x40;   // ThreadInfo, ProcessThreadData, HandleData, FullMemoryInfo, IndirectlyReferencedMemory; MiniDumpNormal = 0
                const BOOL ok = write(GetCurrentProcess(), GetCurrentProcessId(), h, kThreadInfo, nullptr, nullptr, nullptr);
                CloseHandle(h);
                char full[MAX_PATH];
                if (!GetFullPathNameA(path, MAX_PATH, full, nullptr)) std::snprintf(full, sizeof full, "%s", path);
                std::fprintf(f, "  %s the thread stacks to %s (attach it to the issue)\n", ok ? "wrote" : "could not write",
                             full);
            }
        }
    }
#endif
}

/// One more launch with the prompt path's buffers in place: a 64 MiB allocation, a stream, a fill and a wait.  On an integrated GPU whose pool is full the driver cannot
/// build the command buffer ("PAL failed to submit CMD") and every later launch fails with "unspecified launch failure"; this finds it before the prompt is read.
#if defined(STRATA_USE_HIP)
bool uma_launch_probe(std::string& why) {
    (void) cudaGetLastError();
    void* p = nullptr;
    if (cudaMalloc(&p, 64ull << 20) != cudaSuccess) { why = "a 64 MiB allocation failed"; (void) cudaGetLastError(); return false; }
    cudaStream_t st = nullptr;
    bool ok = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess;
    if (!ok) why = "a stream could not be created";
    if (ok) ok = cudaMemsetAsync(p, 0, 64ull << 20, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess;
    if (!ok && why.empty()) why = "a launch failed";
    if (st != nullptr) cudaStreamDestroy(st);
    cudaFree(p);
    if (!ok) (void) cudaGetLastError();
    return ok;
}
#endif

/// Integrated GPU (Strix Halo), the prompt path's own buffers, a chunk above the 16384 default that the person or the environment named: the unified pool reads 0 MiB free
/// on a start that works, so how much room is left cannot be read, and 32768 on a UD-Q4_K_XL cache that fills the pool takes the last of it (the driver then cannot create a
/// stream, and the context is unusable from then on: HIP 719 at the first launch, after the prompt was read).  So once the buffers are in place one stream, fill and wait are
/// tried; if they fail the engine says so in one line and ends, before any prompt is read, instead of dying after the prefill.  It cannot step down in the same process (the
/// failed context aborts on the first call that touches it).  Never for the 16384 default, a chunk that borrows cache slots, or a discrete GPU.  STRATA_PF_OWN_PROBE_OFF=1 skips it.
void uma_refuse_chunk_if_full(int64_t chunk, bool borrows, double cache_gib) {
#if !defined(STRATA_USE_HIP)
    (void) chunk; (void) borrows; (void) cache_gib;   // observed on the Strix Halo (HIP) only: CUDA and Metal builds are untouched
    return;
#else
    if (borrows || chunk <= 16384 || spill_discrete_gpu() || std::getenv("STRATA_PF_OWN_PROBE_OFF") != nullptr) return;
    std::string why;
    if (uma_launch_probe(why)) {
        if (std::getenv("STRATA_TRACE") != nullptr) std::fprintf(stderr, "strata trace: the launch probe passed with a %lld-token chunk\n", (long long) chunk);
        return;
    }
    const int64_t next = strata::core::gfx12_chunk_step_down(chunk);
    std::fprintf(stderr, "strata generate: a %lld-token prompt chunk does not fit beside the %.1f GiB expert cache on this GPU (%s): use --prefill auto:%lld, or a smaller --expert-cache\n",
                 (long long) chunk, cache_gib, why.c_str(), (long long) next);
    std::fflush(stderr);
    std::_Exit(2);
#endif
}

/// STRATA_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized)
void mem_mark(const char* where) {
    static const char* const env = std::getenv("STRATA_TRACE");
    if (env == nullptr) return;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "strata trace: %lld MiB free after %s\n", (long long) (free_b >> 20), where);
    // STRATA_TRACE=2: also wait for the device here and name the first step after which it reports an error.  A
    // "sticky" failure (#2013: unspecified launch failure surfacing in a later, unrelated call) is then pinned to
    // the step that ran the faulting work.  Only a diagnostic: it adds a synchronisation per mark.
    if (env[0] == '2') {
        const cudaError_t sync_e = cudaDeviceSynchronize();
        const cudaError_t last_e = cudaGetLastError();
        std::fprintf(stderr, "strata trace: device %s after %s (sync: %s, last error: %s)\n",
                     sync_e == cudaSuccess && last_e == cudaSuccess ? "ok" : "ERROR", where, cudaGetErrorString(sync_e),
                     cudaGetErrorString(last_e));
    }
}


}  // namespace strata::program
