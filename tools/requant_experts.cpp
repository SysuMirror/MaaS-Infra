// requant_experts - rewrite one native pack's expert blobs with the DOWN projection in IQ4_NL.
//
// Why: the fused prompt-expert kernels (moe_fused_iq.cu) and the int8 expert groups only cover gate/up
// I-quants with an IQ4_NL (or Q2_0) down (native_supported / d_covered).  A pack whose downs are IQ3_S /
// Q4_K / IQ4_XS (Unsloth UD mixes) therefore runs every prompt layer on the dequantize+FP16 GEMM path:
// measured on an RTX 4090 D at this model's geometry (2048x512, 256 experts, top 8, T=8192) that is
// 11.0-11.4 ms a layer against 3.9-4.4 ms on the fused kernels.  IQ4_NL carries MORE bits than IQ3_S
// (4.5 vs 3.4375 bpw) and the same as Q4_K, so the rewrite is not a quality loss.
//
// What it writes: <out-dir>/experts.bin - for every layer, n_expert blobs of [gate | up | down], gate/up
// copied bit for bit from the model's GGUF shard (native_experts.txt's offsets), down dequantized and
// re-quantized to IQ4_NL with ggml's reference quantizer; and <out-dir>/native_experts.txt (v3, the
// contiguous layout the engine's expert_layout_load() expects).  The rest of the pack (dense.bin,
// index.txt, tokenizer, ...) is hard-linked from the source pack by the caller.
//
//   requant_experts --gguf <trunk.gguf> --native-experts <pack>/native_experts.txt --out-dir <new pack>
//                   [--threads N] [--check N]
#include "ggml.h"
#include "ggml-quants.h"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

struct Row {
    int layer = -1;
    int gu = -1, d = -1;
    unsigned long long off = 0, blob = 0;
    unsigned long long gate_off = 0, up_off = 0, down_off = 0;
    std::string shard;
};

[[noreturn]] void die(const std::string& s) {
    std::fprintf(stderr, "requant_experts: %s\n", s.c_str());
    std::exit(1);
}

void full_read(int fd, void* dst, size_t n, unsigned long long at, const char* what) {
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const ssize_t r = pread(fd, p, n, (off_t) at);
        if (r <= 0) die(std::string("short read of ") + what + " at " + std::to_string(at) +
                        (r < 0 ? std::string(": ") + std::strerror(errno) : std::string(" (EOF)")));
        p += r; n -= (size_t) r; at += (unsigned long long) r;
    }
}

void full_write(int fd, const void* src, size_t n, unsigned long long at, const char* what) {
    const uint8_t* p = (const uint8_t*) src;
    while (n > 0) {
        const ssize_t r = pwrite(fd, p, n, (off_t) at);
        if (r <= 0) die(std::string("short write of ") + what + " at " + std::to_string(at) +
                        (r < 0 ? std::string(": ") + std::strerror(errno) : std::string("")));
        p += r; n -= (size_t) r; at += (unsigned long long) r;
    }
}

typedef void (*DequantFn)(const void*, float*, int64_t);

DequantFn dequant_for(int t) {
    switch (t) {
        case GGML_TYPE_IQ3_S:   return (DequantFn) dequantize_row_iq3_s;
        case GGML_TYPE_IQ3_XXS: return (DequantFn) dequantize_row_iq3_xxs;
        case GGML_TYPE_IQ4_XS:  return (DequantFn) dequantize_row_iq4_xs;
        case GGML_TYPE_Q4_K:    return (DequantFn) dequantize_row_q4_K;
        case GGML_TYPE_IQ2_XS:  return (DequantFn) dequantize_row_iq2_xs;
        case GGML_TYPE_IQ2_XXS: return (DequantFn) dequantize_row_iq2_xxs;
        case GGML_TYPE_IQ2_S:   return (DequantFn) dequantize_row_iq2_s;
        case GGML_TYPE_Q5_K:    return (DequantFn) dequantize_row_q5_K;
        case GGML_TYPE_Q6_K:    return (DequantFn) dequantize_row_q6_K;
        default: return nullptr;
    }
}

uint64_t row_bytes(int t, int64_t values) {
    const int64_t blck = ggml_blck_size((enum ggml_type) t);
    const int64_t sz = (int64_t) ggml_type_size((enum ggml_type) t);
    if (blck <= 0 || sz <= 0 || values % blck != 0) return 0;
    return (uint64_t) (values / blck * sz);
}

}  // namespace

int main(int argc, char** argv) {
    std::string gguf_path, native_path, out_dir;
    int threads = 32, checks = 24;
    int64_t H = 2048, FF = 512, E = 256;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) die("missing value for " + a); return argv[++i]; };
        if (a == "--gguf") gguf_path = next();
        else if (a == "--native-experts") native_path = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--check") checks = std::atoi(next().c_str());
        else if (a == "--embd") H = std::atoll(next().c_str());
        else if (a == "--ff") FF = std::atoll(next().c_str());
        else if (a == "--experts") E = std::atoll(next().c_str());
        else if (a == "-h" || a == "--help") {
            std::printf("usage: %s --gguf <shard> --native-experts <pack>/native_experts.txt --out-dir <pack> "
                        "[--threads N] [--check N] [--embd 2048] [--ff 512] [--experts 256]\n", argv[0]);
            return 0;
        } else die("unknown argument " + a);
    }
    if (gguf_path.empty() || native_path.empty() || out_dir.empty()) die("need --gguf, --native-experts and --out-dir");

    // ---- read the source table
    std::vector<Row> rows;
    int64_t n_expert = E;
    {
        std::ifstream in(native_path);
        if (!in) die("cannot open " + native_path);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                const size_t at = line.find("(n_expert ");
                if (at != std::string::npos) n_expert = std::atoll(line.c_str() + at + 10);
                continue;
            }
            std::istringstream ss(line);
            Row r;
            if (!(ss >> r.layer >> r.gu >> r.d >> r.off >> r.blob >> r.gate_off >> r.up_off >> r.down_off))
                die("malformed native_experts.txt line: " + line);
            ss >> r.shard;
            if (!r.shard.empty() && r.shard != gguf_path) {
                // only the --native shard is supported here; a per-role/other-shard pack would need its own reader
                die("layer " + std::to_string(r.layer) + " names another shard (" + r.shard + "): repack that model separately");
            }
            rows.push_back(r);
        }
    }
    if (rows.empty()) die("no layer rows in " + native_path);
    const int64_t layers = (int64_t) rows.size();
    std::printf("source: %lld layers, %lld experts, geometry H=%lld FF=%lld\n", (long long) layers,
                (long long) n_expert, (long long) H, (long long) FF);

    const uint64_t gu_values = (uint64_t) H * (uint64_t) FF;          // gate and up: FF rows x H
    const uint64_t down_values = (uint64_t) H * (uint64_t) FF;        // down: H rows x FF
    const int T_OUT = GGML_TYPE_IQ4_NL;
    const uint64_t down_out_bytes = row_bytes(T_OUT, (int64_t) down_values);

    // ---- plan the output
    std::vector<uint64_t> layer_off((size_t) layers, 0), blob_out((size_t) layers, 0);
    uint64_t total = 0;
    for (int64_t i = 0; i < layers; ++i) {
        const Row& r = rows[(size_t) i];
        const uint64_t gu_bytes = row_bytes(r.gu, (int64_t) gu_values);
        const uint64_t d_in = row_bytes(r.d, (int64_t) down_values);
        if (!gu_bytes || !d_in || !down_out_bytes) die("layer " + std::to_string(r.layer) + ": unsupported formats");
        if (gu_bytes * 2 + d_in != r.blob)
            die("layer " + std::to_string(r.layer) + ": blob " + std::to_string(r.blob) + " != gate+up+down " +
                std::to_string(gu_bytes * 2 + d_in) + " (formats/geometry do not match the pack)");
        blob_out[(size_t) i] = gu_bytes * 2 + down_out_bytes;
        layer_off[(size_t) i] = total;
        total += blob_out[(size_t) i] * (uint64_t) n_expert;
    }
    std::printf("plan: %lld layers, output %.3f GiB (down %s -> IQ4_NL)\n", (long long) layers,
                (double) total / (1024.0 * 1024.0 * 1024.0), ggml_type_name((enum ggml_type) rows[0].d));
    std::printf("  layer 0: blob %llu -> %llu B\n", (unsigned long long) rows[0].blob,
                (unsigned long long) blob_out[0]);

    // ---- copy gate/up + requantize the down, per expert, in parallel
    const int in_fd = open(gguf_path.c_str(), O_RDONLY);
    if (in_fd < 0) die("cannot open " + gguf_path + ": " + std::strerror(errno));
    const std::string out_bin = out_dir + "/experts.bin";
    const int out_fd = open(out_bin.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) die("cannot create " + out_bin + ": " + std::strerror(errno));
    if (ftruncate(out_fd, (off_t) total) != 0) die("ftruncate: " + std::string(std::strerror(errno)));

    struct Task { int64_t layer, expert; };
    std::vector<Task> tasks;
    tasks.reserve((size_t) layers * (size_t) n_expert);
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < n_expert; ++e) tasks.push_back({l, e});

    std::atomic<size_t> next_task{0}, done{0};
    std::atomic<int> failed{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            std::vector<float> x((size_t) down_values);
            std::vector<uint8_t> down_in, blob;
            while (true) {
                const size_t i = next_task.fetch_add(1);
                if (i >= tasks.size()) break;
                const Task tk = tasks[i];
                const Row& r = rows[(size_t) tk.layer];
                const uint64_t gu_bytes = row_bytes(r.gu, (int64_t) gu_values);
                const uint64_t d_in_bytes = row_bytes(r.d, (int64_t) down_values);
                const uint64_t blob_bytes = blob_out[(size_t) tk.layer];
                down_in.resize((size_t) d_in_bytes);
                blob.resize((size_t) blob_bytes);
                try {
                    full_read(in_fd, blob.data(), gu_bytes, r.gate_off + (unsigned long long) tk.expert * gu_bytes,
                              "gate");   // gate lands at blob[0..]
                    full_read(in_fd, blob.data() + gu_bytes, gu_bytes,
                              r.up_off + (unsigned long long) tk.expert * gu_bytes, "up");   // up at blob[gu_bytes..]
                    full_read(in_fd, down_in.data(), down_in.size(),
                              r.down_off + (unsigned long long) tk.expert * d_in_bytes, "down");
                } catch (...) { ++failed; continue; }
                const DequantFn dq = dequant_for(r.d);
                if (!dq) die("no dequantizer for type " + std::to_string(r.d));
                // down rows: H rows of FF values; the ref quantizer takes whole rows of QK4_NL (32)
                const int64_t qk = ggml_blck_size((enum ggml_type) T_OUT);
                const int64_t row_vals = FF;
                const size_t row_out = (size_t) (row_vals / qk) * (size_t) ggml_type_size((enum ggml_type) T_OUT);
                const size_t row_in = (size_t) (row_vals / ggml_blck_size((enum ggml_type) r.d)) *
                                      (size_t) ggml_type_size((enum ggml_type) r.d);
                uint8_t* dn = blob.data() + 2 * gu_bytes;
                for (int64_t row = 0; row < H; ++row) {
                    dq(down_in.data() + (size_t) row * row_in, x.data(), row_vals);
                    quantize_row_iq4_nl_ref(x.data(), (block_iq4_nl*) (dn + (size_t) row * row_out), row_vals);
                }
                try {
                    full_write(out_fd, blob.data(), blob.size(),
                               layer_off[(size_t) tk.layer] + (unsigned long long) tk.expert * blob_bytes, "blob");
                } catch (...) { ++failed; continue; }
                const size_t n = ++done;
                if (n % 1024 == 0) {
                    std::printf("  %zu / %zu experts\n", n, tasks.size());
                    std::fflush(stdout);
                }
            }
        });
    }
    for (std::thread& t : pool) t.join();
    if (failed) die(std::to_string(failed.load()) + " expert(s) failed");
    if (fsync(out_fd) != 0) die("fsync: " + std::string(std::strerror(errno)));
    close(out_fd);

    // ---- the engine's table: contiguous layer offsets, IQ4_NL down, the original GGUF offsets kept for provenance
    {
        const std::string path = out_dir + "/native_experts.txt";
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) die("cannot write " + path);
        std::fprintf(f, "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                        "[shard] (n_expert %lld, total %llu; requant_experts: downs IQ4_NL; experts.bin beside this "
                        "table)\n", (long long) n_expert, (unsigned long long) total);
        for (int64_t i = 0; i < layers; ++i) {
            const Row& r = rows[(size_t) i];
            std::fprintf(f, "%d %d %d %llu %llu %llu %llu %llu\n", r.layer, r.gu, T_OUT,
                         (unsigned long long) layer_off[(size_t) i], (unsigned long long) blob_out[(size_t) i],
                         r.gate_off, r.up_off, r.down_off);
        }
        std::fclose(f);
    }

    // ---- self-check: sample rows, compare the source and the written weight values
    if (checks > 0) {
        std::printf("self-check: %d sampled rows\n", checks);
        const int out_fd_chk = open(out_bin.c_str(), O_RDONLY);
        if (out_fd_chk < 0) die("cannot reopen " + out_bin);
        double worst = 0, sum = 0;
        int n = 0;
        std::vector<float> a((size_t) down_values), b((size_t) down_values);
        std::vector<uint8_t> raw;
        for (int k = 0; k < checks; ++k) {
            const int64_t l = (int64_t) ((uint64_t) k * 7919u % (uint64_t) layers);
            const int64_t e = (int64_t) ((uint64_t) k * 104729u % (uint64_t) n_expert);
            const int64_t row = (int64_t) ((uint64_t) k * 15485863u % (uint64_t) H);
            const Row& r = rows[(size_t) l];
            const uint64_t d_in_bytes = row_bytes(r.d, (int64_t) down_values);
            const size_t row_in = (size_t) (FF / ggml_blck_size((enum ggml_type) r.d)) *
                                  (size_t) ggml_type_size((enum ggml_type) r.d);
            const size_t row_out = (size_t) (FF / 32) * (size_t) ggml_type_size(GGML_TYPE_IQ4_NL);
            const uint64_t base_in = r.down_off + (unsigned long long) e * d_in_bytes + (unsigned long long) row * row_in;
            const uint64_t base_out = layer_off[(size_t) l] + (unsigned long long) e * blob_out[(size_t) l] +
                                      2 * row_bytes(r.gu, (int64_t) gu_values) + (unsigned long long) row * row_out;
            raw.resize(row_in);
            full_read(in_fd, raw.data(), raw.size(), base_in, "check source");
            dequant_for(r.d)(raw.data(), a.data(), FF);
            raw.resize(row_out);
            full_read(out_fd_chk, raw.data(), raw.size(), base_out, "check output");
            dequantize_row_iq4_nl((const block_iq4_nl*) raw.data(), b.data(), FF);
            double num = 0, den = 0;
            for (int64_t i = 0; i < FF; ++i) { const double d0 = (double) a[(size_t) i] - b[(size_t) i];
                                               num += d0 * d0; den += (double) a[(size_t) i] * a[(size_t) i]; }
            const double rel = std::sqrt(num / (den > 1e-12 ? den : 1.0));
            worst = std::max(worst, rel); sum += rel; ++n;
            std::printf("  L%lld e%lld row%lld rel rms %.4f\n", (long long) l, (long long) e, (long long) row, rel);
        }
        std::printf("self-check: mean rel rms %.4f, worst %.4f over %d rows\n", sum / std::max(n, 1), worst, n);
        close(out_fd_chk);
    }
    close(in_fd);
    std::printf("done: %s (%llu B) + native_experts.txt\n", out_bin.c_str(), (unsigned long long) total);
    return 0;
}