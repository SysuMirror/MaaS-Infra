// omni_plugin_main.cpp - resident modality plugin worker for MiniCPM-o 5.5 (vision/audio encoders -> MME1).
#include "omni_plugin.h"
#include "tts_engine.h"
#include "mme1.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <fstream>
#include <chrono>

using strata::minicpmo::plugin::AudioEncoder;
using strata::minicpmo::plugin::EncodeResult;
using strata::minicpmo::plugin::VisionEncoder;

namespace {

bool parse_enc(const std::string& line, std::string& in, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    in = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !in.empty() && !out.empty();
}

int run_vision(int argc, char** argv, int start) {
    std::string mmproj, once_in, once_out;
    bool gpu = false, once = false;
    int threads = 4, max_slices = 9, verbosity = 2;
    for (int i = start; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--cpu") gpu = false;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-slices") max_slices = std::atoi(next().c_str());
        else if (a == "--verbosity") verbosity = std::atoi(next().c_str());
        else if (a == "--once") {
            once = true;
            if (i + 2 >= argc) { std::fprintf(stderr, "--once needs <image> <out.mme>\n"); return 2; }
            once_in = argv[++i];
            once_out = argv[++i];
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty()) { std::fprintf(stderr, "usage: strata-omni-plugin vision --mmproj <gguf> [--gpu] [--threads N] [--max-slices N] [--once <img> <out.mme>]\n"); return 2; }
    VisionEncoder enc(mmproj, gpu, threads, verbosity);
    if (!enc.ok()) { std::fprintf(stderr, "vision init failed: %s\n", enc.error().c_str()); return 1; }
    if (once) {
        EncodeResult res;
        std::string err;
        if (!enc.encode_to_mme1(once_in, once_out, max_slices, res, err)) {
            std::fprintf(stderr, "encode failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("OK %d %d %d %.0f %dx%d canvas=%dx%d\n", res.n_chunks, res.n_tokens, res.n_embd, res.ms,
                    res.grid_h, res.grid_w, res.canvas_h, res.canvas_w);
        return 0;
    }
    std::printf("READY %d vision\n", enc.n_embd());
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (line.rfind("SETMAX ", 0) == 0) {
            const int v = std::atoi(line.c_str() + 7);
            if (v >= 1) max_slices = v;
            std::printf("OK %d\n", max_slices);
            std::fflush(stdout);
            continue;
        }
        std::string in, out;
        if (!parse_enc(line, in, out)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        EncodeResult res;
        std::string err;
        if (!enc.encode_to_mme1(in, out, max_slices, res, err)) {
            std::printf("ERR %s\n", err.c_str());
        } else {
            std::printf("OK %d %d %d %.0f %dx%d canvas=%dx%d\n", res.n_chunks, res.n_tokens, res.n_embd, res.ms,
                        res.grid_h, res.grid_w, res.canvas_h, res.canvas_w);
        }
        std::fflush(stdout);
    }
    return 0;
}

int run_audio(int argc, char** argv, int start) {
    std::string audio_gguf, once_in, once_out;
    bool gpu = false, once = false;
    int threads = 4, verbosity = 2;
    for (int i = start; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--audio") audio_gguf = next();
        else if (a == "--mmproj") audio_gguf = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--cpu") gpu = false;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--verbosity") verbosity = std::atoi(next().c_str());
        else if (a == "--once") {
            once = true;
            if (i + 2 >= argc) { std::fprintf(stderr, "--once needs <wav> <out.mme>\n"); return 2; }
            once_in = argv[++i];
            once_out = argv[++i];
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (audio_gguf.empty()) { std::fprintf(stderr, "usage: strata-omni-plugin audio --audio <gguf> [--gpu] [--threads N] [--once <wav> <out.mme>]\n"); return 2; }
    AudioEncoder enc(audio_gguf, gpu, threads, verbosity);
    if (!enc.ok()) { std::fprintf(stderr, "audio init failed: %s\n", enc.error().c_str()); return 1; }
    if (once) {
        EncodeResult res;
        std::string err;
        if (!enc.encode_to_mme1(once_in, once_out, res, err)) {
            std::fprintf(stderr, "encode failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("OK %d %.0f\n", res.n_tokens, res.ms);
        return 0;
    }
    std::printf("READY %d audio\n", enc.n_embd());
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string in, out;
        if (!parse_enc(line, in, out)) { std::printf("ERR expected: ENC <wav> <output>\n"); std::fflush(stdout); continue; }
        EncodeResult res;
        std::string err;
        if (!enc.encode_to_mme1(in, out, res, err)) {
            std::printf("ERR %s\n", err.c_str());
        } else {
            std::printf("OK %d %.0f\n", res.n_tokens, res.ms);
        }
        std::fflush(stdout);
    }
    return 0;
}


// HID1 stream: int32 'HID1', int32 version=1, int32 n_embd, then repeated [int32 token, n_embd floats].
static bool read_hid1(const std::string& path, int& n_embd, std::vector<int32_t>& tokens,
                      std::vector<float>& hidden, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    int32_t hdr[3];
    if (!f.read((char*) hdr, sizeof hdr)) { err = "short HID1 header"; return false; }
    if (hdr[0] != 0x31444948 || hdr[1] != 1 || hdr[2] <= 0) { err = "bad HID1 header"; return false; }
    n_embd = hdr[2];
    tokens.clear(); hidden.clear();
    for (;;) {
        int32_t tok;
        if (!f.read((char*) &tok, sizeof tok)) break;
        std::vector<float> row((size_t) n_embd);
        if (!f.read((char*) row.data(), (std::streamsize) row.size() * 4)) { err = "short HID1 payload"; return false; }
        tokens.push_back(tok);
        hidden.insert(hidden.end(), row.begin(), row.end());
    }
    return true;  // empty HID1 is valid (duplex end-of-turn flush has no new text tokens)
}

int run_tts(int argc, char** argv, int start) {
    strata::minicpmo::plugin::TtsOptions opt;
    bool once = false;
    std::string once_hid, once_wav, once_tokens;
    int64_t seed = 42;
    std::string token2wav_dir = "/shared/weights/MiniCPM-o-5_5-gguf/token2wav-gguf";
    for (int i = start; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--tts") opt.tts_gguf = next();
        else if (a == "--projector") opt.projector_gguf = next();
        else if (a == "--token2wav-dir") token2wav_dir = next();
        else if (a == "--gpu") opt.use_gpu = true;
        else if (a == "--cpu") opt.use_gpu = false;
        else if (a == "--threads") opt.n_threads = std::atoi(next().c_str());
        else if (a == "--seed") seed = std::atoll(next().c_str());
        else if (a == "--max-audio-tokens") opt.max_audio_tokens = std::atoi(next().c_str());
        else if (a == "--greedy") opt.greedy = true;
        else if (a == "--once") {
            once = true;
            if (i + 2 >= argc) { std::fprintf(stderr, "--once needs <hidden.hid> <out.wav>\n"); return 2; }
            once_hid = argv[++i];
            once_wav = argv[++i];
        } else if (a == "--token-types") {
            // reserved for filtered token handling; the HID1 file is already filtered by the caller
            (void) next();
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (opt.tts_gguf.empty()) { std::fprintf(stderr, "usage: strata-omni-plugin tts --tts <gguf> [--projector <gguf>] [--token2wav-dir <dir>] [--gpu] [--once <hidden.hid> <out.wav>]\n"); return 2; }
    opt.token2wav_dir = token2wav_dir;
    strata::minicpmo::plugin::TtsEngine tts(opt);
    if (!tts.ok()) { std::fprintf(stderr, "tts init failed: %s\n", tts.error().c_str()); return 1; }
    auto do_one = [&](const std::string& hid, const std::string& wav, int64_t sd) -> int {
        int ne = 0;
        std::vector<int32_t> toks;
        std::vector<float> hidden;
        std::string err;
        if (!read_hid1(hid, ne, toks, hidden, err) || toks.empty()) {
            std::printf("ERR %s\n", err.empty() ? "HID1 has no records" : err.c_str());
            std::fflush(stdout); return 1;
        }
        strata::minicpmo::plugin::TtsResult res;
        const auto t0 = std::chrono::steady_clock::now();
        if (!tts.synthesize(toks, hidden, ne, wav, (uint64_t) sd, res, err)) {
            std::printf("ERR %s\n", err.c_str()); std::fflush(stdout); return 1;
        }
        const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("OK %d %d %d %.0f %.0f %.0f\n", res.n_text_tokens, res.n_audio_tokens, res.n_samples,
                    res.talker_ms, res.t2w_ms, total_ms);
        std::fflush(stdout);
        return 0;
    };
    if (once) return do_one(once_hid, once_wav, seed);
    std::printf("READY 768 tts\n");
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (line.rfind("TSB ", 0) == 0) {   // TSB <duplex|simplex> <seed>: begin a streaming TTS turn
            std::istringstream ss(line.substr(4));
            std::string mode;
            int64_t sd = seed;
            ss >> mode;
            if (!(ss >> sd)) sd = seed;
            const bool duplex = mode != "simplex";
            std::string err;
            if (!tts.stream_begin(duplex, (uint64_t) sd, err)) {
                std::printf("ERR %s\n", err.c_str());
            } else {
                std::printf("OK %s %lld\n", duplex ? "duplex" : "simplex", (long long) sd);
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("TSA", 0) == 0) {    // abort the streaming turn
            tts.stream_abort();
            std::printf("OK\n");
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("TSU ", 0) == 0) {   // TSU <chunk.hid> <end_of_turn 0|1> <pcm.f32>
            std::istringstream ss(line.substr(4));
            std::string hid, pcm_path;
            int eot = 0;
            if (!(ss >> hid >> eot >> pcm_path)) {
                std::printf("ERR expected: TSU <chunk.hid> <end_of_turn> <pcm.f32>\n");
                std::fflush(stdout);
                continue;
            }
            int ne = 0;
            std::vector<int32_t> toks;
            std::vector<float> hidden;
            std::string err;
            if (!read_hid1(hid, ne, toks, hidden, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            strata::minicpmo::plugin::TtsStreamChunk res;
            std::vector<float> pcm;
            int piece_idx = 0;
            auto on_pcm = [&](const float* data, int64_t n) {
                if (!pcm_path.empty() && n > 0) {
                    const std::string piece = pcm_path + "." + std::to_string(piece_idx) + ".f32";
                    FILE* pf = std::fopen(piece.c_str(), "wb");
                    if (pf) {
                        std::fwrite(data, sizeof(float), (size_t) n, pf);
                        std::fclose(pf);
                        std::printf("PIECE %d %s %lld\n", piece_idx, piece.c_str(), (long long) n);
                        std::fflush(stdout);
                    }
                }
                ++piece_idx;
            };
            if (!tts.stream_chunk(toks, hidden, ne, eot != 0, pcm, res, err, on_pcm)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (!pcm_path.empty()) {
                FILE* pf = std::fopen(pcm_path.c_str(), "wb");
                if (pf) {
                    if (!pcm.empty()) std::fwrite(pcm.data(), sizeof(float), pcm.size(), pf);
                    std::fclose(pf);
                }
            }
            std::printf("OK %d %d %d %.1f\n", res.n_text_tokens, res.n_audio_tokens, res.n_samples, res.ms);
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("TTS ", 0) != 0) { std::printf("ERR expected: TTS <hidden.hid> <out.wav> [seed] | TSB/TSU/TSA\n"); std::fflush(stdout); continue; }
        std::istringstream ss(line.substr(4));
        std::string hid, wav;
        int64_t sd = seed;
        if (!(ss >> hid >> wav)) { std::printf("ERR expected: TTS <hidden.hid> <out.wav> [seed]\n"); std::fflush(stdout); continue; }
        if (!(ss >> sd)) sd = seed;
        if (do_one(hid, wav, sd) != 0) continue;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: strata-omni-plugin <vision|audio|tts> ...\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "vision") return run_vision(argc, argv, 2);
    if (mode == "audio") return run_audio(argc, argv, 2);
    if (mode == "tts") return run_tts(argc, argv, 2);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
