// Standalone on-demand image encoder for Qwen4's mmproj (docs/vision.md).
// It runs on the CPU from the mapped GGUF and exits after each encode, so the weights are unloaded before the
// engine's prefill starts: the server (server/images.py) spawns this per image and reads raw float rows.
//
//   ink-vision --mmproj PATH [--threads N] info
//   ink-vision --mmproj PATH [--threads N] encode W H
//
// info prints `patch merge n_out`; encode reads W*H*3 raw RGB bytes from stdin and writes n_tokens*n_out float32 rows.
#include "vision.h"

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string mmproj;
    int threads = 0;
    std::string cmd;
    int w = 0, h = 0;
    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        if (!std::strcmp(a, "--mmproj") && i + 1 < argc) mmproj = argv[++i];
        else if (!std::strcmp(a, "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(a, "encode") && i + 2 < argc) { cmd = "encode"; w = std::atoi(argv[++i]); h = std::atoi(argv[++i]); }
        else if (!std::strcmp(a, "info")) cmd = "info";
        else { std::fprintf(stderr, "usage: ink-vision --mmproj PATH [--threads N] info | encode W H\n"); return 2; }
    }
    if (mmproj.empty() || cmd.empty()) {
        std::fprintf(stderr, "usage: ink-vision --mmproj PATH [--threads N] info | encode W H\n");
        return 2;
    }
    try {
        ink::vision::Encoder enc(mmproj, threads);
        if (cmd == "info") {
            std::printf("%d %d %d\n", enc.patch(), enc.merge(), enc.n_out());
            return 0;
        }
        const int side = enc.patch() * enc.merge();
        if (w <= 0 || h <= 0 || w % side || h % side) {
            std::fprintf(stderr, "encode: %d x %d is not a multiple of %d\n", w, h, side);
            return 2;
        }
        const size_t in_n = (size_t) w * (size_t) h * 3;
        std::vector<uint8_t> rgb(in_n);
        if (std::fread(rgb.data(), 1, in_n, stdin) != in_n) {
            std::fprintf(stderr, "encode: short RGB input\n");
            return 2;
        }
        const int n = enc.n_tokens(w, h);
        std::vector<float> out((size_t) n * enc.n_out());
        enc.encode(rgb.data(), w, h, out.data());
        if (std::fwrite(out.data(), sizeof(float), out.size(), stdout) != out.size()) {
            std::fprintf(stderr, "encode: short output write\n");
            return 2;
        }
        if (std::fflush(stdout) != 0) {
            std::fprintf(stderr, "encode: output flush failed\n");
            return 2;
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
