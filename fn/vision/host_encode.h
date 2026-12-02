#pragma once

// M1 spike (2026-11-30): the host half of a CPU vision encoder. The engine already loads every projector tensor into
// host memory (weights.h host_weights) and uploads it to the cards; this is the path that keeps it here. Semantics are
// the oracle's (vision_ref.h), numerics are F32 with OpenBLAS, and nothing here knows CUDA, the slots or the split.

#include "fn/vision/image.h"   // prepared, patch_vals
#include "fn/vision/weights.h"  // host_weights, bf16_f32

#include <cstdint>
#include <string>
#include <vector>

namespace fn::vision::host {

// M1's BLAS spike (host_encode.cpp / m1_bench.cpp) is not part of the build and is not in this header: the
// engine's path is the graphs in host_vision.cpp, and the encoder needs only the weight conversion below.

// the whole file widened to F32 once: 0.85 GiB of BF16 becomes ~1.7 GiB of F32, and every product is a plain sgemm
struct enc_block {
    std::vector<float>   ln1_w, ln1_b, qkv_b, o_b, ln2_w, ln2_b, up_b, down_b;
    std::vector<uint8_t> qkv, o, up, down;  // [n][k] as F32 or as F16, per enc_weights::f16: qkv [3456][1152],
                                           // o [1152][1152], up [4304][1152], down [1152][4304]
};

// The weights the host graphs multiply, widened once at load. f32 is the default and what the encoder has
// always done (0.85 GiB of BF16 becomes ~1.7 GiB of F32, and every product is a plain F32 matmul). f16 keeps
// the six big operands half-width instead -- the projector's BF16 arrays converted to F16, dotted against the
// same F32 activations by ggml's own F16x32 path -- for half the pinned bytes on the box that holds them.
// Bias, LayerNorm gain, the patch embedding and the position table are F32 either way: they are small, and
// the patch kernel and rope read them directly.
struct enc_weights {
    bool f16 = false;  // width of the big matmul operands in `blk`, mm0 and mm2

    // What the width change actually cost, measured over every element of the six converted operands at load.
    // The per-element worst case is not the gate: a weight of 1e-6 legitimately loses relative precision below
    // F16's smallest normal (6.1e-5), where the spacing is fixed at 2^-24, and a projector has thousands of
    // those. The number that says something about the model is the error's share of the weight set's own energy.
    double conv_worst = 0.0;    // largest relative movement of a single weight
    double conv_rel_l2 = 0.0;   // sqrt(sum Δ²) / sqrt(sum w²) over the converted operands
    size_t conv_over = 0;       // weights moved by more than 1e-3 relative
    size_t conv_tiny = 0;       // weights below F16's smallest normal: subnormal spacing is what costs
    size_t conv_n = 0;          // elements measured

    std::vector<float>   patch, patch_b, pos;
    std::vector<enc_block> blk;
    std::vector<float>   post_w, post_b, mm0_b, mm2_b;
    std::vector<uint8_t> mm0, mm2;
};

// f16 == false reproduces the historical widening exactly. With f16, the conversion is checked against its
// own round-trip and refuses anything that loses more than 1e-3 relative, so a broken converter is a load
// error rather than a quiet accuracy hit.
bool convert_weights(const host_weights & w, enc_weights & f, std::string & err, bool f16 = false);

}  // namespace fn::vision::host
