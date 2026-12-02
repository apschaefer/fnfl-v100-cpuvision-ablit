// M2 spike harness (2026-11-30): run the ggml-graph host encoder against FNFL's own FP64 oracle on the
// real projector file, stage by stage, and time it. Host-only: no CUDA, no engine, no restart.
//   fnfl-host-vision-test MMPROJ THREADS [--no-ref] [--ref-always] [--stages] [--no-rope] [--gelu NAME] IMAGE...
// VISH: the host projector's parity harness. The graphs here are the ones --fnfl-vision-host runs; the gate is
// fn/vision/vision_ref.cpp's FP64 oracle stage by stage, plus the block-range chain against the whole graph.
// --gelu is compile-time (FNG_GGML_GELU_OP), so a variant is a second build, not a flag.
// --gelu is compile-time (FNG_GGML_GELU_OP), so a variant is a second build, not a flag.
#include "fn/vision/host_encode.h"
#include "fn/vision/host_affinity.h"  // --cpus: the same placement code the engine runs
#include "fn/vision/image.h"
#include "fn/vision/profile.h"
#include "fn/vision/vision_ref.h"
#include "fn/vision/weights.h"
#include "fn/vision/host_vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#if defined(FNG_GGML_GELU_OP)
#define GELU_NAME "GGML_UNARY_OP_GELU"
#else
#define GELU_NAME "unset"
#endif

using namespace fn::vision;
using namespace fn::vision::host;

namespace {

using clk = std::chrono::high_resolution_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

std::vector<uint8_t> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// distance in the terms the design gates are written in, plus the row that got worst
struct dist {
    double max_abs = 0, gmax = 0, mean_rel = 0, rel_l2 = 0;
    int    worst = -1;
};

dist compare(const float * got, const double * ref, size_t rows, int cols) {
    dist d;
    double num = 0, den = 0, worst_rel = -1.0;
    for (size_t r = 0; r < rows; ++r) {
        const float  * a = got + r * size_t(cols);
        const double * b = ref + r * size_t(cols);
        double         rn = 0, rd = 0;
        for (int c = 0; c < cols; ++c) {
            const double dv = double(a[c]) - b[c];
            d.max_abs = std::max(d.max_abs, std::fabs(dv));
            d.gmax    = std::max(d.gmax, std::fabs(b[c]));
            rn += dv * dv;
            rd += b[c] * b[c];
        }
        num += rn;
        den += rd;
        const double rel = rd > 0 ? std::sqrt(rn / rd) : std::sqrt(rn);
        d.mean_rel += rel;
        if (rel > worst_rel) {
            worst_rel = rel;
            d.worst   = int(r);
        }
    }
    d.mean_rel /= double(std::max<size_t>(1, rows));
    d.rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return d;
}

// FNFL's own tolerances for its CUDA kernels (fn/vision/vision_test.h:8-14), quoted so a result is read
// against the bar the fork publishes for its own device path rather than against a number invented here.
void report(const char * stage, const dist & d, double bar) {
    std::printf("      %-14s max abs %.3e | rel L2 %.3e | mean rel %.3e | max|ref| %.1f | bar %.1e | %s\n", stage,
                d.max_abs, d.rel_l2, d.mean_rel, d.gmax, bar, d.max_abs <= bar ? "PASS" : "FAIL");
}

// FNFL's per-stage bars are max-abs on stages whose values are O(1). For the deep chain and the encoder
// output it publishes RELATIVE bars instead - whole encoder against FP64: max rel L2 <= 2e-2, mean <=
// 5e-3 - so gating a chain whose values reach 9,159 on a 2e-2 absolute number measures the wrong thing.
void report_rel(const char * stage, const dist & d, double rel_bar, double mean_bar) {
    std::printf("      %-20s max abs %.3e | rel L2 %.3e | mean rel %.3e | max|ref| %.1f | rel bar %.1e/%.1e | %s\n",
                stage, d.max_abs, d.rel_l2, d.mean_rel, d.gmax, rel_bar, mean_bar,
                (d.rel_l2 <= rel_bar && d.mean_rel <= mean_bar) ? "PASS" : "FAIL");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MMPROJ THREADS [--weights f32|f16] [--cpus N] [--chunk N] [--no-ref] [--ref-always] [--stages] [--no-rope] IMAGE...\n",
                     argv[0]);
        return 2;
    }
    const std::string mmproj = argv[1];
    const int         threads = std::atoi(argv[2]);
    bool              do_ref = true, ref_always = false, stages = false;
    int               rope_mode = 0;
    bool              weights_f16 = false;
    int               cpus = 0, chunk = 9;   // --cpus 0 leaves placement alone; --chunk 9 = three graphs
    std::vector<std::string> images;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-ref") {
            do_ref = false;
        } else if (a == "--ref-always") {
            ref_always = true;
        } else if (a == "--stages") {
            stages = true;
        } else if (a == "--no-rope") {
            rope_mode = 1;
        } else if (a == "--weights" && i + 1 < argc) {
            weights_f16 = argv[++i] == std::string("f16");
        } else if (a == "--cpus" && i + 1 < argc) {
            cpus = std::atoi(argv[++i]);
        } else if (a == "--chunk" && i + 1 < argc) {
            chunk = std::atoi(argv[++i]);
        } else {
            images.push_back(a);
        }
    }
    if (chunk < 1 || chunk > blocks) {
        std::fprintf(stderr, "--chunk is 1..%d\n", blocks);
        return 2;
    }

    std::string err;
    auto        t_start = clk::now();
    host_weights hw;
    if (!load_host(mmproj, hw, err)) {
        std::fprintf(stderr, "load_host failed: %s\n", err.c_str());
        return 1;
    }
    enc_weights fw;
    if (!convert_weights(hw, fw, err, weights_f16)) {
        std::fprintf(stderr, "convert_weights failed: %s\n", err.c_str());
        return 1;
    }
    const double eps = (hw.profile >= 0 && hw.profile < n_vision_profiles)
                           ? double(vision_profiles[hw.profile].eps)
                           : 1e-6;
    std::printf("ggml %s | gelu op %s | threads %d | weights %s | eps %.1e | blocks loaded %zu | weights ready in %.0f ms\n",
                fng_version(), GELU_NAME, threads, weights_f16 ? "f16" : "f32", eps, fw.blk.size(),
                ms_since(t_start));
    // What the half-width operands cost, straight from the conversion the load just did. The engine prints the
    // same numbers in its banner; here they sit next to the parity result they are meant to explain.
    if (fw.f16) {
        std::printf("conversion: moves %.1e of the converted weights' own energy, worst single weight %.1e, "
                    "%zu of %zu over 1e-3, %zu below F16 smallest normal\n",
                    fw.conv_rel_l2, fw.conv_worst, fw.conv_over, fw.conv_n, fw.conv_tiny);
    }

    // --cpus: confine this thread for the rest of the run, which is the same scope the engine opens per slice.
    // The masks printed at the end are then the masks the encode actually ran under, not the ones it was
    // restored to afterwards. Worker threads inherit this thread's mask when the OpenMP team starts.
    std::string      aff_note;
    std::vector<int> aff_places;
    if (cpus > 0) {
        request_cores(cpus, aff_note, aff_places);
    }
    fn::vision::host::core_scope aff(cpus, aff_places);
    if (cpus > 0) {
        std::printf("placement requested: %s\n", aff_note.c_str());
        std::printf("placement applied:   %s\n", aff.note().c_str());
    }

    fng_enc_t enc = fng_enc_create(threads);
    if (!enc) {
        std::fprintf(stderr, "fng_enc_create failed\n");
        return 1;
    }

    limits lim;
    for (const std::string & path : images) {
        const std::vector<uint8_t> bytes = read_file(path);
        if (bytes.empty()) {
            std::fprintf(stderr, "%s: no bytes\n", path.c_str());
            return 1;
        }
        prepared img;
        if (const status st = prepare(bytes.data(), bytes.size(), lim, img); st != status::ok) {
            std::fprintf(stderr, "%s: prepare: %s\n", path.c_str(), status_text(st));
            return 1;
        }
        const int32_t P = img.gw * img.gh, tok = P / 4;

        vit_tables tb;
        if (!build_tables(fw, img, tb, err)) {
            std::fprintf(stderr, "%s: build_tables: %s\n", path.c_str(), err.c_str());
            return 1;
        }

        auto        t0 = clk::now();
        vit_graph full = vit_build(enc, fw, eps, img.gw, img.gh, VIT_FULL, rope_mode, err);
        const double build_ms = ms_since(t0);
        if (!full.g) {
            std::fprintf(stderr, "%s: vit_build(full): %s\n", path.c_str(), err.c_str());
            return 1;
        }
        t0 = clk::now();
        const float * out = nullptr;
        if (!vit_run(full, img, tb, &out, err)) {
            std::fprintf(stderr, "%s: full encode: %s\n", path.c_str(), err.c_str());
            return 1;
        }
        const double cold_ms = ms_since(t0);
        t0                   = clk::now();
        if (!vit_run(full, img, tb, &out, err)) {
            std::fprintf(stderr, "%s: full encode (warm): %s\n", path.c_str(), err.c_str());
            return 1;
        }
        const double warm_ms = ms_since(t0);
        std::vector<float> mine(out, out + size_t(tok) * out_width);

        std::printf("%-24s %dx%d -> %d patches, %d image tokens | nodes %d, reserved %.1f MiB | build %.0f ms | "
                    "encode %.0f ms (warm %.0f ms)%s\n",
                    path.c_str(), img.size.w, img.size.h, P, tok, full.nodes, double(full.bytes) / (1024.0 * 1024.0),
                    build_ms, cold_ms, warm_ms, rope_mode == 1 ? " [rope OFF]" : "");
        // A graph that stopped building early is still a graph: without this, a truncated encoder prints
        // as a wrong-number failure instead of the API rejection it is. 27 blocks with the rope path is
        // ~1.2k nodes, so anything much smaller means the build bailed.
        if (!err.empty() || full.nodes < 1000) {
            std::printf("      BUILD INCOMPLETE: nodes=%d ending at op %s | bench: %s | ggml: %s\n", full.nodes,
                        fng_g_out_op(full.g), err.c_str(), fng_enc_error(enc));
        }

        const bool want_ref = do_ref && (ref_always || P <= 2000);
        // Stages are their own question: they use the oracle's patch_embed and block chain, not
        // ref::encoder, so --no-ref must not suppress them.
        if (stages) {
            std::vector<double> pos = ref::pos_resize(hw.pos, img.gw, img.gh);
            std::vector<double> cur = ref::patch_embed(img.rows.data(), P, hw.patch, hw.patch_b, pos);
            vit_graph emb = vit_build(enc, fw, eps, img.gw, img.gh, VIT_EMBED, rope_mode, err);
            if (emb.g) {
                std::printf("      [embed graph: %d nodes, ends at %s]\n", emb.nodes, fng_g_out_op(emb.g));
                const float * eo = nullptr;
                if (vit_run(emb, img, tb, &eo, err)) {
                    report("patch_embed", compare(eo, cur.data(), size_t(P), width), 1e-5);
                } else {
                    std::printf("      patch_embed graph: %s\n", err.c_str());
                }
                vit_free(emb);
            }
            // Inside block 0, in two steps: qkv alone (pre-rotary, so rope cannot excuse it) against the
            // oracle's own layernorm + BF16 product, then the finished block against ref::block. A
            // layout error in the qkv view strides shows up in the first of these and nowhere else.
            const int32_t       qkvw = int32_t(3 * width);
            const int32_t       nh = 16, dh = 72;          // profile: 16 heads of 72, and 16*72 == width
            std::vector<double> ln, qk;
            vit_graph q1 = vit_build(enc, fw, eps, img.gw, img.gh, VIT_QKV, rope_mode, err);
            if (q1.g) {
                std::printf("      [block 0 qkv graph: %d nodes, ends at %s]\n", q1.nodes, fng_g_out_op(q1.g));
                const float * qo = nullptr;
                if (vit_run(q1, img, tb, &qo, err)) {
                    ln = ref::layernorm(cur, P, width, hw.blk[0].ln1_w, hw.blk[0].ln1_b, eps);
                    qk = ref::product(ln, P, width, hw.blk[0].qkv, qkvw, hw.blk[0].qkv_b, threads);
                    report("block 0 qkv", compare(qo, qk.data(), size_t(P), qkvw), 1e-3);
                } else {
                    std::printf("      qkv graph: %s\n", err.c_str());
                }
                vit_free(q1);
            }
            // The arbitration stage: split the oracle's own qkv into heads, rotary it with the oracle's own
            // rope, attend with the oracle's own attention, then rejoin heads in the layout my graph assumes
            // and project. If this passes, rope pairing and assumption A1 are both right and the bug is in
            // the FFN; if it fails, the two flagged assumptions are on trial. With --no-rope the oracle skips
            // rotary too, which leaves A1 standing on its own.
            if (!qk.empty()) {
                const std::vector<double> pre = cur;                          // the block's input
                std::vector<double>       att(size_t(P) * width);
                std::vector<double>       qh(size_t(P) * dh), kh(size_t(P) * dh), vh(size_t(P) * dh),
                                          ah(size_t(P) * dh);
                for (int32_t h = 0; h < nh; ++h) {
                    for (int32_t p = 0; p < P; ++p) {
                        const size_t base = size_t(p) * qkvw + size_t(h) * dh;
                        for (int32_t d = 0; d < dh; ++d) {
                            qh[size_t(p) * dh + d] = qk[base + d];
                            kh[size_t(p) * dh + d] = qk[base + width + d];
                            vh[size_t(p) * dh + d] = qk[base + 2 * width + d];
                        }
                    }
                    if (rope_mode == 0) {
                        for (int32_t p = 0; p < P; ++p) {
                            const int32_t g = p / 4, s = p % 4;
                            const int32_t gx = 2 * (g % (img.gw / 2)) + s % 2, gy = 2 * (g / (img.gw / 2)) + s / 2;
                            ref::rope(qh.data() + size_t(p) * dh, gy, gx);
                            ref::rope(kh.data() + size_t(p) * dh, gy, gx);
                        }
                    }
                    ref::attention(qh.data(), kh.data(), vh.data(), P, ah.data());
                    for (int32_t p = 0; p < P; ++p) {
                        for (int32_t d = 0; d < dh; ++d) {
                            att[size_t(p) * width + size_t(h) * dh + d] = ah[size_t(p) * dh + d];
                        }
                    }
                }
                std::vector<double> ao = ref::product(att, P, width, hw.blk[0].o, width, hw.blk[0].o_b, threads);
                for (size_t i = 0; i < ao.size(); ++i) {
                    ao[i] += pre[i];
                }
                vit_graph at = vit_build(enc, fw, eps, img.gw, img.gh, VIT_ATTN, rope_mode, err);
                if (at.g) {
                    std::printf("      [block 0 attention graph: %d nodes, ends at %s]\n", at.nodes,
                                fng_g_out_op(at.g));
                    const float * ao_o = nullptr;
                    if (vit_run(at, img, tb, &ao_o, err)) {
                        report("block 0 attention", compare(ao_o, ao.data(), size_t(P), width), 4e-3);
                    } else {
                        std::printf("      attention graph: %s\n", err.c_str());
                    }
                    vit_free(at);
                }
            }
            ref::block(hw.blk[0], cur, img.gw, img.gh, eps, threads);
            vit_graph b1 = vit_build(enc, fw, eps, img.gw, img.gh, VIT_BLOCK1, rope_mode, err);
            if (b1.g) {
                std::printf("      [block 0 graph: %d nodes, ends at %s]\n", b1.nodes, fng_g_out_op(b1.g));
                const float * b1o = nullptr;
                if (vit_run(b1, img, tb, &b1o, err)) {
                    report("block 0", compare(b1o, cur.data(), size_t(P), width), 5e-3);
                } else {
                    std::printf("      block 0 graph: %s\n", err.c_str());
                }
                vit_free(b1);
            }
            for (int32_t b = 1; b < blocks; ++b) {
                ref::block(hw.blk[size_t(b)], cur, img.gw, img.gh, eps, threads);
            }
            vit_graph bl = vit_build(enc, fw, eps, img.gw, img.gh, VIT_BLOCKS, rope_mode, err);
            if (bl.g) {
                std::printf("      [blocks graph: %d nodes, ends at %s]\n", bl.nodes, fng_g_out_op(bl.g));
                const float * bo2 = nullptr;
                if (vit_run(bl, img, tb, &bo2, err)) {
                    // the bar here is the whole 27-block chain, so it is the synthetic-block bar scaled by
                    // nothing: quote the encoder-wide bar and say so rather than inventing one.
                    report_rel("27 blocks", compare(bo2, cur.data(), size_t(P), width), 2e-2, 5e-3);
                } else {
                    std::printf("      blocks graph: %s\n", err.c_str());
                }
                vit_free(bl);
            }
        }

        // The engine's path, gated against the graph above rather than against the oracle: patch embed, then
        // block ranges chained through the residual, then the merger alone - exactly what
        // vision_service::advance_host runs out of a per-step budget. Same weights, same ops, so the two must
        // agree to rounding: a drift in the range builder fails here instead of in a live read.
        {
            const int32_t   step = chunk;
            std::vector<float>  res(size_t(P) * size_t(width));
            std::vector<double> want(size_t(tok) * size_t(out_width));
            const float *       whole = static_cast<const float *>(fng_g_out(full.g));
            for (size_t i = 0; i < want.size(); ++i) {
                want[i] = double(whole[i]);
            }
            bool          good = true;
            vit_graph     emb  = vit_build(enc, fw, eps, img.gw, img.gh, VIT_EMBED, rope_mode, err);
            const float * eo   = nullptr;
            good = emb.g != nullptr && vit_run(emb, img, tb, &eo, err);
            if (good) {
                std::memcpy(res.data(), eo, res.size() * sizeof(float));
            }
            for (int32_t c = 0; good && c * step < blocks; ++c) {
                const int32_t lo = c * step, hi = std::min(blocks, (c + 1) * step);
                vit_graph     rg = vit_build_range(enc, fw, eps, img.gw, img.gh, lo, hi, err);
                const float * ro = nullptr;
                good             = rg.g != nullptr && vit_run_range(rg, res.data(), tb, &ro, err);
                if (good) {
                    std::memcpy(res.data(), ro, res.size() * sizeof(float));
                }
                vit_free(rg);
            }
            vit_graph     mg = vit_build_range(enc, fw, eps, img.gw, img.gh, -2, -2, err);
            const float * mo = nullptr;
            good             = good && mg.g != nullptr && vit_run_range(mg, res.data(), tb, &mo, err);
            if (good) {
                report("range chain (the engine's path)", compare(mo, want.data(), size_t(tok), out_width), 1e-4);
            } else {
                std::printf("      range chain: %s\n", err.c_str());
            }
            vit_free(emb);
            vit_free(mg);
        }

        if (!want_ref) {
            std::printf("      final oracle skipped (%d patches; FP64 reference costs minutes at this size)\n", P);
            vit_free(full);
            continue;
        }
        t0                  = clk::now();
        const std::vector<double> ref = ref::encoder(hw, img, threads);
        const double              ref_ms = ms_since(t0);
        dist d = compare(mine.data(), ref.data(), size_t(tok), out_width);
        std::printf("      oracle %8.0f ms (%.0fx ggml warm) | worst token %d\n", ref_ms, ref_ms / warm_ms, d.worst);
        report_rel("full encoder", d, 2e-2, 5e-3);
        vit_free(full);
    }

    fng_enc_destroy(enc);
    // --cpus verification: the encoding thread's own mask read back while confined, then every thread's mask in
    // this process. Worker rows that still read the full range are the OpenMP runtime ignoring placement --
    // which is the failure mode that made an OMP_PLACES-based version of this knob measure inert.
    if (cpus > 0) {
        std::printf("placement observed (--cpus %d asked): encoding thread: %s\n", cpus, aff.observed().c_str());
        for (const auto & m : observed_masks()) {
            std::printf("  allowed: %s\n", m.c_str());
        }
    }
    std::printf("done in %.1f s\n", ms_since(t_start) / 1000.0);
    return 0;
}
