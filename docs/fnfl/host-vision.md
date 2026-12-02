# `--fnfl-vision-host`: putting the projector's encoder on the host CPU (implementation notes, code inline)

## What it is, and why you might want it

`--fnfl-vision-host` is a launch switch for `llama-server`. It makes FNFL do the first half of image
understanding — the vision encoder and projector that turn a picture into the tokens the text model then
reads — on the machine's CPU instead of on the GPUs that run the language model.

The reason to want it is that on a box like mine the scarce resource is the conversation cache, not CPU
time. FNFL places the encoder's weights and its work buffers on **every** card the moment `--mmproj` is
loaded, whether or not a single image is ever sent, and that is about 0.69 GiB a card the KV pool cannot
use. Moving those two allocations into pinned host memory gave back 0.740 GiB and 0.837 GiB on my two
cards — about 4.7 pages of a 21-page pool. In practice that means more conversation alive across slots at
once, fewer `slot N needs K more pages` refusals, and fewer cases where an idle slot's cached prompt has to
be thrown away to make room for somebody else.

The trade is speed and fairness, and it is paid only by requests that carry an image. A 640x480 image takes
about 2 s to encode instead of 42.6 ms; a 1080p screenshot takes about 26 s instead of a quarter of a
second, and while that encode runs the other slots stop generating text. An image is encoded once, when it
first enters a slot's context, so ordinary turns and text-only traffic cost exactly what they did before —
and restarts, compactions and checkpoint restores pay it again for images already in the conversation.
Encoding on the CPU also does not make images cheaper to *hold*: a 1080p screenshot still bills about 2,042
prompt tokens no matter where it was encoded.

Skip it if you are latency-sensitive about images, if your host's RAM is tight (the encoder set is pinned:
the banner reports weights of 422.4 + 442.7 MiB and 274.0 MiB of scratch **per card**), or if your CPU
predates AVX2 plus FMA. It is off by default, and with the flag off the engine is byte-for-byte what it is
today.

What has to change to run image encoding on the host CPU in FNFL `v0.5.0` (`765d857`), with the code inline
and nothing assumed from an attachment: the build inputs, the build recipe, the load-bearing hunks, the
traps I paid a build for, the gates to run before this goes near a running engine, and the numbers a correct
port should hit. Plumbing that follows mechanically from those hunks (CLI strings, help text, includes) is
described rather than pasted, and the file inventory says exactly what is and is not here.

Environment everything below was measured on: Ryzen 7 5800X (AVX2 + FMA, **no AVX-512, no AMX**), 2 ×
Tesla V100-PCIE-32GB (driver 580.196.07, compute 7.0), AlmaLinux 9.8, built from
`nvidia/cuda:12.9.1-devel-ubuntu24.04`, model `ABLIT-IQ3_XXS` + `mmproj-Qwen3.8-Flash-Next-BF16.gguf`,
`-np 3 -c 344064`.

## What it buys, what it costs

| | flag off | flag on |
| --- | --- | --- |
| `nvidia-smi` free per card | 315 / 213 MiB | 1185 / 1183 MiB |
| KV-pool ledger free after engine load | 0.545 / 0.446 GiB | 1.285 / 1.283 GiB |
| encode, 640x480 (300 image tokens) | 42.6 ms | 2,034 ms (8 threads) |
| encode, 1920x1080 | ~250 ms | 26,838 ms (8 threads) |
| neighbour decode while an encode runs | 72.4-75.8 tok/s | 46.0 tok/s |

Freed: **0.740 / 0.837 GiB a card, about 4.7 pages of a 21-page pool.** Paid: the encode's wall clock, and
every other slot's decode while that encode is in flight. Host RAM becomes the binding resource, not VRAM:
the flag-on banner reports weights `422.4 + 442.7 MiB` and scratch `274.0 MiB` **per card** in pinned host
memory, and on my box host `MemAvailable` bottomed at 9.40 GiB about an hour into the soak before
recovering to 14-16 GiB. `--fnfl-vision-host-weights f16` should cut roughly half of the weight set
(`~853 MiB` against `1707 MiB` from operand widths) — that half is arithmetic, not yet a banner reading.

## The gap in the tree

There is no CPU graph path for vision in `v0.5.0`, so this is not a device-selection flag:

- `ggml/` is vendored and stripped of tensor compute — `grep -c ggml_mul_mat ggml/include/ggml.h` returns
  `0`, there is no `ggml/src/ggml-cpu/`, and upstream's `tools/mtmd` is absent from this fork.
- Vision placement is decided by class name in `fn/model/state.cpp:136` (`host_class()`) with the class list
  built at `fn/model/state.cpp:419` (`vision_classes()`), and only `vision staging (VIS1)` is host-capable —
  `fn/loader/run_load.cpp:133-151` (`reserve_vision()`) can borrow only device memory from the other-reader
  arena for vision work. `--mmproj-offload` / `params.mmproj_use_gpu` are parsed by the vendored llama.cpp and
  ignored here, so they are silently inert.
- `fn/vision/vision_ref.{h,cpp}` is FP64 CPU reference code used as a test oracle. It is correct, it is not
  a serving path (49-101 s for a 640x480 image on this box).

So: import a CPU graph backend, and route the two vision classes to it.

## 1. Build input: upstream ggml's CPU backend, renamed into a private namespace

Upstream FNFL ships no Dockerfile, and there is no CPU ggml build in the image, so start from the input:
upstream llama.cpp's `ggml` subtree at commit **`0f72a86`** (project version 1.1.1), packed as
`ggml-0f72a86.tgz` — 4,248,662 B, md5 `4ea9f72acf765c256ca193c4d729d61a`. The import stays under ggml's MIT
licence; renaming its symbols changes nothing about that. Build it CPU-only, static, position independent:

```sh
COPY ggml-0f72a86.tgz /work/ggml.tgz
RUN set -eux; \
    apt-get update && apt-get install -y --no-install-recommends binutils && rm -rf /var/lib/apt/lists/*; \
    mkdir -p /work/ggmlsrc /work/fnflggml/include/fnflggml /work/fnflggml/lib; \
    tar -xzf /work/ggml.tgz -C /work/ggmlsrc --strip-components=1; \
    [ -f /work/ggmlsrc/ggml.pc.in ] || printf 'Name: ggml\nDescription: ggml is a fast tensor library\nURL: https://github.com/ggml-org/llama.cpp\nVersion: @PROJECT_VERSION@\nCflags: -I@ggml_INSTALL_INCLUDEDIR@\nLibs: -L@ggml_INSTALL_LIBDIR@ -lggml\n' > /work/ggmlsrc/ggml.pc.in; \
    cmake -S /work/ggmlsrc -B /work/ggmlbuild -GNinja -DCMAKE_BUILD_TYPE=Release \
          -DBUILD_SHARED_LIBS=OFF -DGGML_STATIC=ON -DGGML_NATIVE=ON -DGGML_LLAMAFILE=ON -DGGML_OPENMP=ON \
          -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON; \
    ninja -C /work/ggmlbuild
```

The two `BUILD_TESTS`/`BUILD_EXAMPLES` flags and the `ggml.pc.in` stub are not decoration: that subtree's own
`CMakeLists.txt` force-sets `GGML_STANDALONE`, which then `add_subdirectory()`s `tests/` and `examples/` the
tarball does not carry — measured as `CMake Error at CMakeLists.txt:317 (add_subdirectory)`. `binutils` is
for `objcopy`, which a slim base image does not ship. `-DGGML_OPENMP=ON` is what makes
`ggml_backend_cpu_set_n_threads` do anything, and you link `gomp` by hand later.

Then rename everything the three archives define, and fail the build if the rename came apart:

```sh
    : > /work/internal.names; \
    for a in libggml libggml-cpu libggml-base; do \
        nm --defined-only /work/ggmlbuild/src/$a.a | awk '/^[0-9a-f]+ [A-Za-z] /{print $3}' >> /work/internal.names; \
    done; \
    sort -u /work/internal.names -o /work/internal.names; \
    for a in libggml libggml-cpu libggml-base; do \
        S=/work/ggmlbuild/src/$a.a; \
        awk '{print $1 " fng_" $1}' /work/internal.names > /work/fnflggml/lib/$a.redef; \
        nm -u "$S" | awk '/^[ \\t]*U /{print $NF}' | grep -Fxf /work/internal.names | awk '{print $1 " fng_" $1}' >> /work/fnflggml/lib/$a.redef || true; \
        sort -u /work/fnflggml/lib/$a.redef -o /work/fnflggml/lib/$a.redef; \
        objcopy --redefine-syms=/work/fnflggml/lib/$a.redef "$S" /work/fnflggml/lib/$a.a; \
    done; \
    left=$(nm --defined-only /work/fnflggml/lib/*.a | awk '$3 ~ /^(ggml|gguf)_/' | wc -l); \
    test "$left" = 0 || { echo "VISH gate: $left unprefixed ggml/gguf definitions survived the rename"; exit 1; }; \
    stray=$(nm -u /work/fnflggml/lib/*.a | awk '/^[ \\t]*U /{print $NF}' | sort -u | grep -Fxf /work/internal.names | wc -l); \
    test "$stray" = 0 || { echo "VISH gate: $stray references inside the archives still name an internal in its unprefixed spelling"; exit 1; }; \
    cp /work/ggmlsrc/include/*.h /work/fnflggml/include/fnflggml/
```

Why prefix at all: the vendored `libggml-base.so.0.24.0` exports **451** `ggml_*`/`gguf_*` definitions, 341
of them shared with the 1.1.1 set, and `ggml_tensor`, `ggml_type` and `ggml_backend_reg` changed layouts
between the two — a mis-bound call is memory corruption, not a link error. `llama-server` links its ggml
statically and imports **0** `ggml_*` symbols dynamically, so in practice the collision surfaces as a
duplicate-definition build failure. Include the imported headers as `fnflggml/...` rather than `ggml/...` for
the same reason: two versions of the same names with different layouts, and the imported one has to win
wherever the host encoder compiles.

Traps in that stage, each measured the hard way:

- The rename set must be every name the three archives **define** between them, not just `^(ggml|gguf)_`.
  Internals like `quantize_row_f8_e4m3_ref` are plain C, and renaming definitions but not callers ends the
  link with `undefined reference to 'quantize_row_f8_e4m3_ref'` from `quants.c.o`.
- `objcopy --prefix-symbols` by itself is wrong: it renames *undefined* references too, including libstdc++'s
  thread-local `__once_callable`, and you get `TLS transition from R_X86_64_TLSGD to R_X86_64_GOTTPOFF
  against 'fng__ZSt15__once_callable'` followed by `failed to set dynamic section sizes: bad value`.
- The `--redefine-syms` map is whitespace-separated `old new`, **not** the `old=new` spelling the same tool's
  CLI uses for `--redefine-sym`; every `=` pair is rejected with "missing new symbol name".
- `awk` in a slim image is usually `mawk`, which treats interval regexes literally — `[0-9a-f]{8,16}` matched
  zero lines where `[0-9a-f]+` matched 2,529.

The consumer side hard-fails if that stage did not run. `fn/CMakeLists.txt`:

```cmake
set(FNFL_GGML_DIR "/work/fnflggml" CACHE PATH "imported ggml: include/ plus lib/libggml*.a (VISH, --fnfl-vision-host)")
foreach(_fnfl_ggml libggml.a libggml-cpu.a libggml-base.a)
    if (NOT EXISTS "${FNFL_GGML_DIR}/lib/${_fnfl_ggml}")
        message(FATAL_ERROR "FNFL: FNFL_GGML_DIR=${FNFL_GGML_DIR} has no lib/${_fnfl_ggml}: build the pinned ggml and prefix it (the Dockerfile's ggml stage)")
    endif()
endforeach()
target_include_directories(fnfl-vision-cpu SYSTEM PRIVATE ${FNFL_GGML_DIR}/include)
target_link_libraries(fnfl-vision-cpu PUBLIC ${FNFL_GGML_DIR}/lib/libggml.a ${FNFL_GGML_DIR}/lib/libggml-cpu.a
                                             ${FNFL_GGML_DIR}/lib/libggml-base.a gomp)
```

One more stage worth copying, because a typo in this corner otherwise costs a 20-minute CUDA build to
notice: a `-fsyntax-only` pass over the host encoder's own sources before `nvcc` sees anything, run from the
tree root with the imported headers ahead of the vendored ones.

```sh
RUN cd /work/fnfl && g++-14 -fsyntax-only -std=c++23 -DGGML_USE_CPU -DGGML_VENDOR='"0f72a86"' -DFNFL_NO_CUDA \
      -I/work/fnfl -I/work/fnflggml/include -I/work/include -I/work/vendor -I/work/vendor/json (the remaining fnfl-vision-cpu flags, minus the archives) \
      fn/vision/host_weights.cpp fn/vision/host_vision.cpp fn/vision/host_affinity.cpp fn/borrowed/ggml/bridge.cpp
```

`-I/work/fnfl` is what makes `#include "fn/vision/host_affinity.h"` resolve. That gate paid for itself first
time: it caught the missing tree-root include, and a source filename carried over from my spike notes that
the shipped layout does not use.

Keep `-DGGML_NATIVE=ON` in mind when reading any perf number below: the binary is compiled for the machine
that built it, so AVX-512 and AMX gains are neither measured nor claimed here.

## 2. The bridge: one CPU backend, weight tensors shared across graphs

`fn/borrowed/ggml/bridge.cpp` and `bridge.h` (new). This is the only place in the fork allowed to know ggml
exists — the header is `extern "C"` behind opaque handles, `fn/vision` never includes `<ggml.h>`, and a ggml
version bump means rebuilding the bridge and re-running the gates rather than auditing the encoder for API
drift. It declares 42 functions, and the header's own comment carries the lifetime rule that matters most:

```c++
//   fng_enc - a backend plus a persistent host-pointer weight arena. One per encoder, lives as long as it does.
//   fng_g   - one graph and one allocation plan for one image geometry. Cache these per patch count:
//             building a 27-block graph and reserving its buffer is not something to redo per encode.

fng_enc_t    fng_enc_create(int threads);              // ggml_backend_cpu_init + set_n_threads
void         fng_enc_destroy(fng_enc_t);   const char * fng_enc_error(fng_enc_t);

// weights: host pointers, wrapped once and shared by every graph this encoder builds (the memo below)
fng_t        fng_w1d(fng_enc_t, int type, int64_t ne0, const void * data, const char * name);
fng_t        fng_w2d(fng_enc_t, int type, int64_t ne0, int64_t ne1, const void * data, const char * name);

// graph for one geometry: begin, build, finish (no op is accepted after finish), run, read the result
fng_g_t      fng_g_begin(fng_enc_t, int max_nodes);    void fng_g_destroy(fng_g_t);
fng_t        fng_g_inp2d(fng_g_t, int type, int64_t ne0, int64_t ne1, const void * data);   // also inp3d
fng_t        fng_g_inp1di(fng_g_t, const int32_t * data, int64_t n);   // rope positions, 4 per position
fng_t        fng_a2d(fng_g_t, int64_t ne0, int64_t ne1);   // F32 activation, plus a4d
fng_t        fng_mul_mat(fng_g_t, fng_t w, fng_t x);       // C = w^T * x, [w.ne0, x.ne1]
             // and: mul sub add concat scale cast cont permute view_3d/4d reshape_2d/4d get_rows,
             //      norm (LayerNorm: mean, var, scale, shift), gelu (tanh form), soft_max,
             //      flash_attn(q, k, v, scale), rope_multi(a, pos, n_dims, s0..s3, mode, freq_base),
             //      cpy(src, dst_view) -- a strided dst is how the rope halves land in one head tensor
int          fng_g_finish(fng_g_t, fng_t out);           // freezes the graph and its allocation plan
int          fng_g_run(fng_g_t);                         // 0 on success
void *       fng_g_out(fng_g_t);                         // F32 result, valid until the next run or destroy
size_t       fng_g_bytes(fng_g_t);   int fng_g_nodes(fng_g_t);   const char * fng_g_out_op(fng_g_t);
int          fng_set_data(fng_t, const void *);
int          fng_type_size(int type);   size_t fng_row_size(int type, int64_t ne);
const char * fng_version(void);                          // "1.1.1 <commit>", so a log line proves what ran
```

`fn/borrowed/ggml/fng_prefix.h` supplies the `fng_` spellings the encoder source uses, so `host_vision.cpp`
reads like ordinary ggml and links against the renamed archives. Threading is the backend's problem: set it
once at create, and OpenMP inside the imported kernels does the rest. `fng_g_bytes`, `fng_g_nodes`, `fng_type_size` and `fng_row_size` are how reserved scratch, node count and the
weight-byte census get reported without instrumenting ggml — the graph and scratch numbers in the Verified
table came from them. One caveat on `fng_version()`: it reports the compiled-in version macros of the imported
ggml, and in our image the commit field comes out `unknown` because we build from a source tar and not a git
tree, so the banner reads `host encoder (1.1.1 unknown, 8 worker threads)`. The version half of that string is
real evidence of what ran; the commit half is only as good as your build.

```c++
+    struct ggml_context * wctx;      // no_alloc; holds weight tensor structs for the encoder's lifetime
+    // Weight tensor structs, keyed by (data, shape, type, rank) rather than allocated per graph that
+    // uses them. A range graph is rebuilt whenever a new image geometry arrives, and each rebuild used
+    // to claim a fresh copy of every weight tensor here: ~360 per image, against an arena sized for
+    // 1024, and a ggml context frees whole, so evicting a graph from the vision cache could never give
+    // them back -- the engine aborted after a handful of encodes with GGML_ASSERT(obj_new). Keying makes
+    // the count a property of the model profile (~250 weights) instead of of how many images were served.
+    std::map<std::tuple<const void *, int64_t, int64_t, int, int>, struct ggml_tensor *> wtensors;
```

```c++
+    auto hit = e->wtensors.find(k);
+    if (hit != e->wtensors.end()) {
+        return hit->second;
+    }
+    struct ggml_tensor * t = rank == 1 ? ggml_new_tensor_1d(e->wctx, type, ne0)
+                                       : ggml_new_tensor_2d(e->wctx, type, ne0, ne1);
+    ...
+    t->data = const_cast<void *>(data);
+    e->wtensors.emplace(k, t);
+    return t;
```

The engine-side crash this fixed reproduced exactly out of process before it was fixed
(`ggml_new_object: not enough space in the context's memory pool (needed 381248, available 380928)`,
`/work/ggmlsrc/src/ggml.c:1841: GGML_ASSERT(obj_new) failed`). Its sibling is the struct's own init:

```c++
+    // Not memset(e, 0, sizeof(*e)): fng_enc_s now owns a std::map, and a map is not a POD --
+    // zeroing its internals leaves a tree whose root looks valid but isn't, so the first find()
+    // segfaults before anything is printed. Assign the plain fields instead.
```

## 3. The host encoder: weights and graph

Where the weights come from, unchanged by this patch: `fn/vision/weights.h` already reads the projector's GGUF
tensor table into host memory (`host_weights`) at load and uploads it to the cards, so no loader or GGUF-reading
code changes — the host encoder uses the host copy that is already there, optionally narrowed, and never asks
for a card.

`fn/vision/host_weights.cpp` converts the projector's BF16 weights once at load, optionally to F16 so the
six large matmul operands are half-width while activations stay F32 (bias, LayerNorm gain, patch embedding
and the position table stay F32). Gate on aggregate error, not on the worst element:

```c++
+    f.conv_rel_l2 = conv.ws2 > 0.0 ? std::sqrt(conv.es2 / conv.ws2) : 0.0;
+    // The aggregate is the gate, and it catches a converter that is wrong outright (a bit-slip lands orders of
+    // magnitude above this bar) without rejecting f16 for the subnormal tail every F16 weight set has.
+    if (f16 && !(f.conv_rel_l2 <= 2e-3)) {
+        err = "host weights: the BF16 -> F16 conversion moves the weight set by more than 2e-3 relative L2";
+        return false;
+    }
```

`fn/vision/host_vision.cpp` ports the encoder block-by-block against `vision_ref.cpp` as the oracle. Four
places where the obvious port is wrong, each one measured:

- **Rope pairing.** mtmd's `build_rope_2d` rotates different pairs than FNFL does. FNFL rotates `(i, i+36)`
  with frequency index `i % 18`, row position for `i < 18` and column otherwise, at base **10000** (see
  `vision_ref.cpp:130-137` and the GPU assert at `fn/vision/kernels.cu:472`) — `1e6` is the text model's
  base, not this one. Build cos/sin yourself instead of calling `ggml_rope_multi`.
- **Rope output must be an op result.** `ggml_build_forward_expand` stops its walk at leaves, so writing
  rope results into preallocated tensors with `ggml_cpy` orphaned 54 subgraphs: they were never added to
  the graph, never executed, and flash then read uninitialized buffers. Joining the halves with
  `concat(nlo, nhi, 0)` gives a real producer edge and the head layout flash wants.
- **`ggml_flash_attn_ext` axes are positional** (`ggml.h:2264-2268`): `q`/`k`/`v` are `[d, tokens, head, 1]`.
  Building heads as `(d, head, tokens)` reads the wrong axis — it silently attended with `n_batch = 16`
  and `n_head = 1200` before I read the header comment.
- **No LayerNorm on the merged row.** `ref::merger` is post_ln, mm0, gelu, mm2, and the projector carries no
  merger norm gain/bias, so normalizing the merged row again is an untested change to the function.

Report parity against the tolerances FNFL already publishes (`fn/vision/vision_test.h:8-14`): whole encoder
against the FP64 oracle must be `rel L2 <= 2e-2` and mean relative `<= 5e-3`. A max-abs bar written for the
O(1) stages is meaningless past the first block, where values reach 9,159.

## 4. The engine seam

`fn/model/state.cpp` — the switch's whole prize, and only the two vision classes:

```c++
-bool host_class(const std::string & name, bool /* single */, bool kv_host) {
+bool host_class(const std::string & name, bool /* single */, bool kv_host, bool vision_host) {
+    if (vision_host && (name == "vision weights (VIS1)" || name == "vision work (VIS1)")) {
+        return true;
+    }
     return name == "vision staging (VIS1)" || name == "prefill checkpoints (PF1)" || ...
```

`fn/runtime/vision_service.cpp` — branch only on the flag, so flag-off stays byte-identical, and hand back
to the prefiller after **one encoder block**, which is the rule that decides whether the feature is usable
at all:

```c++
+        budget = std::min(budget, m_ != nullptr ? m_->vision_host_slice : 1);
+    }
     while (budget > 0 && pending(lane)) {
```

The image-token rows still have to reach the cards: the host encoder computes embeddings on the CPU, but the
rows it writes into a slot's prompt are assembled in device scratch, allocated only under the flag.

```c++
+    if (host_) {
+        for (int32_t c = 0; c < 2; ++c) {
+            if (!ok(cudaSetDevice(m.device[c]), "device", err) ||
+                !ok(cudaMalloc(reinterpret_cast<void **>(&tok_dev_[c]), size_t(model::vision_token_row_bytes)),
                    "token row scratch", err)) {
                return false;
            }
        }
    }
```

A 1080p image is 27 blocks, so the default `slice 1` turns one 26 s encode into 27 steps that interleave
with other slots' rounds (`encoded in 27 steps` in the log) instead of one synchronous step. Raising the
slice makes each step coarser, not the encode cheaper. `fn/vision/host_vision.cpp` caps the range-graph
cache at 32 so those per-block graphs are reused instead of rebuilt every step.

Config has to travel five legs, and a missing leg makes a flag parse and then silently default:
`common/common.h` (`common_params.fnfl`) — `tools/server/server-context.cpp` (copies `params_base.fnfl.*`
field by field) — `fn/glue/fnfl_glue.cpp` — `fn/loader/loader.{h,cpp}` (`load_params`) — `fn/model/model.h`.

## 5. Flags

`common/arg.cpp` (representative registration; the other four are the same shape):

```c++
+    add_opt(common_arg(
+        {"--fnfl-vision-host"},
+        "FNFL: encode images with the host's CPU (imported ggml graphs, fn/borrowed/ggml/bridge.h) instead of the cards: "
+        "the projector's weight and work classes move to pinned host memory, about 0.69 GiB a card (about 4 KV "
+        "pages) back to the pool. Costs about 2 s for a 640x480 image and 26 s for a 1080p one on 8 cores "
+        "(default: off)",
+        [](common_params & params) { params.fnfl.vision_host = true; }
+    ).set_examples({LLAMA_EXAMPLE_SERVER}));
```

Plus `--fnfl-vision-host-threads N` (1..64, default 8), `--fnfl-vision-host-slice N` (1..64, default 1),
`--fnfl-vision-host-cpus N` (0..64, default 0 = leave placement alone) and
`--fnfl-vision-host-weights f32|f16` (default f32). Out of parse range each one throws at parse time
instead of clamping; beyond it the engine bounds slice at the encoder's block count and narrows an
over-asked `cpus` to the cores actually allowed. Spell defaults out in help text rather than using `%d`:
this fork's help printer does not substitute it, and my first build shipped a literal `%d`.

`cpus` applies `sched_setaffinity` on the encoding thread for the duration of each encode and restores it
afterwards, so worker threads inherit the mask and decode is not taxed between images. It started life as
`OMP_PLACES` + `OMP_PROC_BIND`, which measured **inert** — libgomp reads its environment before any of this
runs, masks stayed `0-15` and encode times did not move. Pick a core **count**, not a list: the engine
takes distinct physical cores before their SMT siblings. Verify placement by reading
`/proc/self/task/<tid>/status`'s `Cpus_allowed_list` — and iterate `/proc/self/task` as a directory,
because an `ifstream` over it silently yields nothing. Measured at 640x480 with 8 threads: unset 2,034 ms,
`cpus 8` 2,069 ms (masks `0-7`), `cpus 4` 8,789 ms (`0-3`), `cpus 2` 21,360 ms (`0-1`) — confining fewer
cores than you have threads collapses superlinearly because the extra workers spin-wait on the confined
cores. Practical rule: `cpus >= threads`, default off.

## 6. Building the whole image

Nothing about the host encoder is special at the image level, so here is the build it has to live in —
upstream ships no Dockerfile, and the ggml stage above has to be sequenced inside this one. Base
`nvidia/cuda:12.9.1-devel-ubuntu24.04`; `git clone --depth 1 --branch v0.5.0
https://github.com/bitexploder/fnfl-v100.git`; packages `ca-certificates git curl cmake ninja-build
pkg-config gcc-14 g++-14 libssl-dev libucx-dev python3`, plus `binutils` for the rename gate.

```sh
RUN cmake --preset fnfl \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
      -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
      -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
      -DLLAMA_UI_ARCHIVE= -DLLAMA_UI_ARCHIVE_SHA256= \
      -DLLAMA_OPENSSL=ON \
      -DFNFL_GGML_DIR=/work/fnflggml \
    && ninja -C build-fnfl -j8 fnfl-splice-test fnfl-host-vision-test fnfl-drive-checks \
    && T=$(find build-fnfl -type f -name fnfl-splice-test | head -1) && test -n "$T" && "$T" \
    && echo 'VIS1 sliced-encode test compiled, not run: it needs two cards' \
    && ninja -C build-fnfl -j8 llama-server fnfl-drive \
    && ldd build-fnfl/bin/llama-server | grep -c 'not found' | xargs -I{} echo 'unresolved NEEDED at build stage: {}'
```

- The preset (`fnfl` in `CMakePresets.json`: "Flash-Next only, sm_70, FNFL's own kernels, no ggml backend
  (C1)") pins `CMAKE_CUDA_ARCHITECTURES` to `70`, which is this V100 box — change it for other cards. It also
  hardcodes the author's `/usr/local/cuda-12.8`, hence the compiler override, and sets `GGML_CPU=OFF`: the CPU
  path this patch adds is reached through the `fnfl-vision-cpu` target, not by switching on a ggml backend.
- Clearing `LLAMA_UI_ARCHIVE` is required, not cosmetic. `tools/ui/CMakeLists.txt` adds the `llama-ui-assets`
  target with `ALL`, so it runs even with `BUILD_UI=OFF`, and `ui-assets.cmake:527` hard-fails on the preset's
  `$env{HOME}` archive path — the first build on this box died at `[241/280]` on exactly that.
- `-DFNFL_GGML_DIR=/work/fnflggml` is the variable this patch introduces. Leave it unset, or point it at a tree
  without the renamed archives, and `fn/CMakeLists.txt` fails with a message telling you to build and prefix
  the pinned ggml.
- `-j8` rather than 16: on this box 16 concurrent `nvcc` jobs risk OOM while the model files sit in page cache.
- The test targets get built first and the CPU-only one *run* before `llama-server`: `fnfl-splice-test` (the
  issue #4 regression test) aborts a badly-fitting patch in seconds instead of 20 minutes into `nvcc`;
  `fnfl-host-vision-test` compiles but its parity gate needs the projector file, which is a bind mount and not
  in the image, so it is run inside the container after a restart; `fnfl-drive-checks` compiles but needs two
  cards, so the build says so out loud instead of pretending it passed.
- `ldd` at build time must report `unresolved NEEDED at build stage: 0`.

Runtime stage: `FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04`, packages `libucx-dev libssl3t64 libcurl4t64
libnuma1 libgomp1 python3 curl`, copy the whole `build-fnfl/bin/` because the shared libs sit beside the
binary, copy `models/` for the draft-subset vocabulary, `ln -s /models /home/jeremy/models` so upstream's
`fnfl-drive` works unmodified, `NVIDIA_VISIBLE_DEVICES=all`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`,
`EXPOSE 8080`.

**`libgomp1` is not optional.** The imported `libggml-cpu.a` is static but built with OpenMP, so a runtime
image without `libgomp.so.1` dies at exec with `libgomp.so.1: cannot open shared object file`. That is the
one runtime-image change this feature forces.

## What the patch touches

25 files, `+2813 / -9`. Ten are new — `fn/borrowed/ggml/bridge.{h,cpp}`, `fn/borrowed/ggml/fng_prefix.h`,
`fn/vision/host_encode.h`, `fn/vision/host_vision.{h,cpp}`, `fn/vision/host_weights.cpp`,
`fn/vision/host_affinity.{h,cpp}` and `fn/tools/fnfl_host_vision.cpp` — and the rest are edits of 1 to 148
added lines to files you already know. Added lines per file; the column sums to the patch total exactly.

| file | + | file | + |
| --- | --- | --- | --- |
| `fn/vision/host_vision.cpp` | 610 | `fn/model/model.h` | 7 |
| `fn/borrowed/ggml/bridge.cpp` | 503 | `fn/loader/loader.h` | 7 |
| `fn/tools/fnfl_host_vision.cpp` | 421 | `fn/runtime/vision_service.h` | 15 |
| `fn/vision/host_affinity.cpp` | 255 | `fn/CMakeLists.txt` | 44 |
| `fn/vision/host_weights.cpp` | 194 | `fn/borrowed/ggml/fng_prefix.h` | 98 |
| `fn/vision/host_vision.h` | 151 | `fn/borrowed/ggml/bridge.h` | 136 |
| `fn/runtime/vision_service.cpp` | 148 | `fn/vision/host_affinity.h` | 63 |
| `fn/vision/host_encode.h` | 56 | `common/arg.cpp` | 61 |
| `fn/model/state.cpp` and `state.h` | 8 | `common/common.h` | 10 |
| `fn/loader/load_check.cpp` | 1 | `fn/fnfl.h`, `fn/glue/fnfl_glue.cpp`, `fn/loader/loader.cpp`, `fn/loader/run_load.cpp`, `tools/server/server-context.cpp` | 5 each |

The small ones are the config road from section 4 and the five registrations from section 5, which is why
they are described rather than pasted.

## Per file, what has to change

Every file the patch touches, and what the change is there. Grouped by the job, not alphabetically.

**Carrying the flag from `argv` to the model** — a field missing from any of these parses and then does nothing:

- `common/common.h` (+10) — the five fields on `common_params.fnfl`. Its in-tree comment calls this a
  "three-leg road" because it predates the tuning knobs; today it is five, and the comment is the map.
- `common/arg.cpp` (+61) — the five registrations, their ranges (`1..64`, `1..64`, `0..64`, the `f32|f16`
  choice), and defaults spelled out in words because this help printer does not substitute `%d`.
- `tools/server/server-context.cpp` (+5) — copy each `params_base.fnfl.*` field into `lp.config.*`. This is
  the leg people forget, and it is the one file the issue #4 patch also touches.
- `fn/fnfl.h` (+5) — the same five fields on `fnfl_config`.
- `fn/glue/fnfl_glue.cpp` (+5) — `fnfl_config` into `load_params`.
- `fn/loader/loader.h` (+7) and `fn/loader/loader.cpp` (+5) — `load_params` fields, then copied onto the
  model while it loads.
- `fn/model/model.h` (+7) — the five fields on `model`. Every runtime consumer reads them from here.

**Placement and load-time behaviour:**

- `fn/model/state.cpp` (+7) and `fn/model/state.h` (+1) — `host_class()` grows a `vision_host` argument and returns
  true for `vision weights (VIS1)` and `vision work (VIS1)` under it. This is the capacity prize.
- `fn/loader/run_load.cpp` (+5) — pass `m.vision_host` to every `host_class()` call, **and** stop borrowing
  the device `other-reader arena (MU1)` for vision work under the flag: with the projector on the host there
  is no device work buffer to borrow, and the borrow was the reason vision work needed a card at all.
- `fn/loader/load_check.cpp` (+1) — the preflight's host decision must pass the same `vision_host` argument,
  or the check disagrees with what the load will do.

**The encoder itself (all new files):**

- `fn/borrowed/ggml/fng_prefix.h` (+98) — the `fng_*` spellings that let encoder source compile against the
  renamed archives. The fork already enforces a one-door rule and a port has to satisfy it:
  `fn/tools/check-includes.py` runs on every build and fails when a file under `fn/` outside `fn/borrowed/`
  includes `llama.h`, `ggml.h`, `ggml-impl.h`, `ggml-backend*.h` or `gguf.h` (`fn/glue/` is exempt), when any
  file under `fn/` — `fn/borrowed/` included — includes a `ggml-cuda` header or a ggml-base quant header
  (`ggml-quants.h`, `ggml-common.h`), or when anything under `fn/` names an `fnfl_borrowed_` symbol. Importing
  ggml walks straight into the second rule, so the bridge is the only file permitted to touch ggml headers and
  the encoder reaches the import through the 42 functions above.
- `fn/borrowed/ggml/bridge.h` (+136) and `fn/borrowed/ggml/bridge.cpp` (+503) — the 42-function API above: CPU backend and
  its thread count, the weight memo, graph begin / op wrappers / finish / run / result accessors, and the
  allocator plan per geometry.
- `fn/vision/host_encode.h` (+56) — the shared host-side data layout: `enc_weights` and `enc_block`, with the
  six large matmul operands as byte vectors so they can be F32 or F16, and `bool f16` on the set. There is no
  `host_encode.cpp` in the shipped layout: conversion lives in `host_weights.cpp`, the graph in
  `host_vision.cpp`, and this header is the structure they agree on.
- `fn/vision/host_weights.cpp` (+194) — turn the projector's BF16 weights into the width the graphs
  multiply, keep biases, LayerNorm gains, patch embedding and the position table at F32, gate the conversion
  on aggregate relative L2, and report the census (energy moved, worst single weight, count over `1e-3`,
  count below F16's smallest normal, elements measured).
- `fn/vision/host_vision.h` (+151) and `fn/vision/host_vision.cpp` (+610) — the whole 27-block projector as ggml
  graphs: the range builder, the rope cos/sin tables at base 10000, the flash operand layout, the per-geometry
  graph cache (capped at 32 so the per-block graphs are reused), the affinity hook, and the banner that
  states what got placed where.
- `fn/vision/host_affinity.h` (+63) and `fn/vision/host_affinity.cpp` (+255) — pick cores distinct-physical-first from
  `/sys/devices/system/cpu/*/topology` intersected with `Cpus_allowed_list`, apply them with
  `sched_setaffinity` in an RAII scope that restores the previous mask, and observe what actually happened
  per thread.
- `fn/runtime/vision_service.h` (+15) and `fn/runtime/vision_service.cpp` (+148, 11 hunks) — `host_` picks the branch in
  `advance()` and `token_row()`; `advance_host()` drives the range graphs and the slice clamp; `host_rows_`
  stages the merger's output before it lands in the lane's device rows; `tok_dev_` is the device scratch
  `token_row()` writes (allocated only under the flag, because the class it used to borrow is now on the
  host); encoder lifecycle and banners. Everything on the device path — `advance()`, the token-row path, step
  sync — stays untouched when the flag is off, which is what makes flag-off byte-identical.

**Build and tooling:**

- `fn/CMakeLists.txt` (+44) — the new sources on `fnfl-vision-cpu`, the hard-fail check that the renamed
  archives exist, `fnfl-host-vision-test`, and `fnfl-drive-checks`.
- `fn/tools/fnfl_host_vision.cpp` (+421) — the standalone encoder: load a projector, convert, encode, compare
  against the oracle and against the whole graph, and read placement back when asked.

## Verified

| gate | result |
| --- | --- |
| sliced range chain vs whole encoder graph | bitwise equal (`max abs 0.000e+00`) at chunk 1, 2, 3, 9, 27 |
| encoder graph at 640x480 | 1,121 nodes, 36.9 MiB of activation scratch reserved per encode (f32, `steamer.3`) |
| whole encoder vs FP64 oracle (f32) | `rel L2 7.713e-04`, mean `6.856e-04` (bars `2e-2` / `5e-3`) |
| f16 chain vs whole graph, f16 vs oracle | PASS at 640x480, 1280x736, 1920x1088; parity equal or better than f32 |
| conversion cost, f16 | moves `1.5e-04` of the converted weights' own energy; `1762933` of `444100608` elements over `1e-3` |
| encode rate, f16 vs f32 | 1,830-1,852 ms vs 2,026-2,070 ms at 640x480; 25,455-26,465 ms vs 26,746-27,883 ms at 1080p; load +0.7 s |
| geometry churn, 20 shapes back to back (was the crash) | 20/20 exit 0, no asserts |
| in engine: 1920x1080 request | `HTTP 200`, prompt 2099, wall 29.06 s, `encoded in 27 steps`, restarts 0 |
| in engine: two 1080p encodes at once | both complete (32.5 s and 55.0 s) — the pre-fix build died here |
| not measured | engine-side step count following `slice > 1`; the running engine's pinned-memory banner under f16 |

## The weakness, stated plainly

While one image is encoding, the other slots stop decoding: it is not CPU starvation (only 7.8 of 16 cores
were busy during the stall) and it is not fixable by pinning or thread caps. The engine has one encoder
shared by all slots and steps it inside a single queue thread's yield (`tools/server/server-queue.h:43-53`,
`tools/server/server-context.cpp:2399`), so a block's wall time is time the queue worker is not stepping
anybody else. Per-block slicing makes that interleaving legal and bounded; it does not remove the tax. A
1080p turn stays around 26 s because that is what the CPU encoder costs on this box, and a session that
re-reads image-bearing prefixes (restart, compaction, eviction, checkpoint restore) pays it again. Images
are encoded only when a chunk first holds their rows (`fn/runtime/vision_service.h:5`), so ordinary turns
and text-only requests pay nothing.

## Applying it, and checking a port before you touch an engine

On this fork the issue #4 image fixes are already committed (`de6f0fd`, five files, `+102 / -5`), and credit for
finding both bugs belongs to **@odyssey1794**, who reported them; the same change ships as
`patches/fnfl-issue4-image-fix.patch` (md5 `9a26a6d9f123f1ac151eda2b2f4feeae`). These notes are host-vision alone,
so do not read them as the whole branch. If you are assembling your own stack, apply the issue #4 image-path patch
first if you want it too, then this one. They overlap in exactly one
file, `tools/server/server-context.cpp`, where this patch adds its fields to the `params_base.fnfl.*` copy
block — if you have local edits in that block, expect a context conflict rather than a clean apply. Verified
to apply to a pristine `v0.5.0` tree and to the same tree with issue #4 already on it.

Before spending an engine restart, run the standalone encoder the patch adds:

```text
build-fnfl/bin/fnfl-host-vision-test MMPROJ THREADS \
    [--weights f32|f16] [--cpus N] [--chunk N] [--no-ref] [--ref-always] [--stages] [--no-rope] IMGS...
```

It converts the mmproj the way the engine does, encodes every image you pass, compares against
`fn/vision/vision_ref.cpp` (the FP64 oracle) and against the whole-encoder graph at the chunk width you ask
for, and reports the placement it actually observed when you use `--cpus`. `--chunk` is 1..27 and is the
out-of-process stand-in for `--fnfl-vision-host-slice`. In the image built above, run it with `--entrypoint`
(the container's entrypoint is the NVIDIA one) and with model paths as the container sees them
(`/models/...`), not the host paths. Twenty geometries back to back through this tool is what reproduced the
engine-side crash before it was fixed, and it stays the cheapest gate here: 20 shapes, all exit 0, no
asserts.

Two gates in the patch, worth keeping whatever shape you land on:

- `fnfl-drive-checks` asserts the sliced encode takes exactly `vision::blocks` steps **and** that its rows
  come out bitwise equal to the unsplit encode. It needs two cards, so a CPU-only Docker build compiles it
  and does not run it; run it where the GPUs are.
- The ggml stage above fails the build if any unprefixed `ggml_*`/`gguf_*` definition survives the rename,
  or if any reference inside the three archives still names an internal in its unprefixed spelling. Do not
  drop the second test: the first catches a bad rename, the second catches a half rename.

Targets a correct port should hit, using FNFL's own published bars (`fn/vision/vision_test.h:8-14`: whole
encoder `rel L2 <= 2e-2`, mean relative `<= 5e-3`): this port measured `rel L2 7.713e-04` and mean
`6.856e-04` against the oracle at f32 for a 640x480 image, and bitwise-equal output between the sliced chain
and the whole graph at chunk 1, 2, 3, 9 and 27.

## What is not measured

- Engine step count following `--fnfl-vision-host-slice N` for `N > 1`. The standalone tool is bitwise at
  every chunk width, and inside the engine `slice 1` logs `encoded in 27 steps`, but I have not swept slice
  inside the engine.
- The pinned-memory banner under `--fnfl-vision-host-weights f16`. Encode rate, parity and conversion cost
  for f16 are measured; the halving of pinned weight bytes (`~853 MiB` against `1707 MiB`) is arithmetic
  from operand widths, not yet a banner reading.
- Anything on AVX-512 or AMX hardware. This box is AVX2 + FMA and the build passes `-DGGML_NATIVE=ON`, so
  every kernel measured here is an AVX2 one.

## Identity

Full patch `fnfl-vish-host.patch`, md5 `d8ab73a628938f03d1ca6a0cc9763b40` (25 files, `+2813 / -9`, 154,659 B).
The hunks above are the load-bearing ones; the remainder is the config road, the CLI registrations, help text
and comments, all enumerated file by file above so nothing about the shape of the change is hidden. Imported
ggml tar md5 `4ea9f72acf765c256ca193c4d729d61a`; my Dockerfile md5 `770a37e5df304864a75ed1f54d99c781`. Built
and validated as `fnfl:0.5.0-steamer.9`; what runs in production today is `fnfl:0.5.0-steamer.6`, which carries
the switch, the threads flag and the slice clamp but neither the `cpus` nor the `weights` option.

**Getting the diff across without an attachment.** These notes are 42,172 characters, so they fit a GitHub issue
body (65,536-character cap) with room to spare. The patch does not fit in one body or one comment as plain
text at 154,659 B, but `gzip -9 | base64 -w100` of it is 57,130 characters, which fits one comment:

```sh
base64 -d patch.b64 | gunzip > fnfl-vish-host.patch && md5sum fnfl-vish-host.patch
# expect: d8ab73a628938f03d1ca6a0cc9763b40
```

The payload is `base64 -w100` of `gzip -9 fnfl-vish-host.patch`, and the md5 above is of the *decoded* patch,
so a stranger can prove they hold the same bytes before applying anything. Say the word and I will post it
either way, or post the longer write-up that carries the measurement tables behind every number quoted here.
