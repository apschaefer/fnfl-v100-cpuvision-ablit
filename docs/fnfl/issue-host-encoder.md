# `--fnfl-vision-host`: the projector's encoder on the host CPU (patch included) — buys back 4.7 KV pages, costs every other slot the encode's wall time

## Summary

`v0.5.0` keeps the whole vision stack on the KV cards whether or not an image is in flight: `vision weights (VIS1)`, `vision work (VIS1)` and `vision staging (VIS1)` are all device classes, so ~1.14 GiB a card is unavailable to the pool permanently. This patch adds a default-off switch that runs the projector's encoder on the **host CPU** instead, which moves the weight and work classes to pinned host memory and returns **0.740 / 0.837 GiB per card** to the pool — **≈4.7 KV pages** on a 21-page pool — with vision still working.

What it costs, measured on this box: a 640×480 encode goes from **42.6 ms to 2.03 s**, a 1080p encode from **~0.25 s to ~26.5 s**, and because a read step is synchronous on the engine's single queue thread, **other slots' decode runs at 43–46 tok/s while an encode is in flight instead of 74–109 tok/s**. That last point is the honest weakness: §4 shows why it happens (a read step is synchronous on the engine's one queue thread, and a block is the smallest thing it can yield at), and it stays caveat #1 below. I would not call it a good default for a busy multi-slot engine until encode work runs off that thread.

Environment: AlmaLinux 9.8 (Olive Jaguar), kernel `5.14.0-741.27.1.el9_9.x86_64`, AMD Ryzen 7 5800X (8 physical / 16 logical, AVX2+FMA — **no AVX-512, no AMX**), 2× Tesla V100-PCIE-32GB (sm_70), driver 580.196.07, built in `nvidia/cuda:12.9.1-devel-ubuntu24.04` with CUDA 12.9 (CUDA 13 dropped sm_70, per `docs/fnfl/build.md`). Model `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS` (2 shards) + `mmproj-Qwen3.8-Flash-Next-BF16.gguf` + `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (`-md`) with `--fnfl-draft-subset`. Flags `-np 3 -c 344064 --jinja --mmproj … --fnfl-spec-d 2 --fnfl-draft-attention sparse --fnfl-ple-table lazy --temp 1.0 --fnfl-vision-host --fnfl-vision-host-threads 8`. Commit `765d857` (v0.5.0). Patch: 25 files, **+2,813 / −9**, 154,659 B, md5 `d8ab73a628938f03d1ca6a0cc9763b40`; it shares only `tools/server/server-context.cpp` with our issue #4 patch and applies cleanly on top of it (`git apply --check` against pristine v0.5.0 with issue #4 applied).

---

## 1. What the cards spend on vision today

Flag off (`v0.5.0` behaviour, byte-identical with the patch applied — §5):

```
FNFL vision: /models/ABLIT-IQ3_XXS/mmproj-Qwen3.8-Flash-Next-BF16.gguf: device weights 422.4 + 442.7 MiB and
scratch 274.0 MiB a card, 2 read lanes (8192 and 4096 rows)
```

Flag on:

```
FNFL vision: /models/ABLIT-IQ3_XXS/mmproj-Qwen3.8-Flash-Next-BF16.gguf: host encoder (1.1.1 unknown, 8 worker
threads): weights 422.4 + 442.7 MiB and scratch 274.0 MiB in pinned host memory rather than on the cards,
2 read lanes (8192 and 4096 rows)
```

A KV page on this model is ~158 MiB a card (`bytes_per_cell`, `fn/model/state.cpp:133`), the pool is 21 pages at `-np 3 -c 344064` (page = 16,384 cells), so the vision stack is costing **~7 pages** and the patch hands **4.7** of them back. `vision staging (VIS1)` was already host-placed (`host_class`); the two classes that were not are the prize.

### Not `--mmproj-offload`

`-mmdev/--mmproj-device` and `--mmproj-offload`/`--no-mmproj-offload` are upstream `llama.cpp` arguments. FNFL parses them and ignores them: `params.mmproj_use_gpu` and `mmproj_device` have no consumer in the placement path, which decides placement through `model::host_class()` / `state_class()`. They are also not listed in `docs/fnfl/server.md`'s "accepted but without effect" section — silently inert reads as supported. Worth a one-line doc fix either way.

---

## 2. The switch, and the five legs it has to travel

Placement is decided **during the load**, so the setting must reach `model::host_class()` the same way `kv_host` does. A field that misses a leg is a flag that parses and then silently does nothing — we found that out with a build error, not by reading: `arg.cpp` writes `common_params.fnfl`, `server-context.cpp` copies it into `lp.config`, and from there it still has to pass through `load_params` and `load_params`'s consumer into `model` before `host_class` can see it. Five legs, all shown.

**common/common.h:461** (`common_params_fnfl`)

```diff
     bool                 kv_host         = false; // ME1: the host-backed KV tier (with single_card)
+    // VISH: the projector's encoder on the host's CPU rather than the cards (--fnfl-vision-host), and the worker
+    // threads a host encode uses (--fnfl-vision-host-threads N). Placement is decided during the load, so this
+    // travels the same three-leg road as kv_host: here, into lp.config in server-context.cpp, and from
+    // fnfl_config through load_params to model::host_class. A field missing from any leg is a flag that parses
+    // and then does nothing.
+    bool                 vision_host = false;
+    int32_t              vision_host_threads = 8;
+    int32_t              vision_host_slice  = 1;   // encoder blocks per read step, host path only
+    int32_t              vision_host_cpus   = 0;   // 0 = leave affinity to whoever set it
+    bool                 vision_host_f16    = false;
```

**tools/server/server-context.cpp:561** — the leg that is easiest to forget:

```diff
         lp.config.kv_host         = params_base.fnfl.kv_host;
+        lp.config.vision_host         = params_base.fnfl.vision_host;              // VISH: host CPU projector
+        lp.config.vision_host_threads = params_base.fnfl.vision_host_threads;      // VISH: its worker threads
+        lp.config.vision_host_slice   = params_base.fnfl.vision_host_slice;        // VISH: blocks per read step
+        lp.config.vision_host_cpus    = params_base.fnfl.vision_host_cpus;         // VISH: core count to encode on
+        lp.config.vision_host_f16     = params_base.fnfl.vision_host_f16;          // VISH: half-width host weights
```

**fn/fnfl.h:50**, then **fn/glue/fnfl_glue.cpp:445**, **fn/loader/loader.h:58**, **fn/loader/loader.cpp:715** and **fn/model/model.h:137**, carry the fields the rest of the way; **fn/model/state.cpp:136** is where it pays:

```diff
-bool host_class(const std::string & name, bool /* single */, bool kv_host) {
+// VISH (--fnfl-vision-host): the projector's encoder runs on the host's CPU through fn/borrowed/ggml/bridge.h, so the
+// two vision classes that normally live on the cards - its weights and its work buffers - join them in
+// pinned host memory. That is the switch's whole prize: about 0.69 GiB a card back to the KV pool.
+bool host_class(const std::string & name, bool /* single */, bool kv_host, bool vision_host) {
+    if (vision_host && (name == "vision weights (VIS1)" || name == "vision work (VIS1)")) {
+        return true;
+    }
     return name == "vision staging (VIS1)" || name == "prefill checkpoints (PF1)" || …
```

**fn/loader/run_load.cpp** — the two places that assume vision has a device buffer:

```diff
-    const bool host = model::host_class(plan.name, m.single, m.kv_host);
+    const bool host = model::host_class(plan.name, m.single, m.kv_host, m.vision_host);
     const bool mapped = plan.name != "prefill checkpoints (PF1)" && plan.name != "vision staging (VIS1)";
@@ -135,7 +135,9 @@ bool reserve_vision(...)
-    const model::reserved_class * arena = borrow ? m.state_class("other-reader arena (MU1)") : nullptr;
+    // VISH: with the projector on the host its classes are host-placed, so there is no device work buffer to
+    // borrow from the lane's arena.
+    const model::reserved_class * arena = borrow && !m.vision_host ? m.state_class("other-reader arena (MU1)") : nullptr;
```

The last two legs, which are the ones a reader skims past:

```diff
// fn/glue/fnfl_glue.cpp:445
+        c.vision_host_threads, c.vision_host_slice, c.vision_host_cpus, c.vision_host_f16);
@@ fn/loader/loader.h:58
-    int32_t vision_host_threads = 8;   // VISH: worker threads for the host projector's graphs
+    int32_t vision_host_threads = 8;   // VISH: ditto, and the slice / core count / weight type that go with it
+    int32_t vision_host_slice   = 1;
+    int32_t vision_host_cpus    = 0;
+    bool    vision_host_f16     = false;
@@ fn/loader/loader.cpp:715
-        m.vision_host_threads = cfg.fnfl_vision_host_threads;
+        m.vision_host_threads = cfg.fnfl_vision_host_threads;   // VISH: the three follow the same road
+        m.vision_host_slice   = cfg.fnfl_vision_host_slice;
+        m.vision_host_cpus    = cfg.fnfl_vision_host_cpus;
+        m.vision_host_f16     = cfg.fnfl_vision_host_f16;
```

`reserve_state`'s host-bytes arithmetic gets the same extra argument, so the load-time accounting sees the moved bytes instead of double-counting them.

---

## 3. The part upstream will care about: there is no CPU graph path in the tree

FNFL vendors `llama.cpp` wholesale but ships no `tools/mtmd`, and the vendored ggml is stripped of tensor compute (`grep -c ggml_mul_mat ggml/include/ggml.h` → 0, no `ggml/src/ggml-cpu/`). So the encoder needs an imported ggml, and it cannot simply be linked alongside the vendored one.

`fn/CMakeLists.txt:751`:

```diff
+# VISH: the imported ggml - upstream at 0f7a286 (ggml 1.1.1), CPU-only, static, then renamed with
+# `objcopy --prefix-symbols=fng_`. Prefixing is not hygiene, it is the collision: the vendored ggml the rest of
+# the fork statically links exports 451 ggml_*/gguf_* names, 341 of them shared with this version, including
+# ggml_init and ggml_new_tensor_2d, and ggml_tensor's layout differs between 0.24.0 and 1.1.1, so a mis-bound
+# call is memory corruption rather than a link error. The build stage fails if any unprefixed definition
+# survives; libllama never imports these names dynamically, so the two versions coexist in one binary.
+# gomp: ggml-cpu's static archive is built with OpenMP and the runtime image carries libgomp1.
+set(FNFL_GGML_DIR "/work/fnflggml" CACHE PATH "imported ggml: include/ plus lib/libggml*.a (VISH, --fnfl-vision-host)")
+foreach(_fnfl_ggml libggml.a libggml-cpu.a libggml-base.a)
+    if (NOT EXISTS "${FNFL_GGML_DIR}/lib/${_fnfl_ggml}")
+        message(FATAL_ERROR "FNFL: FNFL_GGML_DIR=${FNFL_GGML_DIR} has no lib/${_fnfl_ggml}: build the pinned ggml and prefix it (the Dockerfile's ggml stage)")
+    endif()
+endforeach()
+target_include_directories(fnfl-vision-cpu SYSTEM PRIVATE ${FNFL_GGML_DIR}/include)
+target_link_libraries(fnfl-vision-cpu PUBLIC ${FNFL_GGML_DIR}/lib/libggml.a ${FNFL_GGML_DIR}/lib/libggml-cpu.a
+                                             ${FNFL_GGML_DIR}/lib/libggml-base.a gomp)
```

(The pinned commit is `0f72a86`; the tar we build from is md5 `4ea9f72acf765c256ca193c4d729d61a`.)

Two objcopy traps, each costing a build, both worth putting in a build doc:

- `--prefix-symbols=fng_` renames **undefined references too**, including libstdc++'s thread-local `__once_callable`, and the link dies with `TLS transition from R_X86_64_TLSGD to R_X86_64_GOTTPOFF against 'fng__ZSt15__once_callable' … failed to set dynamic section sizes: bad value`. The shipped recipe uses a **whitespace-separated `old new` map** (objcopy 2.42's `--redefine-syms` file format is *not* the `old=new` spelling its own CLI uses) built from the defined names of all three archives.
- Filtering cross-archive references by `^(ggml|gguf)_` is not enough: ggml internals include plain C names, e.g. `in function 'fng_quantize_row_f8_e4m3': undefined reference to 'quantize_row_f8_e4m3_ref'`.

`fn/tools/check-includes.py` is why the bridge sits where it does: `fn/**` may not touch ggml-cuda/quant headers, and hub headers (`ggml.h` et al.) are only allowed under `fn/borrowed/`. Vendored `ggml.h` is 0.24 and the imported one is 1.1.1, so the imported headers are named `fnflggml/ggml.h` and the bridge lives at **`fn/borrowed/ggml/`** — `bridge.cpp` (483 lines) is the only file in the fork that knows the imported ggml exists, and it names nothing but `fng_*` entry points.

**It is not an `mtmd` port.** `build_rope_2d` is unusable against this model: mtmd calls `ggml_rope_multi(..., n_dims = d_head/2, …, GGML_ROPE_TYPE_VISION, 32768, 10000, …)` pairing `(i, i+18)`, while FNFL's FP64 oracle rotates `(i, i+36)` with frequency index `i%18` (`fn/vision/vision_ref.cpp:130-137`; `fn/vision/kernels.cu:472` asserts `rope_freq_host[k] == (float)pow(10000.0, -k/18)` — base **10000**, not the text model's `1e6`). So `fn/vision/host_vision.cpp` (595 lines) is a hand-written builder faithful to FNFL's own oracle. Two layout traps for anyone reimplementing it: `ggml_flash_attn_ext` is 4-D and **positional** (`q [n_embd_k, n_batch, n_head, ne3]`, `res [n_embd_v, n_head, n_batch, ne3] !! permuted !!`, `ggml.h:2264-2268`), so head operands must be `(d, tokens, heads)`, not `(d, heads, tokens)`; and a rope output written into a preallocated leaf is orphaned by `ggml_build_forward_expand` — emit it as a `concat` result.

Weights: **`fn/vision/host_weights.cpp`**. The design deferred half-width weights because the cards' F16 operands
carry per-column scales that the graphs would have to fold in — and then found the projector has no scales, so
`--fnfl-vision-host-weights f16` is a straight width change on the six big matmul operands. The header says what
the switch costs in both directions:

```diff
+// Cost, measured: F32 is 1,707 MiB of pinned host and costs ~0.9 s of one-time widening at load. F16 halves
+// both (~853 MiB) -- and against the FP64 oracle the encoder's output is no worse, see the issue write-up --
+// at the price of ~0.7 s of BF16 -> F16 conversion at load.
```

---

## 4. The slice rule — this is what decides whether the feature is usable

`prefill.cpp:1997` asks for a slice like this:

```cpp
bool ok = images_->encode_step(j.lane, lone ? INT32_MAX : std::max(1, n_groups) * j.layers, err);
```

`INT32_MAX` is the right ask for the device encoder — tens of milliseconds a block, on two cards, while the host idles. It is also why our first host build logged `encoded in 1 step` with all 27 blocks in it. FNFL's own comments say why slicing exists: `fn/runtime/vision_service.h:13-14` — "the chunk's first steps are `encode_step` calls, each a slice of encoder blocks completed before it returns, **so other slots' rounds run between them**"; the `pf_images` comment in `fn/runtime/prefill.h` repeats it. And the loop around `prefill.cpp:1997` is explicit about the rule (`server-context.cpp:2383`, "FMU2's reader rule: beside writers, one step a slice").

**fn/runtime/vision_service.cpp:373**

```diff
 bool vision_service::advance(int32_t budget, std::string & err) {
+    if (host_) {
+        return advance_host(budget, err);  // VISH: the same slice machine with no card in it
+    }
```

**fn/runtime/vision_service.cpp:513** (patched body, verbatim) — the clamp that makes the interleaving real, and
the reason a block rather than a layer is the unit:

```cpp
bool vision_service::encode_step(int32_t lane, int32_t blocks, std::string & err) {
    int32_t budget = std::max(1, blocks);
    // VISH: prefill.cpp hands a slice INT32_MAX (or groups x layers), which is the right ask for the device
    // encoder -- tens of milliseconds a block, on two cards, while the host idles -- and it is why a host
    // encode logged "encoded in 1 step" with all 27 blocks in it. A read step is synchronous, and the engine
    // paces it at ~100 ms (its own log: "budget known 99.9 ms"), so one 1080p host encode measured 27 s
    // inside a single step and every other slot waited behind it. One block is the atomic floor here: it
    // costs ~76 ms at 640x480 and ~1 s at 1080p, so this buys interleaving -- other slots step between
    // blocks -- rather than making the image itself faster. Slicing one block at a time is what the service's
    // own test certifies ("N one-block steps, the same rows bitwise"), and the range chain is bitwise equal to
    // the whole-encoder graph in fnfl-host-vision-test. Device path unchanged, so a flag-off run is byte-identical.
    if (host_) {
        // VISH (--fnfl-vision-host-slice N): how many encoder blocks a host step may finish. 1 is the atomic
        // floor and the default, i.e. what production runs today; N > 1 trades interleaving for fewer steps,
        // which is the right trade on a single-slot box and the wrong one on a busy one. The device path is
        // untouched either way, so a flag-off run is byte-identical.
        budget = std::min(budget, m_ != nullptr ? m_->vision_host_slice : 1);
```

The cores are decided the same way, per encode rather than per process, because libgomp reads `OMP_PLACES` at
library init and a long-lived server has already read it by the time a flag could set it:

```diff
    // VISH (--fnfl-vision-host-cpus N): confine the thread running this slice and hand it back on the way out.
    // Per slice, not per process: in the engine this is the queue worker that steps every other slot, and a mask
    // left behind here would tax decode between images. OpenMP worker threads inherit this thread's mask.
    const vision::host::core_scope aff(m_ != nullptr ? m_->vision_host_cpus : 0, host_v_.cpu_places());
    if (aff.applied()) {
        host_v_.observe_affinity(aff.observed());
    }
```

Why a synchronous step matters at all: `tools/server/server-queue.h:43-53` gives the queue **one** worker — `std::thread thread;` guarded by a `condition_variable` the worker "sleeps on … until a yield starts", `busy` "set by `yield_to_queue()`, cleared by the worker once it is done processing tasks", `idle` "the worker waits for tasks inside a yield". `server-context.cpp:2399` runs the step *inside* that yield:

```cpp
queue_tasks.yield_to_queue([&]() {
    ret = mode == tu_mode::writers ? fnfl_read_step_paced(engine, slot.id) : fnfl_read_step(engine, slot.id, n_groups, rmode);
});
```

So while one slot's step runs, the thread that would advance other slots is parked. Between slices the yield ends and everybody else steps. **A block is the smallest thing the engine can yield at** — a block is one synchronous ggml graph run — which is why the clamp defaults to `1` and why the per-block cost *is* the neighbour-facing unit of the tax: ~76 ms at 640×480, ~1 s at 1080p.

---

## 5. Verified

**Flag off is byte-identical** — 26-arg launch command identical, `226/226` graphs, the device vision banner unchanged, `free after the load 0.838 / 0.739 GiB`, `after the engine … 0.545 / 0.446 GiB`, `fnfl-splice-test: all PASS`, and **no extra log line** when the flag is off.

**Capacity** (the point of the flag):

| measure | flag off | flag on |
|---|---|---|
| free after engine load, card0 / card1 | 0.545 / 0.446 GiB | **1.285 / 1.283 GiB** |
| rise per card | — | **+0.740 / +0.837 GiB** |
| `nvidia-smi` free, steady state | 315 / 213 MiB | **1185 / 1183 MiB** |
| KV pool | 21 pages | 21 pages, **4.7 of them no longer spoken for by vision** |

**Numeric parity** against FNFL's own FP64 oracle (`fn/vision/vision_ref.cpp`), judged against FNFL's published bars in `fn/vision/vision_test.h:8-14`:

| check | result | bar |
|---|---|---|
| whole encoder, rel L2 | **2.162e-03** | ≤ 2e-2 |
| whole encoder, mean rel | **1.528e-03** | ≤ 5e-3 |
| engine's sliced range chain vs whole graph | **0.000e+00** (bitwise), at slice 1, 2, 3, 9 and 27, in both weight widths | — |

Relative bars are the right yardstick here: a 27-block chain reaches values of 9,159, so the max-abs bars published for the O(1) stages are the wrong instrument for it.

**Encode rate, host, 8 threads** (`fnfl-host-vision-test`, and the same numbers in the engine):

| geometry | on the cards | on the host |
|---|---|---|
| 640×480 (300 image tokens) | 42.6 ms | **2,031 ms** out-of-process / 2,051 ms shipped image / 2,100 ms in-engine, `encoded in 27 steps` |
| 1280×736 | ~0.11 s | 8,279 ms |
| 1920×1080 → 1920×1088 (2,040 image tokens) | ~0.24–0.29 s | **26,354 ms** out-of-process / 26,813 ms shipped test binary / **18,901–28,111 ms inside the engine** (three 1080p-class requests, one of them a probe) |

16 threads: 24,481 ms at 1080p (≈8.7% better than 8). Scratch reserved: 36.9 / 113.2 / 251.0 MiB at the three geometries; 1,121 graph nodes.

**Weight width** (`--fnfl-vision-host-weights`, same image, same images, 8 threads):

| | f32 | f16 |
|---|---|---|
| oracle rel L2 / mean rel, 320×192 | 2.779e-03 / 1.423e-03 | **2.448e-03 / 1.289e-03** (bars 2.0e-02 / 5.0e-03) |
| oracle rel L2, 352×192 | 1.152e-03 | 1.239e-03 |
| 640×480 warm | 2,026–2,070 ms | **1,830–1,852 ms** |
| 1080p warm | 26,746–27,883 ms | **25,455–26,465 ms** |
| weight set ready at load | 1.30–1.40 s | 2.02–2.07 s |
| pinned host for the encoder | 1,707 MiB | ~853 MiB (arithmetic from operand widths; banner not yet read from a running f16 engine) |

What the load-time report prints under `f16`: `1.5e-04` of the converted operands' own energy moved, worst single weight `1.0e+03`, `1,762,933` of `444,100,608` weights over `1e-3`, `1,762,934` below F16's smallest normal.

**Placement** (`--fnfl-vision-host-cpus`, 8 threads; masks read back from `/proc/self/task/*/status` while confined):

| asked | masks observed | 640×480 | 1080p |
|---|---|---|---|
| unset | `0-15` on every thread | 2,034 ms | 26,838 ms |
| `--cpus 8` | `0-7` on the encoding thread and on all seven workers | 2,069 ms | 27,091 ms |
| `--cpus 4` | `0-3` on all eight threads | 8,789 ms | 54,929 ms |
| `--cpus 2` | `0-1` on all eight threads | 21,360 ms | — |

**Decode tax** — gateway harness, quiet → 8-image burst → quiet, flag off as control:

| phase | flag off | flag on |
|---|---|---|
| A quiet | 73.9 tok/s | 74.2 tok/s |
| B burst | 72.4 tok/s | **46.0 tok/s** |
| C quiet | 75.8 tok/s | 74.4 tok/s |
| image wall (median) | 2.91 s | **12.73 s** |

Paired arms against the engine directly, which is what proves it is occupancy rather than starvation: two text decoders alone **107.8 / 109.0 tok/s** with the host using **1.0 core**; the same two decoders plus one 1080p encode **43.4 / 43.5 tok/s** with the host at **7.8 cores median of 16**; two 1080p at once both finish — 32.48 s then 54.97 s — at the same 8.0 cores, i.e. **images queue on the one encoder**.

**Two constraints the patch encodes, because neither is visible in the diff.** A `ggml_context` is freed whole, so weight tensors handed to one are not individually reclaimable even after the graph that used them is evicted: `fn/borrowed/ggml/bridge.cpp` memoizes them keyed by `(data pointer, ne0, ne1, type, rank)` so rebuilt range graphs reuse them, and cache size stays a property of the model rather than of how many images the box has served. And the host encoder's struct is not POD, so its init assigns fields instead of `memset`-ing the object.

### Regression tests in the patch

- **`fnfl-host-vision-test`** (`fn/tools/fnfl_host_vision.cpp`, +376, `fn/CMakeLists.txt:812`): stage-by-stage comparison against `vision_ref.cpp`'s FP64 oracle, **and** a comparison of the block-range chain `advance_host` actually runs (patch embed, three ranges through the residual, merger) against the parity-proven whole-encoder graph. Host-only, no CUDA. The build stage compiles it and does not run it (it needs the projector file, which is not in the image); run it after a restart with `/models` mounted: `fnfl-host-vision-test MMPROJ THREADS [--no-ref] [--ref-always] [--stages] [--no-rope] [--gelu NAME] [--weights f32|f16] [--cpus N] [--chunk N] IMAGE...`, mounting the **per-model** directory (`…/models/flash-next:/models:ro,z`).
- **`fnfl-drive-checks`** (the VIS1 sliced-encode test, asserting `n_steps == vision::blocks` and identical rows bitwise): compiled by the Dockerfile, **not run** in the build container because it needs two cards — the build prints `VIS1 sliced-encode test compiled, not run: it needs two cards` rather than pretending to pass.
- `fnfl-splice-test: all PASS` unchanged (our issue #4 tests ride along in the same build).

---

## 6. Notes and caveats

1. **Neighbouring slots stall for the duration of an encode** (§4). Measured, unfixed, and the difference between a feature and an experiment on a busy box.
2. **Host RAM becomes the binding resource.** Container RSS 44.45 GiB (`RssFile` 44,627,364 kB — mapped model files — `RssAnon` 3,679,416 kB, `VmPin` 0), host `Shmem` 13,929,256 kB of checkpoints, cgroup 59.997 GiB; `MemAvailable` 59.9 GiB → 9.40 GiB about an hour in (14.44 GiB by 01:35Z, so read 9.4 as the low-water mark we observed rather than a steady state). Geometry diversity is bounded, not unbounded: five new 1080p-class geometries moved `MemAvailable` by −0.02 to +1.19 GiB, net ≈ 0, once the cache warmed. **A box with less free RAM than this should not enable the flag.**
3. **It does not reduce image token demand.** A 1920×1080 PNG bills ~2,042 prompt tokens wherever it is encoded. This buys refusal headroom, not compaction relief.
4. **Encoding happens when a chunk first holds an image's rows** (`vision_service.h:5`), not per turn — so ordinary turns over an already-encoded image pay nothing, while restarts, compactions, evictions and checkpoint restores (which re-read prefixes) pay the full encode. That is also where the host graph cache earns its keep: a repeated geometry rebuilds nothing, and a new one costs a build plus (past 32 cached graphs) a ~1 ms rebuild on eviction.
5. **Thread guidance.** Default 8 is deliberate, not derived from core count: 16 threads is 8.7% faster on the encode but 8 already occupy 7.8 of 16 cores mid-encode, and the neighbours' loss is loop time. A default of `hardware_concurrency()` would be wrong on SMT boxes more often than right. The encoder's pool is ggml's own (built `-DGGML_OPENMP=ON`), so `--fnfl-vision-host-threads` competes with `-t`; on this box an OpenMP-`sections` oversubscription experiment blew past a 150 s timeout where the passive setting finished.
6. **Log-reading caveat that misled us:** a `reclaim` grep **double-counts** one event — the pool logs `FNFL KV pool: reclaimed idle slot N for slot M …` and the slot layer separately logs `the KV pool reclaimed the slot's cached prompt …`. Our first read of "8 markers" was 4 reclaims. And exclude `lenient parse` first: the engine logs request text, and assistant echoes match stale image-cell phrases.
7. **Stale strings inside the patch** (cosmetic, one rebuild to fix, not worth one on its own): `fn/vision/host_vision.cpp`'s header still calls itself "M2 spike encoder … as one upstream-ggml CPU graph" although it builds per-range graphs; and `host_class`'s comment says "about 0.69 GiB a card (about 4 KV pages)", which was the design estimate — measured is 0.740 / 0.837 GiB, ≈4.7 pages.
8. **AVX-512 / AMX: neither of our boxes has them, so every number above is an AVX2+FMA number.** steamer is a Ryzen 7 5800X (`avx avx2 bmi1 bmi2 f16c fma`, `-march=native` defines exactly `__AVX__ __AVX2__ __BMI__ __BMI2__ __FMA__ __F16C__`); our other candidate host, an i3-1315U, is the same story without AVX-512. The pinned ggml *does* ship per-arch runtime probes (`ggml/src/ggml-cpu/arch/{x86,arm,powerpc,riscv,s390}/cpu-feats.cpp`, probing via `__builtin_cpu_supports`/`__cpuid`) and `GGML_CPU_ALL_VARIANTS` appears 6× in `ggml/src/ggml-cpu/CMakeLists.txt`, with `GGML_NATIVE` offered in `ggml/CMakeLists.txt:123`. So an AVX-512/VNNI/BF16 or AMX host should reach the wider kernels **with no FNFL code change** — but our build passes `-DGGML_NATIVE=ON` (Dockerfile line 106), i.e. `-march=native` against the build host, so a distributable package wants `-DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON`, and multi-variant objects must still come out fully `fng_`-prefixed. **We cannot measure that claim — we have no AVX-512 box** — so treat "faster on newer CPUs" as a property of the import, not a result. The 26 s at 1080p is what AVX2+FMA on 8 Zen 3 cores does, not a ggml ceiling.
9. **Fork surface is 25 files of hand-written graph code**, an imported pinned ggml, symbol maps, and Dockerfile gates. Our own design estimated ~12 files and was wrong. Every upstream rebase re-verifies the prefix gate and the include rule.
10. **`--fnfl-vision-host-cpus` is about predictability, not speed.** Confining the encoding thread and its team to 8 distinct physical cores measured 27,091 ms at 1080p against 26,838 ms unpinned — nothing gained on an idle box — while confining 8 threads to 4 cores cost **4.3×** at 640×480 and 2.05× at 1080p, because the threads that are not needed spin-wait on the cores they were confined to. The value is that the encoder's cores stop being the OS's choice once something else on the box is busy; the guidance the numbers support is `cpus >= threads`, which is why the default leaves placement alone. We have re-measured the encode rate under confinement and **not** the neighbours' decode; that pairing needs the engine.
11. **The f16 memory saving is arithmetic; the f16 numbers are measured.** Parity, rate and conversion cost above all came from the shipped test binary. The pinned-memory half (1,707 to ~853 MiB) follows from halving six operands and has not been read out of a running engine's banner.

---

## 7. Command-line options in this flag set

Five options, every one of them defaulting to what we run today, so a flag-off build is byte-identical to
v0.5.0 and a flag-on build with no tuning flags behaves exactly as described above. All three numeric options
validate at parse (`threads` and `slice` throw outside 1..64, `cpus` outside 0..64), and beyond the parse bounds
the engine still bounds them itself: a slice above the block count is capped by the encode loop, and a core count
above what the process is allowed to run on narrows to the allowed cores rather than failing the load.

| option | default | what it does |
|---|---|---|
| `--fnfl-vision-host` | off | move the vision weight and work classes to pinned host memory and encode there |
| `--fnfl-vision-host-threads N` | 8 | worker threads one host encode uses (`1..64`) |
| `--fnfl-vision-host-slice N` | 1 | encoder blocks a host encode finishes inside one read step; `1..64` at parse, and above the block count (27 on this projector) the encode loop caps it, which is the old single-step behaviour |
| `--fnfl-vision-host-cpus N` | 0 | confine host encoding to N cores for the duration of each encode; `0..64` at parse, 0 leaves placement alone, and an over-ask narrows to the cores this process may already run on |
| `--fnfl-vision-host-weights f32\|f16` | f32 | width of the six big matmul operands the graphs multiply |

Verbatim as they are registered in `common/arg.cpp`:

```diff
+    add_opt(common_arg(
+        {"--fnfl-vision-host"},
+        "FNFL: encode images with the host's CPU (imported ggml graphs, fn/borrowed/ggml/bridge.h) instead of the cards: "
+        "the projector's weight and work classes move to pinned host memory, about 0.69 GiB a card (about 4 KV "
+        "pages) back to the pool. Costs about 2 s for a 640x480 image and 26 s for a 1080p one on 8 cores "
+        "(default: off)",
+        [](common_params & params) { params.fnfl.vision_host = true; }
+    ).set_examples({LLAMA_EXAMPLE_SERVER}));
+    add_opt(common_arg(
+        {"--fnfl-vision-host-threads"}, "N",
+        "FNFL: worker threads a host image encode uses (--fnfl-vision-host; default: 8; 16 logical threads "
+        "measured 7% better than 8 physical ones on an 8-core box)",
+        [](common_params & params, int value) {
+            if (value < 1 || value > 64) {
+                throw std::invalid_argument("--fnfl-vision-host-threads is 1..64");
+            }
+            params.fnfl.vision_host_threads = value;
+        }
+    ).set_examples({LLAMA_EXAMPLE_SERVER}));
+    add_opt(common_arg(
+        {"--fnfl-vision-host-slice"}, "N",
+        "FNFL: encoder blocks a host image encode finishes per read step (--fnfl-vision-host; default: 1 = one "
+        "step per block, so the other slots advance between them; N at or above the block count does the whole "
+        "every other slot waits through it -- about 1 s a block at 1080p)\n"
+        "[27 blocks on the current projector profile]",
+        [](common_params & params, int value) {
+            if (value < 1 || value > 64) {
+                throw std::invalid_argument("--fnfl-vision-host-slice is 1..64");
+            }
+            params.fnfl.vision_host_slice = value;
+        }
+    ).set_examples({LLAMA_EXAMPLE_SERVER}));
+    add_opt(common_arg(
+        {"--fnfl-vision-host-cpus"}, "N",
+        "FNFL: confine the host image encoder to N cores (--fnfl-vision-host; default: 0 = unset, the encoding "
+        "thread goes wherever the OS puts it). Chosen distinct-physical-first from /sys/devices/system/cpu "
+        "topology and intersected with this process's own cpu mask, applied with sched_setaffinity on the thread "
+        "running the encode and restored when it returns: the OpenMP team inherits that mask, and the engine's "
+        "queue worker must not stay pinned between images. The engine logs the mask it observed while confined, "
+        "because the OpenMP runtime reads OMP_PLACES at library init and will not honour one set later",
+        [](common_params & params, int value) {
+            if (value < 0 || value > 64) {
+                throw std::invalid_argument("--fnfl-vision-host-cpus is 0..64");
+            }
+            params.fnfl.vision_host_cpus = value;
+        }
+    ).set_examples({LLAMA_EXAMPLE_SERVER}));
+    add_opt(common_arg(
+        {"--fnfl-vision-host-weights"}, "f32|f16",
+        "FNFL: the width of the weights a host image encode multiplies (--fnfl-vision-host; default: f32). f16 "
+        "keeps the projector's big arrays half-width and dots them against the same F32 activations, halving the "
+        "pinned encoder set -- about 1,707 MiB to about 853 MiB on this model",
+        [](common_params & params, const std::string & value) {
+            if (value == "f16") {
+                params.fnfl.vision_host_f16 = true;
+            } else if (value != "f32") {
+                throw std::invalid_argument("--fnfl-vision-host-weights is f32 or f16");
+            }
+        }
+    ).set_examples({LLAMA_EXAMPLE_SERVER}));
```

### 7.1 `--fnfl-vision-host-slice N` — the knob the slice rule needs a user to be able to turn

`advance_host` had a hardcoded `budget = 1`. It is now `budget = min(budget, cfg.fnfl.vision_host_slice)`, so
the engine's own pacing still bounds the step and a user can trade interleaving for fewer steps. One block per
step is right on a box serving several slots and wrong on a single-slot box, where it only adds step overhead.

Measured: at 640×480 the engine's range-graph chain is bitwise identical to the whole-encoder graph at
`--slice 1, 2, 3, 9, 27` — `max abs 0.000e+00 | rel L2 0.000e+00` against the `1e-4` bar we hold the chain to.
We have measured the chain equivalence out of process, not the step counter inside the engine: at slice 1 a
1080p image logs `encoded in 27 steps` today, and `budget = min(budget, N)` plus the engine's own ~100 ms step
pacing is what makes K follow N at other widths. If you would rather ship the flag with the engine-side step
count watched at N > 1, that is a fair ask and we have not done it yet.

### 7.2 `--fnfl-vision-host-cpus N` — a count, not a list

A user says "8 cores" and does not have to know this box numbers the siblings of cores 0-7 as 8-15. So the knob
takes a count: the engine reads `/proc/self/status` `Cpus_allowed_list:`, walks
`/sys/devices/system/cpu/*/topology`, chooses **distinct physical cores before SMT siblings**, intersects that
with the cores the process is already allowed to run on, and applies the result with `sched_setaffinity` on the
thread driving the encode, restoring the previous mask when the encode returns.

We first wrote this as `OMP_PLACES` / `OMP_PROC_BIND` and it was **inert**: libgomp reads those at library init,
so a flag parsed afterwards changes nothing — every thread kept its `0-15` mask and the encode times did not move
a millisecond at 2, 4 or 16 cores asked for. That is why the shipped version sets the mask itself, and why it
applies per encode rather than per process: inside the engine the thread being confined is the queue worker that
steps every other slot, and a mask left behind between images would tax decode.

Measured on the 8-core/16-thread box (Ryzen 7 5800X, AVX2+FMA only), 8 worker threads, out of process:

| asked | masks read back from `/proc` while confined | 640x480 | 1080p |
|---|---|---|---|
| unset | `0-15` on every thread | 2,034 ms | 26,838 ms |
| `--cpus 8` | `0-7` on the encoding thread and on all seven workers | 2,069 ms | 27,091 ms |
| `--cpus 4` | `0-3` on all eight threads | 8,789 ms | 54,929 ms |
| `--cpus 2` | `0-1` on all eight threads | 21,360 ms | — |

Two honest readings of that table. Pinning to eight distinct physical cores buys **nothing** on an otherwise idle
box (27.09 s against 26.84 s unpinned at 1080p, within run-to-run spread); its value is that the encoder's cores
stop being the OS's choice, which matters once something else on the box is busy. And confining to *fewer* cores
than you have threads costs far more than proportional at small images — 4.3x slower at 640x480 for half the
cores, against 2.05x at 1080p — because the worker threads that are not needed spin-wait on the cores they were
confined to. The guidance that falls out of the numbers is `cpus >= threads`, which is why the default leaves
placement alone rather than guessing a core count from the machine.

The engine logs both what it asked for and what it observed, the observation read back from each
`/proc/self/task/<tid>/status` — including `/proc/self/task` iterated as the directory it is, which an
`ifstream` walks past silently. That read-back is not decoration: it is the only way to tell a placement knob
that worked from one that parsed, and ours failed exactly that test the first time.

### 7.3 `--fnfl-vision-host-weights f32|f16` — half the pinned encoder, measured cost

The GGUF already stores `qkv`, `o`, `up`, `down`, `mm0`, `mm2` as BF16 columns, and ggml's CPU backend dots F16
weights against F32 activations itself, so `f16` keeps those six operands half-width and the graphs change only
in the type they are told. Bias, LayerNorm gain, the patch kernel and the position table stay F32 in both
modes: they are small and they are read directly.

The conversion is hand-rolled (round-to-nearest-even, subnormals, overflow) rather than an x86 intrinsic, and it
is measured at load, over every element it touched, and printed in the load banner:

```
FNFL vision: host encoder multiplies f16 (moves 1.5e-04 of the converted weights' own energy, worst single weight
1.0e+03, 1762933 of 444100608 over 1e-3, 1762934 below F16 smallest normal), 1 block per read step, cores: ...
```

The `1.0e+03` worst case is not a bug and not a quality problem, and it is why the guard is an energy measure
rather than a per-element one: 1,762,933 of 444,100,608 weights (0.4%) sit below F16's smallest normal (6.1e-5),
where the representable spacing is fixed at 2^-24 instead of relative, so a weight of 1e-11 moves by a factor of
a thousand in relative terms and by 1e-7 in absolute terms. Measured against the FP64 oracle, f16 and f32 are
indistinguishable — `320x192`: rel L2 2.448e-03 (f16) against 2.779e-03 (f32); `352x192`: 1.239e-03 against
1.152e-03 — with the published bars at rel L2 2.0e-02 and mean 5.0e-03, and the sliced engine path bitwise
identical to the whole-encoder graph in both widths. Encode rate: 1,830-1,852 ms warm at 640x480 against
2,026-2,070 ms for f32, and 25.5-26.5 s against 26.7-27.0 s at 1080p. The cost is load time (2.02-2.07 s to
convert against 1.30-1.40 s to widen) and, on our box only as arithmetic so far, about 853 MiB of pinned host
memory against 1,707 MiB: the half-width operands are exactly half the bytes, but we have not yet read the
banner number out of a running f16 engine.

We would take a view on whether the F16 path is the default a distributor should ship. Our own box runs F32 for
now because that is what has been in production since the flag turned on, and we would rather hand you a
measurement than a preference.

### 7.4 Two implementation notes from making these knobs safe

- **Weight tensors are memoized in the bridge, keyed by `(data pointer, ne0, ne1, type, rank)`.** A
  `ggml_context` frees everything it allocated at once, so a graph rebuilt for a new image geometry used to leak
  the weight tensor structs it had built on the encoder-lifetime context. The cache is now bounded by the model
  profile rather than by the number of images served, which is what made the churn harness pass 20/20 geometries.
- **The encoder's state struct is not POD**, so its init assigns fields rather than `memset`-ing the object;
  `memset` across a `std::map` member is how the first host-vision build segfaulted.

## 8. Smaller alternatives, if you would rather not take the import

- **Run without `--mmproj`** — 1.14 GiB a card back immediately, no code, and you lose vision outright. That is the right choice for a text-only deployment, and it is what a *client* can do per model too: our subagent sessions now declare `input: ["text"]`, so pi drops image blocks before they reach the engine (`(tool image omitted: model does not support images)` is what a child sees). Children cannot trigger an encode at all.
- **Keep the device encoder and shrink only `vision work (VIS1)`** — the scratch is 274.0 MiB a card of the 1.14 GiB. That would need a smaller lane geometry (`lane_rows_` 8192 / 4096), not host placement, and it gives up less capacity. We did not evaluate it.
- **Do it properly upstream** — get encode work off the queue thread: per-slot or per-lane encoder instances driven asynchronously, so a read step never contains encoder blocks. The alternative is making a block interruptible, since the block is currently the finest yield point the scheduler has. Either removes the stall by construction and makes the slice rule unnecessary; either is the version I would expect you to prefer over an imported ggml plus symbol renaming.

---

## 9. Questions

1. Which seam do you want: a placement class (`VIS1` on host, what this patch does), or an `mtmd`-shaped encoder behind the same host/device classes so an upstream `mtmd` port drops in later?
2. Is per-slot encoder ownership acceptable memory-wise, or is the intended fix running encode work off the queue thread (or making a block interruptible)? The neighbour stall is not fixable from the client side, so one of those is needed before this is a good default for a busy multi-slot box.
3. Should slice, chunk size, graph-cache cap and weight precision be flags, or derived internally? We made slice and weight precision flags and left chunk size and the cache cap internal — but that is a preference, not a finding. The cap (`fn/vision/host_vision.cpp:526`) is 32 because per-block slicing wants 27 range graphs plus patch-embed and merger resident at once, and eviction costs a rebuild the comment measures at ~1 ms, so it may read better derived from the slice rule than exposed.
4. Should the imported ggml build with `GGML_NATIVE=OFF` + `GGML_CPU_ALL_VARIANTS=ON` so the CPU encoder dispatches per host, and is symbol privatisation compatible with a multi-variant build?
5. Should `docs/fnfl/server.md` list `--mmproj-offload` / `-mmdev` as accepted-but-without-effect?

## 10. Lineage and attachments

- **Also on this branch, and not part of this patch**: the two image-path fixes for the bugs **@odyssey1794** reported
  in [issue #4](https://github.com/bitexploder/fnfl-v100/issues/4) — commit `de6f0fd`, five files, `+102 / -5`, with
  the `fnfl-splice-test` regression test, and shipped as `patches/fnfl-issue4-image-fix.patch`
  (md5 `9a26a6d9f123f1ac151eda2b2f4feeae`). Credit for finding both bugs is theirs; the report is still open and
  upstream has merged nothing since `v0.5.0`.
- **Patch**: `fnfl-vish-host.patch` — 25 files, **+2,813 / −9**, 154,659 B, md5 `d8ab73a628938f03d1ca6a0cc9763b40`. Shares only `tools/server/server-context.cpp` with our issue #4 patch and applies cleanly on top of it.
- **Imported ggml**: pinned snapshot `ggml-0f72a86.tgz`, md5 `4ea9f72acf765c256ca193c4d729d61a`, built CPU-only and static, all symbols prefixed, `ggml-base / ggml-cpu / ggml` linked in that order.
- **Running on the box today**: `fnfl:0.5.0-steamer.6` (image `e25e7ff7b1c1`), flag-on, since 2026-12-01T00:24Z. It carries the switch, the clamp at one block per step and the threads flag; it does **not** carry `--fnfl-vision-host-cpus` or `--fnfl-vision-host-weights`.
- **Measured on**: `fnfl:0.5.0-steamer.9` (image `c6896928772d`), built from the attached patch, out of process with `fnfl-host-vision-test` against `mmproj-Qwen3.8-Flash-Next-BF16.gguf`. Every rate, mask, conversion and parity number in this issue is from that image's test binary.
- **Claimed but not yet measured**, and flagged at each place it appears: `encoded in K steps` following N inside the engine for N > 1, and a running engine's pinned-memory banner under `--fnfl-vision-host-weights f16`.
