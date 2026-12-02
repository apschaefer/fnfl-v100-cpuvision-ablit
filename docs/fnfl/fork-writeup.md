# FNFL with the vision encoder on the CPU, plus abliterated weights that actually load

Repository: <https://github.com/apschaefer/fnfl-v100-cpuvision-ablit> — branch **`cpuvision-ablit`**.
Upstream is <https://github.com/bitexploder/fnfl-v100>. On this fork `main` still sits exactly on upstream
`v0.5.0` (`765d857`), so `git diff main..cpuvision-ablit` is the whole fork and nothing else. Six commits,
stacked on that tag.

This write-up is the high-level tour. The details — measurements, gates, the traps that cost me a rebuild each —
are in the repo: `FORK-NOTES.md` at the root, `docs/fnfl/host-vision.md` for the host encoder, and
`docs/fnfl/ablit.md` for the weights.

## 1. Vision on the host CPU

**The problem was card memory that gets spent before anyone sends an image.** FNFL puts the vision projector on
the cards — its weights, its work buffers and its staging area are device classes in the engine's placement plan.
On my box (two Tesla V100-PCIE-32GB serving Qwen3.8-Flash-Next IQ3_XXS) that costs 0.740 GiB on card 0 and 0.837
GiB on card 1 whether or not a single image has been requested. Those cards are already full, so that memory comes
straight out of the KV pool, which is the resource that actually decides whether a session can keep going: a
`needs 11 more pages` refusal is the engine saying it cannot give a slot contiguous room, and it says it most often
after a long session has been compacted or restarted and has to re-read its own history.

**So I made the encoder run on the host instead**, behind a switch that defaults to off. With the flag on, the
vision weight and work classes are placed in pinned host memory and the pages come back: free memory after load
went from 0.545 / 0.446 GiB per card to 1.285 / 1.283, which is about 4.7 pages of a 21-page pool.

The part upstream will care about: **there is no CPU graph path in this tree to switch on.** FNFL vendors
llama.cpp wholesale but strips ggml down to the GGUF reader — no tensor compute — and llama.cpp's `tools/mtmd`
multimodal library, which is where a CPU encoder would live, is not vendored at all. llama.cpp's
`--mmproj-offload` flag exists in the argument parser and does nothing here, because FNFL decides placement itself.
What I did instead:

- Import upstream ggml's CPU backend as **source**, at a pinned commit (`0f72a86`, ggml 1.1.1), build it CPU-only
  and static, and rename every symbol it defines into a private `fng_` namespace with `objcopy`. The rename is not
  cosmetic: the vendored ggml exports 451 `ggml_*`/`gguf_*` definitions, 341 of them shared with the version I
  imported, and `ggml_tensor`, `ggml_type` and `ggml_backend_reg` changed layouts between the two — a call bound to
  the wrong layout is memory corruption, not a link error.
- Put a single bridge file between them (`fn/borrowed/ggml/bridge.cpp`), the only place in the fork allowed to know
  ggml exists. It exposes opaque handles, and the encoder below it never includes a ggml header. FNFL already
  enforces that door with a build-time include checker, which is what made this shape natural rather than invented.
- Build the same 27-block encoder the engine runs on the cards, as ggml graphs — patch embed, position resize, the
  blocks, the 2x2 merge, the merger — with FNFL's own semantics where an upstream port would have drifted. The
  rope pairing and base are FNFL's, not llama.cpp's; the flash-attention operands have to be laid out `(d, tokens,
  heads)` because the axes are positional; rope output has to be an op result and not a write into a preallocated
  leaf or the producer subgraph gets orphaned.
- Teach the engine's vision service the host branch, and **advance one encoder block per read step.** The engine has
  one encoder shared by every slot and it runs inside a single queue-thread yield, so a whole 27-block graph in one
  step means every other slot waits for it. One block per step keeps the step legal: a 27-block image now logs
  `encoded in 27 steps`.

Five options, every default reproducing today's behaviour exactly:

```
--fnfl-vision-host                     turn it on
--fnfl-vision-host-threads N           worker threads a host encode uses (default 8)
--fnfl-vision-host-slice N             encoder blocks one read step finishes (default 1)
--fnfl-vision-host-cpus N              cores to confine those threads to (default 0, leave placement alone)
--fnfl-vision-host-weights f32|f16     weight width in the graphs (default f32)
```

**What it costs, plainly.** A 640x480 image encodes in about 2.03 s on the host against 42.6 ms on the cards;
1920x1088 takes about 26.8 s against a quarter of a second. And while a host encode is running, the other slots
decode at 43-46 tokens/s instead of 72-109, because the queue worker is inside the encode and cannot step them.
That is not a tuning bug and pinning does not fix it — during a stall I measured 7.8 of 16 cores busy, so the
cores were idle and the schedule was the constraint. It is the honest weakness of this design and the thing I would
fix in the engine next. The tax is paid only by reads that carry an image — a new image-bearing turn, a restart, a
compaction, an eviction, a checkpoint restore — never by an ordinary turn or a text-only request, and CPU encoding
does not make images cheaper to hold: 1920x1088 still bills about 2,042 prompt tokens wherever it was encoded. Host
RAM becomes the binding resource instead of VRAM; my `MemAvailable` low water went from 59.9 GiB to 9.40 GiB. I run
it anyway, and I capped my subagent tier to text-only input, because pool pages were the thing I was short of.

**How I know it is faithful.** FNFL ships an FP64 CPU reference implementation used as its test oracle, and published
per-stage tolerance bars. The host encoder is compared against that oracle and against the whole-encoder graph at
three geometries, and it lands inside FNFL's own bounds (relative L2 7.7e-4 against the oracle at 640x480), while
the engine's per-block range chain matches the whole graph bitwise. Two bugs came out of the first flag-on engine
run — a weight-tensor leak that aborted the engine after a handful of images, and a `memset` on a struct holding a
`std::map` — and both were reproduced and fixed in a standalone harness before I spent another restart on them.

## 2. Getting the abliterated checkpoint to load

I wanted to serve SC117's `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` (IQ3_XXS, two shards) instead of the base
checkpoint. **FNFL refuses the published file outright, and the reason is a quantisation format.** The release
promoted all 48 `blk.N.ffn_down_shexp.weight` tensors to Q8_0. FNFL compiles expert down-pairs only as
`(iq4_nl, iq4_nl)`, `(q2_0, iq4_nl)`, `(q2_0, q2_0)`, `(iq4_nl, q2_0)` — with `(q8_0, q8_0)` reserved for the MTP
layer — so `(IQ4_NL, Q8_0)` and `(Q2_0, Q8_0)` have no kernel in any instantiation set, and the load fails before
it starts. Nothing about the abliteration itself is the problem; it is that the release was quantised in a shape
this engine cannot run.

So `tools/ablit/abl-repair.py` re-encodes exactly those 48 tensors at the format the deployed IQ3_XXS profile
carries **at that layer** (40 layers IQ4_NL, 8 layers Q2_0), carrying the abliterated *values* across the
re-encode and using FNFL's own codec semantics. Layer-exact rather than combination-only, so the file satisfies the
compiled table under either reading of it. The two dense tensors the release also promoted (`ssm_out`,
`attn_output`) stay Q8_0: dense tensors have a Q8_0 kernel and the expert profile does not gate them.

Testing went in this order, and each step gates the next:

1. **Download with pinned checksums**, deadline-bounded and idempotent, so a truncated file cannot masquerade as a
   model.
2. **Codec self-test**: take a tensor from the *base* checkpoint, re-encode it with the same code path, and check it
   round-trips. If that fails, the repair is not trustworthy and nothing downstream runs.
3. **Report mode**: compare the published shard against the base shard tensor by tensor and write a report, without
   touching any file. This is where you see which tensors differ and by how much. On the file I serve: mean relative
   RMSE 0.152, worst 0.417, direction projection 0.851 mean and 0.581 minimum across the 48 re-encoded tensors —
   values moved by re-quantisation, abliteration direction intact.
4. **Write mode**, into a separate tree beside the original, staging the unchanged shard 2 next to it because
   llama.cpp resolves a split model by sibling filename. The published directory is never modified.
5. **Repoint the engine** with a script that rewrites the compose model paths, validates the compose file, and
   recreates the container only if it is already running. It takes `base`, `ablit` or `repaired` — `ablit` is kept
   as an option precisely because it documents the refusal.
6. **Prove what actually loaded**, read-only: ask the engine which model it is serving and check the load log, rather
   than trusting that the compose file was applied.

Three things worth knowing before you try it. Use the **base shared MTP draft**, not the release's self-contained
one: that draft defines its own `output.weight` and `token_embd.weight`, which collide with the main model's tensors
when FNFL merges the tables (`GGUF tensor 'output.weight' appears twice`). The projector is the shared base one. And
the repair is tied to this release at this quant and to FNFL `v0.5.0`'s instantiation set; a re-release or an engine
change means re-reading `experts_inst.h` before trusting it — the tool refuses to guess and tells you when the
tensors it expected are not the tensors it found. The scoring rig I used to compare base, published and repaired on
refusal and hard-question suites is not in this branch; what is committed is the code needed to download, repair,
swap and verify.

## 3. Yes, Docker came with it

**Upstream ships no Dockerfile**, so the fork adds one (`docker/Dockerfile`) and that file is the recipe my images
were built from. It clones `v0.5.0`, applies the two patch files, builds the pinned ggml CPU-only and renames its
symbols, gives the host encoder's own sources a `-fsyntax-only` pass *before* `nvcc` sees anything, runs the
CPU-only regression test before `llama-server` is even linked, and then copies the built `bin/` into the CUDA
runtime image. Three gotchas are commented where they bite: clearing `LLAMA_UI_ARCHIVE` is required rather than
tidiness (the UI asset target runs even with the UI off and hard-fails on the preset's archive path — my first
build died at `[241/280]` on exactly that), pinning the CUDA 12.9 compiler because the preset hardcodes 12.8, and
`-j8` because 16 concurrent `nvcc` jobs risk OOM while the model files sit in page cache. The runtime image needs
`libgomp1`: the imported ggml CPU archive is static but built with OpenMP, and without it the server dies at exec
with `libgomp.so.1: cannot open shared object file`.

The build wants a flat context — Dockerfile, the two patch files, and the pinned ggml tar all at the root — so
`FORK-NOTES.md` gives the three commands to stage it. I deliberately did **not** commit the 4.2 MB ggml tar:
`tools/get-ggml.sh` fetches the pinned subtree and verifies it by the sha256 of its extracted *contents* rather than
of the archive, because a hand-packed tar and a `git archive` of the same commit differ byte for byte, and
`docker/ggml-pin.txt` records the commit, the tree digest, and the md5 of the exact tar these images were built
from. `docker/docker-compose.sample.yaml` is my launch line, and `docker/.env.sample` the four variables it reads.

## 4. Bugs I filed upstream

Two image-handling bugs were fixed here first and sent upstream as
[issue #4](https://github.com/bitexploder/fnfl-v100/issues/4): the server capped a request at 8 images *before* the
projector's own limit was consulted, and the splice that replaces a generated answer with its re-rendered prompt
rows did not move the image rows with them, which leaves stale image cells that the engine then reads as missing
image data. Both are on this branch with a CPU-only regression test that runs early in the build. The second one
finally showed itself live: 36 `N splice(s) moved the prompt's N image(s)` events in a 45-minute window, including
one that moved an image to cell 79283 and the encoder line proving it then used cell 79283, with zero
stale-image-cell refusals.

## 5. What is claimed but not measured

- The engine has only ever been run at `--fnfl-vision-host-slice 1`. The standalone tool is bitwise identical at
  every chunk width, but I have not swept slice inside the engine.
- The pinned-memory banner under `--fnfl-vision-host-weights f16` is arithmetic (operand widths, about 853 MiB
  against 1707 MiB) rather than a banner reading I have taken. Rate, parity and conversion cost for f16 are
  measured.
- No AVX-512 or AMX claim. This box is AVX2 + FMA and the build passes `-DGGML_NATIVE=ON`, so the binary is compiled
  for the machine that built it; on a wider-ISA host the imported ggml would use more, but I have not run it there.
- The scripts in `tools/ablit/` carry my host's paths and one ssh identity. They are paths, not secrets, but they
  are mine and you will edit them.

## 6. How this work was done, and what that means for trusting it

Every measurement, patch, build and diagnosis behind this branch was produced through **FNFL itself** — the engine
running on this box, driven from a local agent harness — with **no frontier models involved**. That is the point of
the exercise as much as a property of the result, but it is also a caveat: there was no second opinion from a large
hosted model, and there is no independent audit of my reasoning here. **Mistakes may well exist.** Where a number is
quoted it came from a log line, a test binary's output or a build log on this machine, and where a claim is not yet
measured I have said so above rather than smoothing it over.

For what it is worth, it is performing well for me. Two days of agent traffic on the host encoder — about seventeen
hours of actual running time, since the box powers off when it is idle — with restart count zero, no engine errors,
no asserts, no out-of-memory failures and no image-count refusals. It did not end page refusals, and I would not
pretend it did: five in the last 24 hours, every one of them a deep session trying to re-read between 147,002 and
196,610 cells (three of them asking for 7, 8 and 12 more pages than the pool could give), which is the geometry of
my deep sessions rather than anything the host encoder did — alongside 48 idle-slot reclaims and 71 host encodes in
the same window, so the tax is being paid and the pool is still tight. The pages I bought are real headroom, they
are not a guarantee, and that is the honest state of it. The next thing I would do is on
the engine side — get the shared encoder off the queue thread so a 26-second image stops costing its neighbours
their decode rate — and, if anyone upstream wants it, the host-vision patch is a fork diff against `v0.5.0` that
applies cleanly on top of issue #4 and touches one file in common with it.
