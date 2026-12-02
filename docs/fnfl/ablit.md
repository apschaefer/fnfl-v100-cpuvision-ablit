# Running the abliterated Qwen3.8-Flash-Next

We serve an abliterated build of the Flash-Next checkpoint: SC117's
`Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF`, IQ3_XXS split into two shards. The abliteration is the reason the
engine will not open the file as published, so this directory carries the tool that makes it loadable.

`tools/ablit/` is that tool. It is written for our box — paths under `/home/clorox/docker/ai/models/flash-next`, an
ssh to the engine host in `check-ablit-load.sh` — so read the scripts before running them anywhere else.

## Why the published file is refused

The release promoted **all 48 `blk.N.ffn_down_shexp.weight` tensors to Q8_0**. FNFL compiles expert down-pairs
(routed, shared) only as

```
(iq4_nl, iq4_nl)  (q2_0, iq4_nl)  (q2_0, q2_0)  (iq4_nl, q2_0)  (q8_0, q8_0)   # the last is MTP layer 48
```

in every instantiation set (`fn/kernels/experts/experts_inst.h` at `v0.5.0`), and `fn::experts::fmt`
(`experts.h:91`) lists the 11 formats any kernel exists for. `(IQ4_NL, Q8_0)` and `(Q2_0, Q8_0)` are not among
them, so the load fails before it starts: there is no kernel to compile for the shapes the file asks for.

The release also promoted `ssm_out` and `attn_output` to Q8_0. Those are dense tensors and they are fine —
`fn::dense::fmt` has `q8_0` and the expert profile does not gate them.

## What the repair does

`abl-repair.py` re-encodes exactly those 48 shared-down tensors at the quantised type the deployed IQ3_XXS profile
carries **at that layer** — 40 layers IQ4_NL, 8 layers Q2_0, which `abl_q2scan.py` finds — and carries SC117's
abliterated *values* across the re-encode. Codec semantics are the fork's own (`ggml-quants.c`, `ggml-common.h` at
`v0.5.0`), not a library's guess. Layer-exact rather than combination-only, so the file satisfies the compiled table
under either reading of it.

Run it in report mode first. It compares the published shard against the base IQ3_XXS shard tensor by tensor and
writes a report; `--mode write` produces the repaired file. On the file we serve, the repaired tensors against the
published ones: mean relative RMSE 0.152, worst 0.417, direction projection 0.851 mean and 0.581 minimum — i.e. the
values moved by re-quantisation, but the abliteration direction survived.

`abl-selftest.py` is the gate on the codec itself: take a tensor from the base file, re-encode it, and check that it
round-trips. If the self-test fails, do not trust the repair.

## Run book

```sh
# 1. download the release with pinned checksums (idempotent, 4 h deadline)
tools/ablit/dl-ablit-icheck.sh

# 2. prove the codec round-trips before touching anything
tools/ablit/abl-selftest.py

# 3. report only: what differs from base, and what the repair would change
tools/ablit/abl-repair.py

# 4. write the repaired shard 1 and stage unchanged shard 2 beside it
tools/ablit/run-abl-write.sh

# 5. repoint the engine (validates compose; recreates only if already running)
tools/ablit/switch-fnfl.sh repaired

# 6. prove what actually loaded
tools/ablit/check-ablit-load.sh
tools/ablit/switch-fnfl.sh base            # and back to repaired the same way
```

`run-abl-write.sh` never touches the published directory. It writes beside it into `ABLIT-IQ3_XXS_repaired/` and
copies shard 2 unchanged, because llama.cpp resolves a split model by sibling filename: shard 1 alone is not a model.

`switch-fnfl.sh` takes `base | ablit | repaired`. `ablit` is kept as an option because it documents the failure: it
is the published file, and FNFL refuses it.

## Things that will bite you

- **Use the base shared MTP draft, not SC117's self-contained one.** The release ships a draft that defines its own
  `output.weight` and `token_embd.weight`, and those collide with the main model's tensors when FNFL merges the
  tables (`GGUF tensor 'output.weight' appears twice`). All three targets use
  `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`.
- **The mmproj is the base one.** The release does not ship a projector; we point `--mmproj` at the shared
  `mmproj-Qwen3.8-Flash-Next-BF16.gguf`.
- **The repair is tied to this release at this quant.** It knows the published file promoted 48 shared-down tensors
  and it targets the profile compiled into FNFL `v0.5.0`. A re-release at a different quant, or a FNFL version whose
  instantiation set changed, means re-reading `experts_inst.h` and `experts.h` before trusting the tool. It refuses
  to guess: if the tensors it expected are not the tensors it found, it says so.
- **The eval harness stayed out of this branch.** `abl-eval/` (the refusal and hard-question suites we scored the
  repaired file against) is 1.8 MB of scripts and run outputs and lives in our operational notes rather than here.
  What is committed is the code needed to download, repair, swap and verify, not the scoring rig.
