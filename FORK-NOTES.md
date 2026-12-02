# fnfl-v100-cpuvision-ablit

This is a fork of [bitexploder/fnfl-v100](https://github.com/bitexploder/fnfl-v100) carrying the stack that
actually runs on our box: a 2x Tesla V100 steamer serving Qwen3.8-Flash-Next IQ3_XXS, abliterated, with the
vision projector's encoder on the host CPU.

`main` here tracks upstream (`v0.5.0`, `765d857`). Our work is on **`cpuvision-ablit`**, stacked on that same
commit, so `git diff main..cpuvision-ablit` is exactly the fork.

The story version — what we changed, why, what it cost, and how the abliterated weights were tested — is
`docs/fnfl/fork-writeup.md`, written for someone who wants the reasoning before the commands.

## What is on the branch

| commit | what it is |
| --- | --- |
| `server: fix image-count cap and image-row shift after answer splice (issue #4)` | the two image-path bugs **@odyssey1794** reported upstream in [issue #4](https://github.com/bitexploder/fnfl-v100/issues/4) — credit for finding them is theirs: the hard 8-image cap enforced before the projector's real limit was consulted, and image rows not moving when a generated answer replaced its re-rendered prompt rows. Includes `fnfl-splice-test`. Upstream has merged nothing since `v0.5.0`, so this branch is where the fix lives; the report itself is still open. |
| `vision: run the projector's encoder on the host CPU (--fnfl-vision-host)` | default-off switch that moves `vision weights (VIS1)` and `vision work (VIS1)` into pinned host memory, freeing 0.740 / 0.837 GiB per card (about 4.7 KV pages). Built on upstream ggml's CPU backend, imported at a pinned commit and renamed into a private `fng_` namespace. |
| `docker: the build that produced the image we run, plus the pinned ggml import` | upstream ships no Dockerfile, so here is ours, plus `tools/get-ggml.sh`, `docker/ggml-pin.txt`, a compose sample and the two patch files as they were applied. |
| `tools: the code that let us run the abliterated Qwen3.8-Flash-Next` | SC117's abliterated IQ3_XXS release is refused at load by FNFL's compiled expert profile; `tools/ablit/abl-repair.py` re-encodes the 48 offending tensors so it is accepted, with the abliteration preserved. |
| `docs/server.md: document --fnfl-vision-host and its four tuning options` | upstream's flag doc did not know about the switch; it now does, with the measurements behind the guidance. |
| `docs: how to build this fork, how to run the abliterated model, and the two write-ups` | `FORK-NOTES.md`, `docs/fnfl/ablit.md`, and the host-encoder write-ups. |

## Build it

The Dockerfile's build context is flat: it wants itself, the two patch files and the pinned ggml tar all at the
context root. Stage that in one directory and build:

```sh
tools/get-ggml.sh                                    # fetches and verifies the pinned ggml subtree
CTX=$(mktemp -d)
cp docker/Dockerfile patches/*.patch ggml-0f72a86.tgz "$CTX"/
docker build -t fnfl:local "$CTX"
```

`tools/get-ggml.sh` verifies the subtree by the sha256 of its extracted contents, not by the archive's bytes, and
refuses to continue if the pin does not match — see `docker/ggml-pin.txt`. The build runs the CPU-only regression
test before it links `llama-server`, syntax-checks the host encoder before `nvcc` sees anything, and fails if the
renamed ggml archives are missing.

Note that the patches in `patches/` are the same changes that are already committed on this branch. The tested
Dockerfile builds from a clean `v0.5.0` clone and applies them, which is how our images were produced; building
from this branch's own tree instead is the obvious next step and has not been tested here.

## Run it

```sh
docker run --rm --gpus all -p 8190:8080 \
  -v /path/to/models:/models:ro \
  fnfl:local ./build-fnfl/bin/llama-server \
    --host 0.0.0.0 --port 8080 \
    --model /models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    -md /models/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
    --fnfl-draft-subset /work/models/draft-vocab-qwen3.8-flash-next.txt \
    -np 3 -c 344064 --jinja \
    --mmproj /models/IQ3_XXS/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
    --fnfl-spec-d 2 --fnfl-draft-attention sparse --fnfl-ple-table lazy --temp 1.0
```

`docker/docker-compose.sample.yaml` is the launch line running on our box, including the host encoder
(`--fnfl-vision-host --fnfl-vision-host-threads 8`) and the repaired abliterated shard. `docs/fnfl/server.md` now
documents the vision flags; `docs/fnfl/ablit.md` covers the abliterated weights; `docs/fnfl/host-vision.md` is the
self-contained implementation notes for the host encoder, and `docs/fnfl/issue-host-encoder.md` the longer version
with the measurement tables.

## What we measured, and what hurts

The host encoder is not free. Prize: pool free after load goes from 0.545 / 0.446 GiB per card to 1.285 / 1.283.
Cost: a 640x480 image encodes in about 2.03 s instead of 42.6 ms, 1920x1088 in about 26.8 s instead of a quarter
second, and while a host encode runs other slots decode at 43-46 tok/s instead of 72-109 — the engine has one
encoder shared by all slots and it runs inside a single queue-thread yield, so the neighbours wait for it. That tax
is paid only by reads that carry an image (a new image turn, a restart, a compaction, an eviction, a checkpoint
restore). Host RAM becomes the binding constraint: `MemAvailable` on our box went from 59.9 GiB to a low water of
9.40 GiB. We run it anyway, with our subagent tier capped to text-only input, because the pages were the shortage.

Two things in these notes are claimed but not yet measured in a running engine: `--fnfl-vision-host-slice N` for
`N > 1` (the standalone tool is bitwise at every chunk width, and the engine has only been run at the default of 1),
and the pinned-memory banner under `--fnfl-vision-host-weights f16`. Neither AVX-512 nor AMX is claimed: this box is
AVX2 + FMA and the build passes `-DGGML_NATIVE=ON`, so the binary is compiled for the machine that built it.

## Credentials

Nothing secret is committed. Model weights stay out of the repo; the compose sample carries paths and engine
settings, not keys; the scripts reference hosts and directories by name. The ablit scripts run on our host, so they
carry our paths (`/home/clorox/docker/ai/models/flash-next`, an ssh key path) — paths, not secrets.
