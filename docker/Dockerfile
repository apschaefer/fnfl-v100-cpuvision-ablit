# syntax=docker/dockerfile:1.6
# FNFL (github bitexploder/fnfl-v100) for steamer — 192.168.42.122, two Tesla V100 PCIe 32GB.
#
# Successor to the firehazard image `fnfl:v100-main-20260916` (that build tree at
# /home/clorox/docker/fnfl/repo on 192.168.42.145 is gone; firehazard is offline).
# Built from an upstream tag instead of a working tree, because the old image's
# labels (commit 471049d / dirty-20260916-0908) do not exist upstream.
#
#   docker build -t fnfl:0.5.0-steamer.2 .     # .2 = carries the local issue #4 image patch (see PATCH-stage note)
#   docker build -t fnfl:0.5.0-steamer.3 .     # .3 = .2 plus the VISH host-projector patch (see GGML stage note)
#   docker compose --profile fnfl build          # from /home/clorox/docker/ai
#
# Requirements (docs/fnfl/build.md @ v0.5.0 (requirements identical to v0.4.0)): CUDA 12.x (CUDA 13 dropped sm_70),
# gcc/g++-14, CMake >= 3.23 (preset version 4), Ninja, OpenSSL headers (optional),
# UCX + pkg-config (REQUIRED even for a one-machine build).
ARG CUDA_BASE=nvidia/cuda:12.9.1-devel-ubuntu24.04
FROM ${CUDA_BASE} AS build

ARG FNFL_REPO=https://github.com/bitexploder/fnfl-v100.git
ARG FNFL_REF=v0.5.0
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates git curl cmake ninja-build pkg-config \
      gcc-14 g++-14 libssl-dev libucx-dev python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
RUN git clone --depth 1 --branch "${FNFL_REF}" "${FNFL_REPO}" /work/fnfl \
    && git -C /work/fnfl log -1 --format='FNFL source %h %s'

# PATCH stage — local diff for upstream issue #4, built against ${FNFL_REF}=v0.5.0 (verified 2026-11-29 against the
# clean tag: `git apply --check` clean, fnfl-splice-test 27 PASS on stock and 28 PASS with the patch, gcc 14).
#   Bug 1 — the 8-image per-request cap is too low for an agent turn (one upload plus its tool screenshots); ours
#           returned "400 too many images: at most 8 a request" 5 times in our own transcripts. Raised to 16; the
#           request body limit in server-common.h is derived from the constant, so it follows (213 MB -> ~435 MB).
#   Bug 2 — serious. A BG2 splice rewrites the prompt's tokens and can change its length, but server_task::images
#           still carries the cells computed before it, so the next read refuses the request: "image N: cell M holds
#           token X, not the image token 248056" (8 occurrences in our transcripts, 2026-11-10..23). The patch makes
#           the splice report where it moved the prompt and moves the cells; the regression test ships with it.
# `git apply --check` is the drift alarm, not ceremony: if it fails after FNFL_REF moves, upstream either landed the
# fix or relocated the code — re-read https://github.com/bitexploder/fnfl-v100/issues/4 and DROP the patch rather than
# re-basing it blind. Upstream has only `main` (tip 765d857 == v0.5.0) as of 2026-11-29, so this is a fork diff.
COPY fnfl-issue4-image-fix.patch /work/fnfl-issue4-image-fix.patch
RUN git -C /work/fnfl apply --check --verbose /work/fnfl-issue4-image-fix.patch \
    && git -C /work/fnfl apply /work/fnfl-issue4-image-fix.patch \
    && git -C /work/fnfl apply -R --check /work/fnfl-issue4-image-fix.patch \
    && echo 'issue #4 patch applied; reverse-check OK'

# PATCH stage 2 — VISH: the projector's encoder on the host's CPU, behind --fnfl-vision-host (default off), built
# against ${FNFL_REF}=v0.5.0 with the issue #4 patch above already applied (verified 2026-11-30 the same way:
# `git apply --check` clean against the clean tag, and against the tag plus issue #4, which is what this image
# builds — the two patches touch all but one file (tools/server/server-context.cpp: both add a leg to the
# launch-params copy), so they stack). 25 files against v0.5.0; the exact stat and md5 live with the write-up in
# /home/clorox/ai/Servers/steamer/fnfl/cpu-vision-m2-design-2026-11-30.md.
#
# What it does, and what it does not do. With the flag off — the default, and how this box runs today — the
# placement predicate, the encoder step machine and the image-token row all take the branch they take now: the
# flag is one bool through load_params to model::host_class and vision_service::host_. With it on, the two vision
# classes that live on the cards ("vision weights", "vision work": 433 MiB + 274 MiB a card) move to pinned host
# memory instead and the projector's graphs run on the CPU through the imported ggml below. The classes are still
# reserved and still accounted for by state.h's plan; only their placement differs. Three more flags tune it to
# a box: --fnfl-vision-host-threads N (worker threads, default 8), --fnfl-vision-host-slice N (encoder blocks a
# read step finishes, default 1 = yield between every block), --fnfl-vision-host-cpus N (confine those threads
# to N cores chosen distinct-physical-first, default 0 = leave placement alone), and
# --fnfl-vision-host-weights f32|f16 (default f32; f16 halves the pinned encoder set). Off, every default
# reproduces the historical behaviour byte for byte. On, the honest cost is that a host encode runs inside one
# read step, so a 1080p image stalls the other slots for its encode time until blocks run off the queue thread.
COPY fnfl-vish-host.patch /work/fnfl-vish-host.patch
RUN git -C /work/fnfl apply --check --verbose /work/fnfl-vish-host.patch \
    && git -C /work/fnfl apply /work/fnfl-vish-host.patch \
    && git -C /work/fnfl apply -R --check /work/fnfl-vish-host.patch \
    && echo 'VISH patch applied; reverse-check OK'

# GGML stage (VISH): the imported CPU backend. Upstream ggml at 0f72a86 (ggml 1.1.1) arrives as a pinned tar
# (ggml-0f72a86.tgz, 4,248,662 B, md5 4ea9f72acf765c256ca193c4d729d61a — the ggml/ subtree of that commit, taken
# 2026-11-30, so the build needs no network and no second clone). Built CPU-only and static, then every symbol is
# renamed with a generated symbol map: every name the archive DEFINES moves behind fng_, and so do the
# undefined ggml/gguf names that cross between the three archives (renaming only one side of those would
# leave libggml-cpu calling vendored 0.24 ggml through 1.1.1's layouts). Every OTHER undefined name is left
# exactly as it is - the first attempt prefixed them too and died on libstdc++'s thread-local
# __once_callable: "TLS transition from R_X86_64_TLSGD to R_X86_64_GOTTPOFF against
# `fng__ZSt15__once_callable' failed ... failed to set dynamic section sizes" (measured 2026-11-30).
# The map file format is its own trap: objcopy 2.42's --redefine-syms wants whitespace-separated "old new"
# names the three archives define between them is built from the archives themselves, because filtering the
# cross-archive references by ^(ggml|gguf)_ is not enough - ggml's internals are full of plain C names like
# quantize_row_f8_e4m3_ref, and renaming the definition without the caller produced exactly the split the
# first engine-side link reported: "in function `fng_quantize_row_f8_e4m3': undefined reference to
# `quantize_row_f8_e4m3_ref'" (measured 2026-11-30). The extraction awk avoids interval expressions for the
# same class of silent-zero reason: this image's awk is mawk 1.3.4, which reads {8,16} literally and matched
# 0 of 2,529 defined-symbol lines (measured 2026-11-30), shipping a half-prefixed library. Both maps here
# come from nm, so a silent skip cannot hide a rename we needed - and the two gates below fail the build if
# a rename did not land. The rename is the collision fix, not hygiene: the ggml this fork
# vendors (0.24.0) exports 451 ggml_*/gguf_* names, 341 of them shared with 1.1.1 — ggml_init, ggml_free,
# ggml_new_tensor_{1d,2d,3d,4d}, ggml_nbytes among them — and ggml_tensor's layout differs between the two
# versions, so a mis-bound call is memory corruption rather than a link error. libllama imports none of these
# names dynamically (measured: 0 ggml_*/gguf_* NEEDED), which is why two versions can share one binary at all.
# The gate below is what makes the rename load-bearing: any surviving unprefixed definition fails the build.
# fn/borrowed/ggml/bridge.h is the only header in the fork allowed to name ggml (fn/tools/check-includes.py
# exempts fn/borrowed/, and nothing there includes a ggml-cuda or ggml-quants header).
#
# The two configure flags and the ggml.pc.in stub are not decoration: the tar is the standalone ggml subtree, and
# its CMakeLists force-sets GGML_STANDALONE, which then add_subdirectory()s tests/ and examples/ that the subtree
# does not carry (measured: "CMake Error at CMakeLists.txt:317 (add_subdirectory)"). This is the same recipe that
# built the 1.1.1 CPU libs the M2 spike benchmarked, plus -fPIC for the static archives.
COPY ggml-0f72a86.tgz /work/ggml.tgz
RUN set -eux; \
    apt-get update && apt-get install -y --no-install-recommends binutils && rm -rf /var/lib/apt/lists/*; \
    mkdir -p /work/ggmlsrc /work/fnflggml/include/fnflggml /work/fnflggml/lib; \
    tar -xzf /work/ggml.tgz -C /work/ggmlsrc --strip-components=1; \
    [ -f /work/ggmlsrc/ggml.pc.in ] || printf 'Name: ggml\nDescription: ggml is a fast tensor library\nURL: https://github.com/ggml-org/llama.cpp\nVersion: @PROJECT_VERSION@\nCflags: -I@ggml_INSTALL_INCLUDEDIR@\nLibs: -L@ggml_INSTALL_LIBDIR@ -lggml\n' > /work/ggmlsrc/ggml.pc.in; \
    cmake -S /work/ggmlsrc -B /work/ggmlbuild -GNinja -DCMAKE_BUILD_TYPE=Release \
          -DBUILD_SHARED_LIBS=OFF -DGGML_STATIC=ON -DGGML_NATIVE=ON -DGGML_LLAMAFILE=ON -DGGML_OPENMP=ON \
          -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON; \
    ninja -C /work/ggmlbuild; \
    : > /work/internal.names; \
    for a in libggml libggml-cpu libggml-base; do \
        nm --defined-only /work/ggmlbuild/src/$a.a | awk '/^[0-9a-f]+ [A-Za-z] /{print $3}' >> /work/internal.names; \
    done; \
    sort -u /work/internal.names -o /work/internal.names; \
    echo "VISH: renaming $(wc -l < /work/internal.names) names the three archives define between them"; \
    for a in libggml libggml-cpu libggml-base; do \
        S=/work/ggmlbuild/src/$a.a; \
        awk '{print $1 " fng_" $1}' /work/internal.names > /work/fnflggml/lib/$a.redef; \
        nm -u "$S" | awk '/^[ \t]*U /{print $NF}' | grep -Fxf /work/internal.names | awk '{print $1 " fng_" $1}' >> /work/fnflggml/lib/$a.redef || true; \
        sort -u /work/fnflggml/lib/$a.redef -o /work/fnflggml/lib/$a.redef; \
        objcopy --redefine-syms=/work/fnflggml/lib/$a.redef "$S" /work/fnflggml/lib/$a.a; \
        rm -f /work/fnflggml/lib/$a.redef; \
    done; \
    left=$(nm --defined-only /work/fnflggml/lib/*.a | awk '$3 ~ /^(ggml|gguf)_/' | wc -l); \
    test "$left" = 0 || { echo "VISH gate: $left unprefixed ggml/gguf definitions survived the rename"; exit 1; }; \
    stray=$(nm -u /work/fnflggml/lib/*.a | awk '/^[ \t]*U /{print $NF}' | sort -u | grep -Fxf /work/internal.names | wc -l); \
    test "$stray" = 0 || { echo "VISH gate: $stray references inside the archives still name an internal name in its unprefixed spelling"; exit 1; }; \
    rm -f /work/internal.names; \
    nm --defined-only /work/fnflggml/lib/*.a | awk '$3 ~ /^fng_ggml_/ {n++} END {print "VISH gate: " n+0 " prefixed definitions, 0 unprefixed"}'; \
    cp /work/ggmlsrc/include/*.h /work/fnflggml/include/fnflggml/

# VISH gate (fast): the host encoder's own sources get a syntax pass before nvcc sees anything, because a typo
# in this corner of the tree used to cost a 20-minute CUDA build to discover. Flags mirror what
# fn/CMakeLists.txt compiles fnfl-vision-cpu with -- the tree root (/work/fnfl, which is what makes
# #include "fn/vision/x.h" resolve), the imported headers ahead of the vendored ones (the two ggml versions
# define the same names with different layouts), the same three defines -- minus the archives, since a syntax
# pass links nothing. It caught two things first time: a missing -I/work/fnfl, and a filename from my spike
# notes (fng_graph.cpp) that the shipped layout does not have.
RUN cd /work/fnfl && g++-14 -fsyntax-only -std=c++23 -DGGML_USE_CPU -DGGML_VENDOR='"0f72a86"' -DFNFL_NO_CUDA \
      -I/work/fnfl -I/work/fnflggml/include -I/work/include -I/work/vendor -I/work/vendor/json \
      fn/vision/host_affinity.cpp fn/vision/host_weights.cpp fn/vision/host_vision.cpp \
      fn/borrowed/ggml/bridge.cpp \
    && echo 'VISH gate: host vision sources parse'

WORKDIR /work/fnfl
# Upstream's own `fnfl` preset: sm_70 only, gcc-14 host compiler, shared libs with
# RPATH $ORIGIN, GGML_CPU=OFF, no ggml GPU backend. Three overrides:
#   - CUDA 12.9 (the preset hardcodes the author's /usr/local/cuda-12.8 path)
#   - no embedded web UI: this serve is API-only (chatai is the front end). Clearing
#     LLAMA_UI_ARCHIVE is REQUIRED, not cosmetic: tools/ui/CMakeLists.txt adds the
#     `llama-ui-assets` target with ALL, so it runs even with BUILD_UI=OFF, and
#     ui-assets.cmake:527 hard-fails ("the pinned archive … does not exist") on the
#     preset's $env{HOME} path — first build here died at [241/280] on exactly that.
#     With the archive empty and USE_PREBUILT_UI=OFF it warns "no assets available —
#     building without an embedded UI" and continues.
#   - ninja -j8: 16 nvcc jobs on this box risk OOM while the model files sit in page cache
# The patch's regression test is built and run FIRST: fnfl-splice-test is CPU-only (server-splice.cpp plus a
# header-only JSON dep — no model, no CUDA), so a patch that does not fit aborts in seconds instead of 20 minutes into
# nvcc. Its binary lands in bin/ and is copied into the runtime image with everything else: harmless, and it is the
# tool to re-run inside the container after a restart to prove the running image really carries the fix.
# fnfl-host-vision-test (VISH) is built alongside it — same idea, weaker reach: it is host-only and compiles, but
# its parity gate needs the projector file, which is a bind mount and not in the image, so it is RUN inside the
# container after a restart with /models mounted (see the design doc's G2), not here.
RUN cmake --preset fnfl \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
      -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
      -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
      -DLLAMA_UI_ARCHIVE= -DLLAMA_UI_ARCHIVE_SHA256= \
      -DLLAMA_OPENSSL=ON \
      -DFNFL_GGML_DIR=/work/fnflggml \
    && ninja -C build-fnfl -j8 fnfl-splice-test fnfl-host-vision-test fnfl-drive-checks \
    && T=$(find build-fnfl -type f -name fnfl-splice-test | head -1) && test -n "$T" \
    && echo "issue #4 gate: running $T" && "$T" \
    && echo 'VIS1 sliced-encode test compiled, not run: it needs two cards' \
    && ninja -C build-fnfl -j8 llama-server fnfl-drive \
    && ldd build-fnfl/bin/llama-server | grep -c 'not found' | xargs -I{} echo 'unresolved NEEDED at build stage: {}'

# Pinned literal (linters treat a stage-scoped ARG base as blank); same patch as the build stage.
FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive

# llama-server links libcudart.so.12 (from the CUDA runtime base) plus libllama*/
# libggml* beside it, UCX, OpenSSL and libcurl. libucx-dev is installed rather than
# guessing the soname package on noble; trimmed only if it turns out to be excess.
# libgomp1 (VISH): the imported ggml-cpu archive is static but built with OpenMP, so the runtime still needs
# libgomp.so.1 — without it llama-server dies at exec with "libgomp.so.1: cannot open shared object file".
RUN apt-get update && apt-get install -y --no-install-recommends \
      libucx-dev libssl3t64 libcurl4t64 libnuma1 libgomp1 python3 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
# Docs: "copy the whole bin/ directory" — the shared libs live next to the binary.
COPY --from=build /work/fnfl/build-fnfl/bin/ /work/build-fnfl/bin/
# The draft-subset vocabulary ships in the repo.
COPY --from=build /work/fnfl/models/ /work/models/

# upstream's fnfl-drive hardcodes /home/jeremy/models; symlink it to the bind mount
# so the driver works unmodified (llama-server itself is given absolute -m paths).
RUN mkdir -p /home/jeremy && ln -s /models /home/jeremy/models

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 8080
CMD ["./build-fnfl/bin/llama-server", "--help"]
