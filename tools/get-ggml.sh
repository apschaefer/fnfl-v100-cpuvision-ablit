#!/bin/sh
# Fetch the pinned upstream ggml subtree and verify it by CONTENT, not by archive bytes.
# Writes ggml-<short-sha>.tgz in the directory you ran it from, ready to COPY into the build context.
#
# Why content: the tar this build was tested with was packed by hand (its md5 is in
# docker/ggml-pin.txt). A stranger packing the same commit gets different archive bytes, so the check
# that matters is the sha256 of the extracted tree, which does not depend on tar or gzip.
set -eux
SHA=${GGML_PIN_SHA:-0f72a8695adfe759481a4e2f46b440e71fd255f2}
TREE_DIGEST=${GGML_TREE_DIGEST:-2b5db998e58d41ed1f1568959df23dc3c35a57158301a1f1a0ccc087fc522210}
OUT=$(pwd)
SHORT=$(echo "$SHA" | cut -c1-7)
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
git init -q "$WORK/src"
cd "$WORK/src"
git remote add origin https://github.com/ggml-org/llama.cpp
git fetch -q --depth 1 origin "$SHA"
git archive --format=tar --prefix=ggml/ FETCH_HEAD:ggml | gzip -9 > "$OUT/ggml-$SHORT.tgz"
mkdir -p "$WORK/check"
tar -xzf "$OUT/ggml-$SHORT.tgz" -C "$WORK/check"
cd "$WORK/check/ggml"
N=$(find . -type f | wc -l)
GOT=$(find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64)
echo "tree digest $GOT over $N files; expected $TREE_DIGEST over 1673 files"
[ "$GOT" = "$TREE_DIGEST" ] || { echo "GGML PIN MISMATCH: the subtree at $SHA is not the one this build was tested with"; exit 1; }
echo "wrote $OUT/ggml-$SHORT.tgz"
