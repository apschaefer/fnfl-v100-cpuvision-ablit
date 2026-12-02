#!/usr/bin/env bash
# Build the profile-repaired SC117 abliterated shard 1 beside the originals, then stage the unchanged
# shard 2 next to it because llama.cpp resolves a split model by sibling filename. Never touches ABLIT-IQ3_XXS/.
set -u
M=/home/clorox/docker/ai/models/flash-next
OUT=$M/ABLIT-IQ3_XXS_repaired
S1=Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf
S2=Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00002-of-00002.gguf
BS1=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
PY=/home/clorox/pyenv/bin/python3

echo "start $(date -u +%FT%TZ) free=$(df -BG /home | awk 'NR==2{print $4}')"
mkdir -p "$OUT" || { echo "FAIL mkdir"; exit 1; }

timeout 2400 "$PY" /tmp/abl-repair.py \
  --ablit "$M/ABLIT-IQ3_XXS/$S1" --base "$M/IQ3_XXS/$BS1" \
  --mode write --policy delta --out "$OUT/$S1" --report /tmp/abl-write-report.json > /tmp/abl-write.log 2>&1
rc=$?
echo "repair rc=$rc"
if [ $rc -ne 0 ]; then tail -8 /tmp/abl-write.log; echo "FAIL repair"; exit 1; fi
grep -E "^write:|^wrote ->|^elapsed|summary:" /tmp/abl-write.log | cut -c1-200

echo "copy shard 2"
timeout 1500 cp "$M/ABLIT-IQ3_XXS/$S2" "$OUT/$S2" || { echo "FAIL shard2 copy"; exit 1; }
cp /tmp/abl-write-report.json "$OUT/repair-report.json" || echo "warn: report copy failed"
( cd "$OUT" && timeout 900 sha256sum "$S1" "$S2" > SHA256SUMS.repaired ) || echo "warn: sha256 pass failed"
echo "OK $(date -u +%FT%TZ)"
df -h /home | tail -1
ls -l "$OUT"
