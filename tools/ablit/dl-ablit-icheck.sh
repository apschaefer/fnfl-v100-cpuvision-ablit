#!/usr/bin/env bash
# SC117 abliterated IQ3_XXS (Flash-Next) download + sha256 verification, detached.
# Deadline-bounded; idempotent (verified files are skipped).
set -uo pipefail

MDIR=/home/clorox/docker/ai/models/flash-next/ABLIT-IQ3_XXS
LOG="$MDIR/dl-ablit.log"
ST="$MDIR/dl-ablit.status"
mkdir -p "$MDIR"
DEADLINE=$(( $(date +%s) + 14400 ))   # 4h hard deadline
REPO="https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/resolve/main"

# name|remote-path|sha256  (ordered: big shards first)
S1="Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf|IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf|03b11926b41a3d7f7a008882b1bc7a6330a3c9c43d3cad4598d31dc73042fdc5"
S2="Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00002-of-00002.gguf|IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00002-of-00002.gguf|316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"
MT="mtp-Qwen3.8-Flash-Next-Q8_0.gguf|mtp-Qwen3.8-Flash-Next-Q8_0.gguf|713b16d7e97246858ebd9a6dec403b1cfc3407d8a539f65401948e20b38b0f91"
MP="mmproj-Qwen3.8-Flash-Next-BF16.gguf|mmproj-Qwen3.8-Flash-Next-BF16.gguf|2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355"
ITEMS="$S1
$S2
$MT
$MP"

echo "start $(date -u +%FT%TZ) deadline=$(date -u -d "@$DEADLINE" +%FT%TZ)" > "$LOG"
status=OK

fetch_one() {
  local name="$1" remote="$2" sha="$3"
  local f="$MDIR/$name" rc attempt actual
  if [ -s "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ]; then
    echo "skip (verified) $name" >> "$LOG"
    return 0
  fi
  for attempt in 1 2 3 4; do
    if [ "$(date +%s)" -gt "$DEADLINE" ]; then
      echo "DEADLINE hit on $name (attempt $attempt)" >> "$LOG"
      return 1
    fi
    echo "download attempt $attempt: $name" >> "$LOG"
    curl -sSL --max-time 7000 --retry 3 --retry-delay 10 --retry-all-errors \
      -C - -o "$f.part" "$REPO/$remote?download=true" >> "$LOG" 2>&1
    rc=$?
    [ -f "$f.part" ] && mv "$f.part" "$f"
    if [ $rc -ne 0 ]; then
      echo "curl rc=$rc on $name (attempt $attempt)" >> "$LOG"
      continue
    fi
    actual=$(sha256sum "$f" | cut -d' ' -f1)
    if [ "$actual" = "$sha" ]; then
      echo "verified $name ($actual)" >> "$LOG"
      return 0
    fi
    echo "sha mismatch $name got=$actual want=$sha (attempt $attempt)" >> "$LOG"
    rm -f "$f"
  done
  echo "gave up on $name after 4 attempts" >> "$LOG"
  return 1
}

while IFS='|' read -r name remote sha; do
  [ -z "$name" ] && continue
  fetch_one "$name" "$remote" "$sha" || status=FAIL
done <<EOF
$ITEMS
EOF

# informational: existing mmproj hash for reuse decision
if [ -f /home/clorox/docker/ai/models/flash-next/IQ3_XXS/mmproj-BF16.gguf ]; then
  echo "existing mmproj sha256: $(sha256sum /home/clorox/docker/ai/models/flash-next/IQ3_XXS/mmproj-BF16.gguf | cut -d' ' -f1)" >> "$LOG"
fi
if [ -f /home/clorox/docker/ai/models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf ]; then
  echo "existing MTP draft sha256: $(sha256sum /home/clorox/docker/ai/models/flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf | cut -d' ' -f1)" >> "$LOG"
fi

echo "$status" > "$ST"
echo "end $(date -u +%FT%TZ) status=$status" >> "$LOG"
