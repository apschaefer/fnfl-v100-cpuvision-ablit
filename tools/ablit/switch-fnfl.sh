#!/usr/bin/env bash
# switch-fnfl.sh TARGET  (TARGET = base | ablit | repaired)
#
# Repoints the FNFL compose arg list (model shard 1, MTP draft, mmproj), validates the compose file,
# and recreates the container only if it is already running. If it is stopped it stays stopped: the
# gateway starts it with the new compose when the engine is selected.
#
#   base     ISTA-DASLab GSQ-RCO IQ3_XXS            profile-clean, the safe default
#   ablit    SC117 abliterated IQ3_XXS as published  REJECTED at load by FNFL's compiled expert profile
#                                             (all 48 ffn_down_shexp tensors are Q8_0)
#   repaired SC117 abliterated, 48 shared-down tensors re-encoded to the compiled profile's
#            per-layer IQ4_NL / Q2_0 formats with the abliteration delta preserved
#
# All three use the BASE shared MTP draft. SC117's self-contained draft defines its own
# output.weight/token_embd.weight, which collide with the main model's tensors when FNFL merges the
# tables ("GGUF tensor 'output.weight' appears twice").
set -uo pipefail

COMPOSE=/home/clorox/docker/ai/docker-compose.yaml
STATE=/home/clorox/docker/ai/models/flash-next/fnfl-model.target
ROOT=/home/clorox/docker/ai/models/flash-next
TARGET="${1:-}"
case "$TARGET" in base|ablit|repaired) ;; *) echo "usage: switch-fnfl.sh base|ablit|repaired"; exit 2 ;; esac

S1=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
S2=Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf
MDH="$ROOT/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"

if [ "$TARGET" = base ]; then
  M="/models/IQ3_XXS/$S1"
  MP="/models/IQ3_XXS/mmproj-BF16.gguf"
  HOSTM="$ROOT/IQ3_XXS/$S1"
  HOSTS2="$ROOT/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
  HOSTMP="$ROOT/IQ3_XXS/mmproj-BF16.gguf"
elif [ "$TARGET" = ablit ]; then
  M="/models/ABLIT-IQ3_XXS/$S2"
  MP="/models/ABLIT-IQ3_XXS/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
  HOSTM="$ROOT/ABLIT-IQ3_XXS/$S2"
  HOSTS2="$ROOT/ABLIT-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00002-of-00002.gguf"
  HOSTMP="$ROOT/ABLIT-IQ3_XXS/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
else
  M="/models/ABLIT-IQ3_XXS_repaired/$S2"
  MP="/models/ABLIT-IQ3_XXS/mmproj-Qwen3.8-Flash-Next-BF16.gguf"   # vision projector is unchanged by the repair
  HOSTM="$ROOT/ABLIT-IQ3_XXS_repaired/$S2"
  HOSTS2="$ROOT/ABLIT-IQ3_XXS_repaired/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00002-of-00002.gguf"
  HOSTMP="$ROOT/ABLIT-IQ3_XXS/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
fi
MD="/models/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"

# What the lane ACTUALLY serves, straight from the engine's own /v1/models (it reports the main shard
# path it loaded). The gateway's endpoint is OpenAI-shaped ("data"); the engine's is ("models") -- the
# two need different parsers, so the engine is probed here on the host, on 8190.
SERVED() { curl -s -m 10 http://localhost:8190/v1/models 2>/dev/null | sed -n 's/.*"name":"\([^"]*\)".*/\1/p' | head -1; }

# Guard: every file the container will load must exist host-side before a recreate.
for f in "$HOSTM" "$HOSTS2" "$MDH" "$HOSTMP"; do
  [ -s "$f" ] || { echo "MISSING $f"; exit 1; }
done
[ -n "${DRY:-}" ] && { echo "dry: $M | $MD | $MP"; exit 0; }

cp "$COMPOSE" "$COMPOSE.bak-$(date +%Y%m%d-%H%M%S)-fnflsw"
python3 - "$COMPOSE" "$M" "$MD" "$MP" <<'EOF'
import sys
p, m, md, mp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
lines = open(p).read().splitlines(keepends=True)
MODEL_LINES = ("      - /models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
               "      - /models/ABLIT-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf",
               "      - /models/ABLIT-IQ3_XXS_repaired/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
DRAFT_LINES = ("      - /models/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
               "      - /models/ABLIT-IQ3_XXS/mtp-Qwen3.8-Flash-Next-Q8_0.gguf")
MMPROJ_LINES = ("      - /models/IQ3_XXS/mmproj-BF16.gguf",
                "      - /models/ABLIT-IQ3_XXS/mmproj-Qwen3.8-Flash-Next-BF16.gguf")
out, hits = [], {"model": 0, "md": 0, "mp": 0}
for ln in lines:
    s = ln.rstrip("\n")
    if s in MODEL_LINES:
        out.append("      - %s\n" % m); hits["model"] += 1
    elif s in DRAFT_LINES:
        out.append("      - %s\n" % md); hits["md"] += 1
    elif s in MMPROJ_LINES:
        out.append("      - %s\n" % mp); hits["mp"] += 1
    else:
        out.append(ln)
assert hits == {"model": 1, "md": 1, "mp": 1}, hits
open(p, "w").writelines(out)
print("compose repointed ->", m)
EOF
rc=$?
[ $rc -ne 0 ] && { echo "compose edit failed rc=$rc"; exit 1; }

(cd /home/clorox/docker/ai && docker compose -f docker-compose.yaml --profile fnfl config --quiet) || { echo "compose config FAILED"; exit 1; }

# Resolve the container by COMPOSE LABEL, never by name. Observed on steamer 2026-11-28: a recreate
# concurrent with the gateway's own engine-start left the new container named `09806b279c87_fnfl` with
# `com.docker.compose.replace=fnfl` and the name `fnfl` vacant. A name-keyed check then either skipped
# the recreate while still writing the state file, or polled a container that would never exist.
RUNNING() { docker ps --filter label=com.docker.compose.service=fnfl --format '{{.Names}}'; }
ANY()     { docker ps -a --filter label=com.docker.compose.service=fnfl --format '{{.Names}}'; }

N=$(RUNNING | wc -l)
if [ "$N" -gt 1 ]; then
  echo "FAIL: $N containers carry service fnfl -- two writers raced. Refusing to guess which one answers 8190:"
  RUNNING
  exit 1
fi

if [ "$N" = 1 ]; then
  NAME=$(RUNNING | head -1)
  # Short-circuit on VERIFIED weights, never on the state file. The state file is intent: if an earlier
  # flip died after writing it, a name-only check would skip the recreate and leave the lane serving the
  # other model's weights while reporting success.
  if [ "$(docker inspect -f '{{.State.Health.Status}}' "$NAME" 2>/dev/null)" = healthy ] && [ "$(SERVED)" = "$M" ]; then
    echo "already $TARGET -- healthy lane reports $M; compose repointed, no recreate needed"
    echo "$TARGET" > "$STATE"
    exit 0
  fi
  echo "lane up but not serving $M (engine reports '${NAME:+$(SERVED)}'); recreating"
  docker compose -f /home/clorox/docker/ai/docker-compose.yaml --profile fnfl up -d --force-recreate fnfl >/tmp/switch-up.log 2>&1 \
    || { echo "FAIL: docker compose up --force-recreate fnfl returned non-zero; its output:"; tail -8 /tmp/switch-up.log; exit 1; }
  echo "recreated; waiting for health (up to 10 min)..."
  # after the recreate there must be exactly one lane carrying service fnfl, or nothing knows what answers 8190
  N2=$(RUNNING | wc -l)
  [ "$N2" = 1 ] || { echo "FAIL: $N2 containers carry service fnfl after the recreate:"; RUNNING; exit 1; }
  NAME=$(RUNNING | head -1)
  [ -n "$NAME" ] || { echo "FAIL: no container carries service fnfl after recreate"; docker ps -a --format '{{.Names}} {{.Status}}' | head -6; exit 1; }
  if [ "$NAME" != fnfl ]; then
    # compose gave the new container a defensive name because the old one still held `fnfl`
    if docker ps -a --format '{{.Names}}' | grep -qx fnfl; then
      echo "FAIL: both '$NAME' and 'fnfl' exist; refusing to rename over a live container"
      exit 1
    fi
    docker rename "$NAME" fnfl && NAME=fnfl && echo "renamed defensive container name -> fnfl"
  fi
  ok=""
  for i in $(seq 1 120); do
    st=$(docker inspect -f '{{.State.Health.Status}}' "$NAME" 2>/dev/null || echo none)
    [ "$st" = healthy ] && ok=1 && break
    # a refused load is a failure, not a slow load: stop waiting and show why
    if docker logs --tail 40 "$NAME" 2>&1 | grep -qiE "no compiled expert profile|error:|abort|FATAL|failed to load"; then
      echo "LOAD ERROR detected while waiting; last log lines:"
      docker logs --tail 25 "$NAME" 2>&1 | tail -25
      exit 1
    fi
    [ "$i" = 120 ] && { echo "TIMEOUT waiting for fnfl health (last: $st)"; docker logs --tail 20 "$NAME" 2>&1 | tail -20; exit 1; }
    sleep 5
  done
  [ -n "$ok" ] || exit 1
  # healthy is not enough: a healthy lane can be the OLD lane, or a lane whose load was refused.
  S=$(SERVED)
  echo "fnfl healthy; engine reports: ${S:-<nothing readable>}"
  [ "$S" = "$M" ] || { echo "FAIL: healthy lane does not report the model we asked for ($M)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 1; }
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
else
  echo "fnfl lane not running; compose repointed only, the gateway will start it with the new model"
fi
echo "$TARGET" > "$STATE"
echo "switch-fnfl: $TARGET (state written)"
