#!/usr/bin/env bash
# check-ablit-load.sh — read-only: did the FNFL ablit load actually happen?
set -uo pipefail
STEAMER='sudo ssh -o BatchMode=yes -o ConnectTimeout=10 -i /home/clorox/.ssh/id_rsa -o UserKnownHostsFile=/home/clorox/.ssh/known_hosts -n clorox@192.168.42.122'

echo "===== 1. gateway state (front01) ====="
curl -s -m 10 http://127.0.0.1:8191/gatewayz -o /tmp/gwz.json || echo "gatewayz curl FAILED"
python3 - <<'PY'
import json
try:
    d = json.load(open('/tmp/gwz.json'))
except Exception as e:
    print("gatewayz parse failed:", e); raise SystemExit
for k in ("active_engine","requested_engine","switching","box_ready","box_loading","inflight",
          "last_model_activity","last_any_request","last_wol","wakes","idle_shutdowns",
          "last_shutdown","last_guard","last_error","requests_total","requests_503_waking",
          "models_cache_age","standing_engine","auto_flip"):
    if k in d: print(f"  {k:22} = {d[k]}")
print("  -- other keys --")
for k,v in d.items():
    if k not in ("active_engine","requested_engine","switching","box_ready","box_loading","inflight",
                 "last_model_activity","last_any_request","last_wol","wakes","idle_shutdowns",
                 "last_shutdown","last_guard","last_error","requests_total","requests_503_waking",
                 "models_cache_age","standing_engine","auto_flip"):
        print(f"  {k:22} = {str(v)[:120]}")
PY

echo
echo "===== 2. gateway journal, last 12 min ====="
journalctl -u fnfl-gateway --since "-12 min" --no-pager 2>/dev/null | tail -45 || sudo journalctl -u fnfl-gateway --since "-12 min" --no-pager | tail -45

echo
echo "===== 3. steamer: fnfl container ====="
$STEAMER '
docker ps -a --format "{{.Names}}\t{{.Status}}\t{{.Image}}" | grep -E "fnfl|ninfer|fbench" || echo "(no matching containers)"
echo "--- compose args in effect for fnfl ---"
docker inspect fnfl --format "{{json .Config.Cmd}}" 2>/dev/null | tr "," "\n" | grep -E "ABLIT|IQ3_XXS|MTP|mmproj|model" | head -12 || echo "(fnfl not created)"
echo "--- fnfl log: last 40 lines ---"
docker logs --tail 40 fnfl 2>&1 || true
echo "--- fnfl log: failure markers ---"
docker logs fnfl 2>&1 | grep -nE "ERROR|error|FATAL|failed|non-zero|Traceback|appears twice" | tail -20 || echo "(no failure markers in fnfl log)"
echo "--- fnfl /v1/models on 8190 ---"
curl -s -m 6 http://127.0.0.1:8190/v1/models | head -c 400; echo
echo "--- ninfer /v1/models on 8080 ---"
curl -s -m 6 http://127.0.0.1:8080/v1/models | head -c 200; echo
echo "--- gpu ---"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- state file ---"
cat /home/clorox/docker/ai/models/flash-next/fnfl-model.target 2>/dev/null || echo "(none)"
'
