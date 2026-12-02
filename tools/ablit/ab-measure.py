#!/usr/bin/env python3
"""ab-measure.py <host:port> <seed> <max-tokens> - one measured request straight at a lane.

v2. The first version passed a string where %d wanted a number and crashed three times in a live window
before I noticed, which is how I lost the drafter A/B numbers on 2026-11-26: a format string in a helper is
not a gate. Everything is %s now and the seed is the only thing that varies the text.

Distinct seeds per call, on purpose: identical prompts make it unreadable which lane served which request
when both lanes log the same token counts.
"""
import json, sys, time, urllib.request

hostport, seed, maxtok = sys.argv[1], sys.argv[2], int(sys.argv[3])
lines = []
for i in range(120):
    lines.append("reference %s-%04d: the %s calibration token for lane %s is recorded as %d.%03d."
                 % (seed, i, seed, hostport, i, (i * 37) % 1000))
prompt = "\n".join(lines)
body = json.dumps({
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": prompt +
                  "\n\nAnswer with exactly this tag and nothing else: AB-%s" % seed}],
    "max_tokens": maxtok, "temperature": 0,
    "thinking_budget_tokens": 128,
}).encode()
t0 = time.time()
req = urllib.request.Request("http://%s/v1/chat/completions" % hostport, data=body,
                            headers={"Content-Type": "application/json"}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read().decode()); code = r.status
except Exception as exc:
    print(json.dumps({"lane": hostport, "seed": seed, "error": repr(exc)[:200],
                      "wall_s": round(time.time() - t0, 2)}))
    sys.exit(1)
el = time.time() - t0
ch = (d.get("choices") or [{}])[0]
msg = ch.get("message") or {}
u = d.get("usage") or {}
out = u.get("completion_tokens") or 0
print(json.dumps({"lane": hostport, "seed": seed, "http": code, "finish": ch.get("finish_reason"),
                  "content": (msg.get("content") or "")[:48], "prompt_tokens": u.get("prompt_tokens"),
                  "output_tokens": out,
                  "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                  "wall_s": round(el, 2), "client_tps": round(out / el, 1) if el else 0,
                  "model": d.get("model")}))
