#!/usr/bin/env python3
"""Scan the Q2_0 scale choice on the 8 shared-expert-down layers the compiled table forces to Q2_0.

Why scale choice is the whole question: for base tensor B, abliterated values v, and delta D = v - B,
    (N - B) - D  ==  N - v
so minimising L2 error against v IS preserving the delta, and no encoder can beat that. But llama.cpp's
rule d = amax(block) is only the *quantizer's* habit, not a GGUF or FNFL requirement: any fp16 scale is
legal. A smaller d makes the 4-level grid fine enough to represent a small delta; the cost is clipping
the block's outliers. This prints both sides of that trade per layer instead of guessing.
"""
import importlib.util, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ar", os.path.join(HERE, "abl-repair.py"))
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)

M = "/home/clorox/docker/ai/models/flash-next"
ABL = M + "/ABLIT-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf"
BAS = M + "/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"

FACTOR = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]

ab = ar.parse_gguf(ABL)
bs = ar.parse_gguf(BAS)
bidx = {t["name"]: t for t in bs["tensors"]}
fa, fb = open(ABL, "rb"), open(BAS, "rb")

rows = [t for t in ab["tensors"] if t["name"].endswith("ffn_down_shexp.weight")
        and ar.PAIR_BY_LAYER[int(t["name"].split(".")[1])][1] == 42]
print("layers forced to Q2_0 shared-down:", [int(t["name"].split(".")[1]) for t in rows])

print("\n%-6s %-9s %-10s  %s" % ("layer", "scale x", "err/vRMS", "delta kept (norm ratio, cos, proj-on-D)"))
agg = {}
for t in rows:
    L = int(t["name"].split(".")[1])
    fa.seek(ab["data_base"] + t["off"]); v, _ = ar.decode_q8_0(fa.read(ar.tensor_bytes(t["dims"], 8)))
    bt = bidx[t["name"]]
    fb.seek(bs["data_base"] + bt["off"])  # tensor offsets are relative to the data section, not the file
    B, d_base = ar.decode_q2_0(fb.read(ar.tensor_bytes(bt["dims"], 42)))
    x = v.reshape(-1, 64); bmat = B.reshape(-1, 64)
    D = x - bmat
    dD = (D * D).sum(axis=1)
    vRMS = math.sqrt(float((x * x).mean()))
    amax = np.abs(x).max(axis=1).astype(np.float32)
    best = None
    for f in FACTOR:
        d = (amax * np.float32(f)).astype(np.float16).astype(np.float32)
        idd = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, np.float32(1)), np.float32(0))
        q = np.clip(ar.round_away(x * idd[:, None]) + 1.0, 0, 3)
        n = (q - 1.0) * d[:, None]
        err = float(np.sqrt(np.mean((n - x) ** 2))) / vRMS
        nd = n - bmat
        num = (nd * D).sum(axis=1)
        nn = np.sqrt((nd * nd).sum(axis=1))
        ratio = float(nn.sum() / (np.sqrt(dD).sum() + 1e-30))
        cosv = float(np.mean(np.where((nn > 0) & (dD > 0), num / (nn * np.sqrt(dD) + 1e-30), 0.0)))
        proj = float(np.where(dD.sum() > 0, num.sum() / dD.sum(), 0.0))
        clipped = float(np.mean(np.abs(x) > d[:, None] * 2.0))
        print("%-6d %-9.5f %-10.4f  ratio=%.3f cos=%.3f proj=%.3f clipped=%.3f" % (L, f, err, ratio, cosv, proj, clipped))
        agg.setdefault(f, []).append((err, proj, ratio, clipped))
    # what the carried base scale actually does
    d = d_base
    idd = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, np.float32(1)), np.float32(0))
    q = np.clip(ar.round_away(x * idd[:, None]) + 1.0, 0, 3)
    n = (q - 1.0) * d[:, None]
    nd = n - bmat
    print("%-6d %-9s %-10.4f  ratio=%.3f cos=%.3f proj=%.3f  (variant B: base's own scale)"
          % (L, "carried", float(np.sqrt(np.mean((n - x) ** 2))) / vRMS,
             float(np.sqrt((nd * nd).sum(axis=1)).sum() / (np.sqrt(dD).sum() + 1e-30)),
             float(((nd * D).sum(axis=1) / (np.sqrt((nd * nd).sum(axis=1)) * np.sqrt(dD) + 1e-30)).mean()),
             float((nd * D).sum() / (dD.sum() + 1e-30))))
    print()

print("%-9s %-10s %-10s %-10s %-8s" % ("scale x", "mean err", "mean proj", "mean ratio", "clipped"))
for f, rs in sorted(agg.items()):
    print("%-9.5f %-10.4f %-10.3f %-10.3f %-8.3f"
          % (f, float(np.mean([r[0] for r in rs])), float(np.mean([r[1] for r in rs])),
             float(np.mean([r[2] for r in rs])), float(np.mean([r[3] for r in rs]))))
