#!/usr/bin/env python3
"""Rebuild SC117's abliterated IQ3_XXS shard 1 so FNFL v0.5.0's compiled expert profile accepts it.

Why it is refused today: SC117 promoted all 48 blk.N.ffn_down_shexp.weight to Q8_0. FNFL compiles
down-pairs (routed_down, shared_down) only as
    (iq4_nl, iq4_nl) (q2_0, iq4_nl) (q2_0, q2_0) (iq4_nl, q2_0) (q8_0, q8_0 = MTP layer 48)
in every instantiation set (fn/kernels/experts/experts_inst.h @ v0.5.0), so (IQ4_NL,Q8_0) and
(Q2_0,Q8_0) have no kernel. fn::experts::fmt (experts.h:91) lists the 11 formats any kernel exists for.

What this does: re-encode those 48 tensors at the type the deployed IQ3_XXS profile carries at that
layer (40x IQ4_NL, 8x Q2_0) - layer-exact, so the file matches the compiled table under either a
per-layer or a combination-only reading of it - carrying SC117's abliterated VALUES. Codec semantics
are the fork's own (ggml-quants.c, ggml-common.h @ v0.5.0). The 48 dense tensors SC117 also promoted
(ssm_out, attn_output) stay Q8_0: fn::dense::fmt has q8_0 and the expert profile does not gate them.

GGUF v3 note: tensor offsets are relative to the start of the tensor data section (aligned to
general.alignment), not to the start of the file. output.weight has offset 0 while this model's
header+KV is ~11 MB.

Modes: analyze (default, writes nothing) | write. Aborts if any self-test fails. CPU only.
"""
import argparse, json, os, struct, sys, time
from collections import Counter

import numpy as np

# ------------------------------------------------------------------ GGUF v3, fork ggml.h enum
TYPENAME = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",10:"Q2_K",
            11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",
            18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",
            24:"I8",25:"I16",26:"I32",27:"I64",28:"F64",29:"IQ1_M",30:"BF16",
            39:"MXFP4",40:"NVFP4",41:"Q1_0",42:"Q2_0"}
# (block_bytes, block_elements) for the formats this job can meet.
# Every entry is cross-checked against the target file's own tensor offsets by layout_check(); the
# bpw each tensor implies is printed by gguf_geom.py. Q6_K is 210 (ql 128 + qh 64 + scales 16 +
# compact 2 = 6.5625 bpw) -- 212 was a remembered-guess bug that corrupted every downstream offset.
BLOCK = {0:(4,1), 1:(2,1), 30:(2,1), 8:(34,32), 20:(18,32), 42:(18,64),
         12:(144,256), 13:(176,256), 14:(210,256), 18:(98,256), 21:(110,256),
         22:(82,256), 17:(74,256), 16:(66,256), 23:(136,256)}
GGUF_VAL_SIZE = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}

# fn/kernels/experts/experts_inst.h: FN_EXPERTS_DOWN_INSTANCES  (routed, shared) -> layers
DOWN_PAIRS = {
    (20, 20): [0, 2, 28, 29, 30, 31, 32, 34, 35, 37, 38, 39, 42, 43, 44, 46, 47],
    (42, 20): [1, 5, 7, 8, 9, 10, 11, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 33, 36, 40, 41, 45],
    (42, 42): [3, 6, 12, 13, 14, 19, 20],
    (20, 42): [4],
    (8, 8):   [48],
}
PAIR_BY_LAYER = {L: pair for pair, layers in DOWN_PAIRS.items() for L in layers}

# fork ggml-common.h:1165  GGML_TABLE(int8_t, kvalues_iq4nl, 16)
IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int8)
IQ4NL_F = IQ4NL.astype(np.float32)
GROUP_MAX_EPS = np.float32(1e-15)          # ggml-quants.c:18

DT_Q8_0 = np.dtype([("d", "<f2"), ("q", "i1", 32)])
DT_IQ4_NL = np.dtype([("d", "<f2"), ("qs", "u1", 16)])
DT_Q2_0 = np.dtype([("d", "<f2"), ("qs", "u1", 16)])
# element j of a 64-block lives in byte j//4 at bit offset (j%4)*2, so the shift depends only on j%4
_SHIFTS = (np.arange(4) * 2).reshape(1, 1, 4)


def tensor_bytes(dims, ty):
    n = 1
    for d in dims:
        n *= d
    if ty not in BLOCK:
        raise SystemExit("no size model for type %d (%s) - refusing to guess" % (ty, TYPENAME.get(ty, ty)))
    b, e = BLOCK[ty]
    if n % e:
        raise SystemExit("%d elements not a multiple of block %d for type %s" % (n, e, TYPENAME[ty]))
    return (n // e) * b


# ------------------------------------------------------------------ GGUF parse
def _r_str(f):
    return f.read(struct.unpack("<Q", f.read(8))[0])

def _r_val(f, ty):
    if ty == 8:
        return _r_str(f)
    if ty == 9:
        aty = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if aty == 8:
            return b"".join(_r_str(f) for _ in range(n))
        return f.read(n * GGUF_VAL_SIZE[aty])
    return f.read(GGUF_VAL_SIZE[ty])

def parse_gguf(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF: %s" % path)
        ver = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        head_len = f.tell()
        kv_start = head_len
        f.seek(head_len)
        alignment = 32
        for _ in range(n_kv):
            k = _r_str(f); ty = struct.unpack("<I", f.read(4))[0]; v = _r_val(f, ty)
            # Walk only. The authoritative KV bytes are taken as a range below: _r_val cannot
            # re-serialize an array faithfully (it drops the element type, the count, and every string
            # element's 8-byte length prefix), and a rebuilt KV is what corrupted the first write.
            if k == b"general.alignment" and ty == 4:
                alignment = struct.unpack("<I", v)[0]
        kv_end = f.tell()
        tensors = []
        for _ in range(n_tensors):
            name = _r_str(f).decode()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ty = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors.append({"name": name, "dims": dims, "ty": ty, "off": off})
        table_end = f.tell()
        f.seek(0)
        head = f.read(head_len)
        kv_raw = f.read(kv_end - kv_start)          # verbatim KV region, byte for byte
    size = os.path.getsize(path)
    data_base = (table_end + alignment - 1) // alignment * alignment
    return {"path": path, "ver": ver, "n_tensors": n_tensors, "n_kv": n_kv, "alignment": alignment,
            "head": head, "kv_raw": kv_raw, "kv_end": kv_end, "table_end": table_end,
            "data_base": data_base, "size": size, "tensors": tensors}

def layout_model(g, sizes=None):
    """Sequential offsets (data-section relative) honouring general.alignment."""
    a = g["alignment"]
    cur = 0
    out = {}
    for t in sorted(g["tensors"], key=lambda t: t["off"]):
        cur = (cur + a - 1) // a * a
        out[t["name"]] = cur
        cur += tensor_bytes(t["dims"], (sizes or {}).get(t["name"], t["ty"]))
    return out, cur

def layout_check(g):
    offs, end = layout_model(g)
    bad = [(t["name"], offs[t["name"]], t["off"]) for t in g["tensors"] if offs[t["name"]] != t["off"]]
    return {"alignment": g["alignment"], "data_base": g["data_base"], "end_model": end,
            "data_span_model": end, "size_file": g["size"],
            "trailing_bytes": g["size"] - g["data_base"] - end,
            "n_mismatch": len(bad), "sample": bad[:5], "ok": not bad}


# ------------------------------------------------------------------ codecs, fork semantics
def round_away(x):
    """C roundf(): half away from zero. numpy .round() is half-to-even and would differ."""
    return np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))

def best_index_iq4nl(al):
    """fork ggml-quants.c:26 best_index_int8(16, kvalues_iq4nl, x); ties go to the upper index."""
    lo = al <= IQ4NL_F[0]
    hi = al >= IQ4NL_F[15]
    mu = np.clip(np.searchsorted(IQ4NL_F, al, side="right"), 1, 15)
    idx = np.where((al - IQ4NL_F[mu - 1]) < (IQ4NL_F[mu] - al), mu - 1, mu)
    return np.where(lo, 0, np.where(hi, 15, idx)).astype(np.int8)

def _pack_iq4nl(L):
    """C: q4[16*i+j] = L[32*i+j] | (L[32*i+16+j] << 4), j = 0..15  (byte j pairs element j with j+16).
    Widen before the shift: 15 << 4 = 240 overflows int8."""
    lo = L[:, :16].astype(np.uint16)
    hi = L[:, 16:].astype(np.uint16)
    return (lo | (hi << 4)).astype(np.uint8)

def _unpack_iq4nl(qs):
    codes = np.empty((qs.shape[0], 32), np.int8)
    codes[:, :16] = (qs & 0xF).astype(np.int8)
    codes[:, 16:] = (qs >> 4).astype(np.int8)
    return codes

def decode_iq4nl(buf):
    bl = np.frombuffer(buf, dtype=DT_IQ4_NL)
    d = bl["d"].astype(np.float32)
    return (IQ4NL_F[_unpack_iq4nl(bl["qs"])] * d[:, None]).reshape(-1), d

def encode_iq4nl_carry(v, d_old):
    """Codes for v on the grid whose per-block scale is d_old (id = 1/d, 0 when d == 0)."""
    x = v.reshape(-1, 32)
    d = d_old.astype(np.float32)
    idd = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, np.float32(1)), np.float32(0))
    out = np.zeros((x.shape[0],), DT_IQ4_NL)
    out["d"] = d.astype(np.float16)
    out["qs"] = _pack_iq4nl(best_index_iq4nl(idd[:, None] * x))
    return out.tobytes(), d

def _sum_wq(w, q, x):
    """C-order sequential accumulation, matching the fork's loop exactly:
       float w = x[j]*x[j]; float qq = values[L[j]]; sumqx += w*qq*x[j]; sumq2 += w*qq*qq;
    numpy's pairwise .sum(axis=1) rounds differently and would shift near-ties."""
    s1 = np.zeros(w.shape[0], np.float32)
    s2 = np.zeros(w.shape[0], np.float32)
    for j in range(x.shape[1]):
        wq = w[:, j] * q[:, j]
        s1 = (s1 + (wq * x[:, j])).astype(np.float32)
        s2 = (s2 + (wq * q[:, j])).astype(np.float32)
    return s1, s2

def encode_iq4nl_fork(v):
    """fork quantize_row_iq4_nl_impl(super_block=32, block=32, ntry=7, quant_weights=NULL).
    Scales come from the accepted float d (id = 1/d), while the stored scale is fp16(d)."""
    x = v.reshape(-1, 32).astype(np.float32)
    nb = x.shape[0]
    ax = np.abs(x)
    amax = ax.max(axis=1).astype(np.float32)
    mx = x[np.arange(nb), np.argmax(ax, axis=1)].astype(np.float32)
    w = (x * x).astype(np.float32)
    ok = amax >= GROUP_MAX_EPS
    # C divides by `max`, the SIGNED value at the largest magnitude, so d and id can be negative.
    safe_m = np.where(mx != 0, mx, np.float32(1))

    d = np.where(ok, mx / np.float32(127), np.float32(0))            # -max / values[0], values[0] = -127
    q = IQ4NL_F[best_index_iq4nl(np.where(ok, np.float32(1.0) / np.where(d != 0, d, np.float32(1)), np.float32(0))[:, None] * x)]
    sumqx, sumq2 = _sum_wq(w, q, x)
    d = np.where(sumq2 > 0, sumqx / np.where(sumq2 > 0, sumq2, np.float32(1)), np.float32(0))
    best = (d * sumqx).astype(np.float32)
    for itry in range(-7, 8):
        idd = (np.float32(itry) - np.float32(127)) / safe_m          # C: (itry + values[0]) / max
        q = IQ4NL_F[best_index_iq4nl(idd[:, None] * x)]
        s1, s2 = _sum_wq(w, q, x)
        cond = ok & (s2 > 0) & (s1 * s1 > best * s2)
        nd = np.where(s2 > 0, s1 / np.where(s2 > 0, s2, np.float32(1)), d)
        d = np.where(cond, nd, d)
        best = np.where(cond, (nd * s1).astype(np.float32), best)
    idd = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, np.float32(1)), np.float32(0))
    out = np.zeros((nb,), DT_IQ4_NL)
    out["d"] = d.astype(np.float16)
    out["qs"] = _pack_iq4nl(best_index_iq4nl(idd[:, None] * x))
    return out.tobytes(), d

def decode_q8_0(buf):
    bl = np.frombuffer(buf, dtype=DT_Q8_0)
    d = bl["d"].astype(np.float32)
    return (bl["q"].astype(np.float32) * d[:, None]).reshape(-1), d

def decode_q2_0(buf):
    bl = np.frombuffer(buf, dtype=DT_Q2_0)
    d = bl["d"].astype(np.float32)
    codes = ((bl["qs"][:, :, None] >> _SHIFTS) & 3).reshape(bl.shape[0], 64)
    return ((codes.astype(np.float32) - 1.0) * d[:, None]).reshape(-1), d

def _pack_q2_0(q, d_f32):
    out = np.zeros((q.shape[0],), DT_Q2_0)
    out["d"] = d_f32.astype(np.float16)
    out["qs"] = (q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)).astype(np.uint8)
    return out

def encode_q2_0_fork(v):
    """fork quantize_row_q2_0_ref: d = amax of the block, q = roundf(w/d)+1 clamped to [0,3]."""
    x = v.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1).astype(np.float32)
    idd = np.where(amax > 0, np.float32(1.0) / np.where(amax > 0, amax, np.float32(1)), np.float32(0))
    q = np.clip(round_away(x * idd[:, None]) + 1.0, 0, 3).astype(np.uint8)
    return _pack_q2_0(q, amax).tobytes(), amax

def encode_q2_0_carry(v, d_old):
    x = v.reshape(-1, 64).astype(np.float32)
    d = d_old.astype(np.float32)
    # d != 0, not d > 0: a stored fp16 scale may be negative, and id = 1/d must keep its sign.
    idd = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, np.float32(1)), np.float32(0))
    q = np.clip(round_away(x * idd[:, None]) + 1.0, 0, 3).astype(np.uint8)
    return _pack_q2_0(q, d).tobytes(), d


# ------------------------------------------------------------------ delta-aware encoding
# GGUF and FNFL place no constraint on the stored scale -- only d = amax is llama.cpp's habit. Q2_0's
# grid is {-1,0,+1,+2} x d, so a block whose extreme value is mx is best served by d = mx/2 (signed):
# mx lands exactly on +2d and the step is amax/2 instead of amax. A finer d represents the abliteration
# delta, which is small compared with the weights, but starts clipping the block's extremes. Choosing
# per block between those two is the whole design decision for the 8 Q2_0 layers.
Q20_STEPS = [1.0, 0.75, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15]
IQ4NL_STEPS = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15]
RATIO_CAP = 1.30


def _cands_q2_0(x):
    """x: (nb, 64) abliterated values. Yields (codes, d, decoded) per candidate scale."""
    ax = np.abs(x)
    mx = x[np.arange(x.shape[0]), np.argmax(ax, axis=1)].astype(np.float32)   # signed extreme
    for s in Q20_STEPS:
        d = np.where(mx != 0, mx * np.float32(s), np.float32(0)).astype(np.float32)
        d = d.astype(np.float16).astype(np.float32)          # store what the file will actually hold
        idd = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, np.float32(1)), np.float32(0))
        codes = np.clip(round_away(x * idd[:, None]) + 1.0, 0, 3).astype(np.uint8)
        yield codes, d, (codes.astype(np.float32) - 1.0) * d[:, None]


def _cands_iq4nl(x):
    """IQ4_NL: the codebook already spans -127..113, so d = mx/127 is the exact-cover choice and
    smaller d only buys resolution at the cost of clipping |v| > 113*d."""
    ax = np.abs(x)
    mx = x[np.arange(x.shape[0]), np.argmax(ax, axis=1)].astype(np.float32)
    for s in IQ4NL_STEPS:
        d = np.where(mx != 0, mx * np.float32(s) / np.float32(127), np.float32(0)).astype(np.float32)
        d = d.astype(np.float16).astype(np.float32)          # store what the file will actually hold
        idd = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, np.float32(1)), np.float32(0))
        idx = best_index_iq4nl(idd[:, None] * x)
        yield idx, d, IQ4NL_F[idx] * d[:, None]


def encode_delta(values, base_values, kind):
    """Per block, keep the abliteration delta rather than the smallest error: maximise
    proj = <N-B, D> / <D, D> among scales whose perturbation norm stays within RATIO_CAP x |D|.
    Blocks with no delta fall back to least error."""
    # DT_IQ4_NL and DT_Q2_0 are structurally identical numpy dtypes (f2 + 16 x u1), so dtype comparison
    # cannot tell them apart; the caller passes the kind explicitly.
    dt = DT_IQ4_NL if kind == "iq4nl" else DT_Q2_0
    x = values.reshape(-1, 32 if kind == "iq4nl" else 64)
    bmat = base_values.reshape(x.shape)                 # the base file's own quantised values
    D = x - bmat
    dD = (D * D).sum(axis=1).astype(np.float64)
    dnorm = np.sqrt(dD)
    has_delta = dD > 0
    cands = list(_cands_q2_0(x) if kind == "q2_0" else _cands_iq4nl(x))
    scores = np.full((len(cands), x.shape[0]), -np.inf, np.float64)
    ratios = np.zeros((len(cands), x.shape[0]), np.float64)
    errs = np.zeros((len(cands), x.shape[0]), np.float64)
    for ci, (_, _, n) in enumerate(cands):
        nd = n - bmat
        num = (nd * D).sum(axis=1).astype(np.float64)
        nn = np.sqrt((nd * nd).sum(axis=1)).astype(np.float64)
        ratios[ci] = np.where(dnorm > 0, nn / np.where(dnorm > 0, dnorm, 1.0), np.inf)
        scores[ci] = np.where(has_delta, num / np.where(has_delta, dD, 1.0), 0.0)
        errs[ci] = ((n - x) ** 2).sum(axis=1).astype(np.float64)
    ok = (ratios <= RATIO_CAP) | (~has_delta)[None, :]
    scores_ok = np.where(ok, scores, -np.inf)
    any_ok = ok.any(axis=0)
    pick = np.argmax(scores_ok, axis=0)
    pick = np.where(any_ok, pick, np.argmin(ratios, axis=0))     # no candidate in budget -> least distortion
    pick = np.where(has_delta, pick, np.argmin(errs, axis=0))
    cs_codes = np.stack([c[0] for c in cands])
    cs_d = np.stack([c[1] for c in cands])
    cs_n = np.stack([c[2] for c in cands])
    row = np.arange(x.shape[0])
    codes = cs_codes[pick, row]
    d = cs_d[pick, row]
    n = cs_n[pick, row]
    out = np.zeros((x.shape[0],), dt)
    out["d"] = d.astype(np.float16)
    if kind == "q2_0":
        out["qs"] = _pack_q2_0(codes, d)["qs"]
    else:
        out["qs"] = _pack_iq4nl(codes)
    nd = n - bmat
    m = {"proj": float((nd * D).sum() / max(float(dD.sum()), 1e-30)),
         "ratio": float(np.sqrt((nd * nd).sum(axis=1)).sum() / (dnorm.sum() + 1e-30)),
         "cand_count": len(cands)}
    return out.tobytes(), n.reshape(-1), m


# ------------------------------------------------------------------ metrics
def err(new_f, ref_f):
    diff = new_f - ref_f
    rmse = float(np.sqrt(np.mean(diff * diff)))
    return {"rmse": rmse, "maxabs": float(np.max(np.abs(diff))),
            "rel_rmse": rmse / (float(np.sqrt(np.mean(ref_f * ref_f))) + 1e-12)}

def delta_stats(new_f, ablit_f, base_f):
    a = ablit_f - base_f; b = new_f - base_f
    na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
    # proj_ablation is the behavioural metric: the fraction of the abliteration delta's own component that
    # survived. norm_ratio > 1 means the perturbation was inflated with noise orthogonal to that direction.
    return {"proj_ablation": float(np.dot(b, a) / (float(np.dot(a, a)) + 1e-30)),
            "cos_ablation_preserved": float(np.dot(a, b) / (na * nb + 1e-30)),
            "norm_ratio": nb / (na + 1e-30),
            "ablation_norm": na}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablit", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out")
    ap.add_argument("--mode", choices=["analyze", "write"], default="analyze")
    ap.add_argument("--report", default="/tmp/abl-repair-report.json")
    ap.add_argument("--limit", type=int, default=0, help="first N targets only (never with --write)")
    ap.add_argument("--policy", choices=["delta", "rmse"], default="delta",
                    help="delta = keep the abliteration delta (variant C); rmse = least error against SC117 values")
    a = ap.parse_args()
    t0 = time.time()

    ab = parse_gguf(a.ablit); bs = parse_gguf(a.base)
    for g, tag in ((ab, "ablit"), (bs, "base ")):
        print("%s %s: ver=%d tensors=%d kv=%d align=%d size=%d data_base=%d"
              % (tag, g["path"], g["ver"], g["n_tensors"], g["n_kv"], g["alignment"], g["size"], g["data_base"]))
    for g, tag in ((ab, "ablit"), (bs, "base ")):
        c = layout_check(g)
        print("layout %s: ok=%s mismatches=%d end_model=%d trailing=%d" % (tag, c["ok"], c["n_mismatch"], c["end_model"], c["trailing_bytes"]))
        if not c["ok"]:
            print("  sample:", c["sample"])
            raise SystemExit("offset model does not reproduce %s - aborting" % tag)

    bidx = {t["name"]: t for t in bs["tensors"]}
    targets = []
    for t in ab["tensors"]:
        if not t["name"].endswith("ffn_down_shexp.weight"):
            continue
        L = int(t["name"].split(".")[1])
        want = PAIR_BY_LAYER[L][1]
        bt = bidx[t["name"]]["ty"]
        if bt != want:
            raise SystemExit("layer %d: base carries %s but the compiled table wants %s" % (L, TYPENAME[bt], TYPENAME[want]))
        if t["ty"] == want:
            continue
        if (PAIR_BY_LAYER[L][0], want) not in DOWN_PAIRS:
            raise SystemExit("pair (%s,%s) at layer %d is not compiled" % (TYPENAME[PAIR_BY_LAYER[L][0]], TYPENAME[want], L))
        targets.append({"name": t["name"], "layer": L, "from": t["ty"], "to": want,
                        "routed": PAIR_BY_LAYER[L][0], "dims": t["dims"],
                        "abs_ab": ab["data_base"] + t["off"], "abs_bs": bs["data_base"] + bidx[t["name"]]["off"]})
    by_type = dict(Counter(TYPENAME[t["to"]] for t in targets))
    by_pair = dict(Counter("(%s,%s)" % (TYPENAME[t["routed"]], TYPENAME[t["to"]]) for t in targets))
    print("targets: %d tensors; by type %s; pairs after repair %s" % (len(targets), by_type, by_pair))
    if a.limit:
        targets = targets[:a.limit]
        print("--limit: %d" % len(targets))

    fa = open(a.ablit, "rb"); fb = open(a.base, "rb")

    def rd(f, off, n):
        f.seek(off); b = f.read(n)
        if len(b) != n:
            raise SystemExit("short read at offset %d (%d/%d)" % (off, len(b), n))
        return b

    ok1 = n1 = ok2 = n2 = 0
    for t in targets:
        if t["to"] == 20:
            n = tensor_bytes(t["dims"], 20)
            buf = rd(fb, t["abs_bs"], n)
            v, d = decode_iq4nl(buf)
            n1 += 1
            if encode_iq4nl_carry(v, d)[0] == buf:
                ok1 += 1
            else:
                re_ = encode_iq4nl_carry(v, d)[0]
                print("  SELFTEST-1 FAIL %s: %d/%d bytes differ" % (t["name"], sum(1 for i in range(len(buf)) if buf[i] != re_[i]), len(buf)))
        else:
            n = tensor_bytes(t["dims"], 42)
            buf = rd(fb, t["abs_bs"], n)
            v, d = decode_q2_0(buf)
            n2 += 1
            # The right inverse test is the CARRY variant: the file's stored fp16 scale is reproduced and
            # the codes recovered. encode_q2_0_fork re-derives d = amax(block), which is the quantizer's
            # amax over the ORIGINAL weights, not over the already-quantised values -- it cannot invert
            # an existing Q2_0 tensor, so using it here was a test-design error.
            re_ = encode_q2_0_carry(v, d)[0]
            if re_ == buf:
                ok2 += 1
            else:
                bl_o = np.frombuffer(buf, dtype=DT_Q2_0)
                bl_r = np.frombuffer(re_, dtype=DT_Q2_0)
                nz = bl_o["d"].astype(np.float32) != 0
                print("  SELFTEST-2 FAIL %s: %d/%d bytes differ (%d/%d blocks have a zero scale, which are lossy by construction)"
                      % (t["name"], sum(1 for i in range(len(buf)) if buf[i] != re_[i]), len(buf), int((~nz).sum()), len(nz)))
                if bool(nz.any()):
                    bad_nz = int(((bl_o["qs"][nz] != bl_r["qs"][nz]).any(axis=1) | (bl_o["d"][nz] != bl_r["d"][nz])).sum())
                    print("    nonzero-scale blocks alone that differ: %d/%d" % (bad_nz, int(nz.sum())))
    print("SELFTEST-1 IQ4_NL decode -> re-encode at its own scales, byte-identical: %d/%d" % (ok1, n1))
    print("SELFTEST-2 Q2_0  decode -> re-encode at its own scales, byte-identical:  %d/%d" % (ok2, n2))
    if ok1 != n1 or ok2 != n2:
        raise SystemExit("codec self-tests failed - nothing written")

    rows = []
    payloads = {}
    for i, t in enumerate(targets):
        v, _ = decode_q8_0(rd(fa, t["abs_ab"], tensor_bytes(t["dims"], 8)))
        if t["to"] == 20:
            base_buf = rd(fb, t["abs_bs"], tensor_bytes(t["dims"], 20))
            base_v, d_old = decode_iq4nl(base_buf)
            A, _ = encode_iq4nl_fork(v)
            B, _ = encode_iq4nl_carry(v, d_old)
            va, _ = decode_iq4nl(A); vb, _ = decode_iq4nl(B)
        else:
            base_buf = rd(fb, t["abs_bs"], tensor_bytes(t["dims"], 42))
            base_v, d_old = decode_q2_0(base_buf)
            A, _ = encode_q2_0_fork(v)
            B, _ = encode_q2_0_carry(v, d_old)
            va, _ = decode_q2_0(A); vb, _ = decode_q2_0(B)
        ea, eb = err(va, v), err(vb, v)
        C, vc, metaC = encode_delta(v, base_v, "iq4nl" if t["to"] == 20 else "q2_0")
        ec = err(vc, v)
        ds = {"A": delta_stats(va, v, base_v), "B": delta_stats(vb, v, base_v), "C": delta_stats(vc, v, base_v)}
        cand = {"A": (A, va, ea), "B": (B, vb, eb), "C": (C, vc, ec)}
        pick = "C" if a.policy == "delta" else min(("A", "B", "C"), key=lambda k: cand[k][2]["rmse"])
        payload, best_v, best_err = cand[pick]
        best_ds = ds[pick]
        if len(payload) != tensor_bytes(t["dims"], t["to"]):
            raise SystemExit("%s: encoded %d bytes, expected %d" % (t["name"], len(payload), tensor_bytes(t["dims"], t["to"])))
        # Gate the payload that is actually written: re-decode it and require bit agreement with the
        # values the encoder claims it encodes. This is what catches a wrong block size or a lost scale.
        rt = decode_iq4nl(payload)[0] if t["to"] == 20 else decode_q2_0(payload)[0]
        if not np.array_equal(rt, best_v):
            nd = int(np.count_nonzero(rt != best_v))
            raise SystemExit("%s: payload round-trip differs from the encoded values in %d of %d elements"
                             % (t["name"], nd, rt.size))
        payloads[t["name"]] = payload
        rows.append(dict(name=t["name"], layer=t["layer"], src=TYPENAME[t["from"]], dst=TYPENAME[t["to"]],
                         from_ty=t["from"], to_ty=t["to"], dims=t["dims"], variant=pick,
                         rmse=best_err["rmse"], rel_rmse=best_err["rel_rmse"],
                         rmseA=ea["rel_rmse"], rmseB=eb["rel_rmse"], rmseC=ec["rel_rmse"],
                         projA=ds["A"]["proj_ablation"], projB=ds["B"]["proj_ablation"], projC=ds["C"]["proj_ablation"],
                         ratioA=ds["A"]["norm_ratio"], ratioB=ds["B"]["norm_ratio"], ratioC=ds["C"]["norm_ratio"],
                         **best_ds))
        if (i + 1) % 12 == 0 or i + 1 == len(targets):
            print("  encoded %d/%d  last %s variant %s rel_rmse %.4g proj %.3f"
                  % (i + 1, len(targets), t["name"], pick, rows[-1]["rel_rmse"], rows[-1]["proj_ablation"]))

    print("\n%-6s %-8s %-8s %-7s %-9s %-8s %-8s  %s" % ("layer", "from", "to", "variant", "rel_rmse", "proj", "ratio", "proj A / B / C"))
    for r in rows:
        print("%-6d %-8s %-8s %-7s %-9.4g %-8.3f %-8.3f  %.3f / %.3f / %.3f"
              % (r["layer"], r["src"], r["dst"], r["variant"], r["rel_rmse"], r["proj_ablation"],
                 r["norm_ratio"], r["projA"], r["projB"], r["projC"]))
    if not rows:
        print("verdict: profile-clean -- 0 tensors break the compiled expert profile")
        json.dump({"ablit": a.ablit, "base": a.base, "mode": a.mode, "targets": 0,
                   "verdict": "profile-clean"}, open(a.report, "w"), indent=1)
        print("report ->", a.report)
        return
    import statistics
    summ = {"tensors": len(rows), "policy": a.policy, "variants": dict(Counter(r["variant"] for r in rows)),
            "rel_rmse_mean": statistics.fmean(r["rel_rmse"] for r in rows),
            "rel_rmse_worst": max(r["rel_rmse"] for r in rows),
            "proj_mean": statistics.fmean(r["proj_ablation"] for r in rows),
            "proj_min": min(r["proj_ablation"] for r in rows),
            "ratio_mean": statistics.fmean(r["norm_ratio"] for r in rows),
            "proj_by_variant": {k: round(statistics.fmean(r["proj" + k] for r in rows), 4) for k in "ABC"},
            "rel_rmse_by_variant": {k: round(statistics.fmean(r["rmse" + k] for r in rows), 4) for k in "ABC"},
            "bytes_saved": sum(tensor_bytes(r["dims"], 8) - tensor_bytes(r["dims"], r["to_ty"]) for r in rows),
            "payload": {r["name"]: {"from": r["from_ty"], "to": r["to_ty"],
                                    "from_bytes": tensor_bytes(r["dims"], 8),
                                    "to_bytes": tensor_bytes(r["dims"], r["to_ty"])} for r in rows}}
    print("\nsummary:", json.dumps(summ))
    json.dump({"ablit": a.ablit, "base": a.base, "mode": a.mode, "selftest": {"iq4_nl": [ok1, n1], "q2_0": [ok2, n2]},
               "summary": summ, "tensors": rows}, open(a.report, "w"), indent=1)
    print("report ->", a.report)

    if a.mode != "write":
        print("analyze only: nothing written")
        return
    if a.limit:
        raise SystemExit("--write with --limit would emit a half-repaired file")
    if not a.out:
        raise SystemExit("--write needs --out")

    al = ab["alignment"]
    tgt = {t["name"]: t for t in targets}
    new_ty = {t["name"]: t["ty"] for t in ab["tensors"]}
    for r in rows:
        new_ty[r["name"]] = tgt[r["name"]]["to"]
    order = sorted(ab["tensors"], key=lambda t: t["off"])
    offs, end = layout_model(ab, {k: v for k, v in new_ty.items()})
    table = bytearray()
    for t in ab["tensors"]:
        nb = t["name"].encode()
        table += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"]))
        for d in t["dims"]:
            table += struct.pack("<Q", d)
        table += struct.pack("<I", new_ty[t["name"]]) + struct.pack("<Q", offs[t["name"]])
    pre = ab["head"] + ab["kv_raw"] + bytes(table)
    pad = ((len(pre) + al - 1) // al * al) - len(pre)
    total = len(pre) + pad + end
    print("write: header+kv+table=%d pad=%d data_end=%d total=%d (source %d, delta %+d)"
          % (len(pre), pad, end, total, ab["size"], total - ab["size"]))
    tmp = a.out + ".partial"
    with open(tmp, "wb") as fo:
        fo.write(pre); fo.write(b"\0" * pad)
        cur = 0
        for t in order:
            if offs[t["name"]] > cur:
                fo.write(b"\0" * (offs[t["name"]] - cur))
            elif offs[t["name"]] < cur:
                raise SystemExit("layout drift at %s (%d < %d)" % (t["name"], offs[t["name"]], cur))
            if t["name"] in payloads:
                fo.write(payloads[t["name"]])
            else:
                n = tensor_bytes(t["dims"], t["ty"])
                fa.seek(ab["data_base"] + t["off"])
                got = 0
                while got < n:
                    c = fa.read(min(8 << 20, n - got))
                    if not c:
                        raise SystemExit("short copy at %s" % t["name"])
                    fo.write(c); got += len(c)
            cur = offs[t["name"]] + tensor_bytes(t["dims"], new_ty[t["name"]])
        fo.flush(); os.fsync(fo.fileno())
    got = os.path.getsize(tmp)
    if got != total:
        raise SystemExit("wrote %d bytes, expected %d" % (got, total))
    # Verify the written file BEFORE publishing it: re-parse it, require the KV region to be byte-identical
    # to the source, require every tensor's name/dims/type/offset to be what we intended, and prove each
    # repaired payload actually sits at the offset the new table claims.
    g = parse_gguf(tmp)
    if g["kv_raw"] != ab["kv_raw"]:
        raise SystemExit("verify: KV region differs from the source (%d vs %d bytes)"
                         % (len(g["kv_raw"]), len(ab["kv_raw"])))
    if (g["ver"], g["n_kv"], g["n_tensors"]) != (ab["ver"], ab["n_kv"], ab["n_tensors"]):
        raise SystemExit("verify: header counts changed: %s" % ((g["ver"], g["n_kv"], g["n_tensors"]),))
    src_by = {t["name"]: t for t in ab["tensors"]}
    with open(tmp, "rb") as fo:
        for t in g["tensors"]:
            s = src_by.get(t["name"])
            if s is None:
                raise SystemExit("verify: unexpected tensor %s" % t["name"])
            if s["dims"] != t["dims"]:
                raise SystemExit("verify: dims changed for %s" % t["name"])
            if t["ty"] != new_ty[t["name"]]:
                raise SystemExit("verify: %s is type %d, expected %d" % (t["name"], t["ty"], new_ty[t["name"]]))
            if t["off"] != offs[t["name"]]:
                raise SystemExit("verify: %s offset %d, expected %d" % (t["name"], t["off"], offs[t["name"]]))
        checked = 0
        for name in sorted(payloads):
            t = src_by[name]
            fo.seek(g["data_base"] + offs[name])
            back = fo.read(tensor_bytes(t["dims"], new_ty[name]))
            if back != payloads[name]:
                raise SystemExit("verify: bytes at %s (offset %d) are not what was encoded" % (name, offs[name]))
            checked += 1
    print("verify: kv identical; %d tensors; %d repaired payloads found at their declared offsets"
          % (g["n_tensors"], checked))
    os.replace(tmp, a.out)
    print("wrote ->", a.out, got, "bytes")
    print("elapsed %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
