#!/usr/bin/env python3
"""Local validation of abl-repair.py's codecs against a literal scalar transliteration of the
fork's C, before anything touches the 47 GB files on steamer. All synthetic, seconds to run."""
import importlib.util, math, os, random, struct, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ar", os.path.join(HERE, "abl-repair.py"))
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)

VALS = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
F32 = np.float32
fails = []


def f32(v):
    return np.float32(v)


def best_scalar(x):
    """fork ggml-quants.c:26 best_index_int8(16, kvalues_iq4nl, x), literal."""
    x = f32(x)
    if x <= f32(VALS[0]):
        return 0
    if x >= f32(VALS[15]):
        return 15
    ml, mu = 0, 15
    while mu - ml > 1:
        mav = (ml + mu) // 2
        if x < f32(VALS[mav]):
            mu = mav
        else:
            ml = mav
    return mu - 1 if f32(x - f32(VALS[mu - 1])) < f32(f32(VALS[mu]) - x) else mu


def ref_iq4nl_block(x, ntry=7):
    """Literal transliteration of quantize_row_iq4_nl_impl(super_block_size=32, block_size=32,
    quant_weights=NULL) -> quantize_iq4_nl's per-32-element block (ggml-quants.c:5321,5432)."""
    q4 = [0] * 16
    amax, mx = f32(0), f32(0)
    for j in range(32):
        ax = f32(abs(x[j]))
        if ax > amax:
            amax, mx = ax, f32(x[j])
    scales0 = f32(0)
    if amax >= f32(1e-15):
        d = f32(-mx / f32(VALS[0]))
        idd = f32(1.0) / d if d != 0 else f32(0)
        L = [best_scalar(idd * f32(x[j])) for j in range(32)]
        sumqx = f32(0); sumq2 = f32(0)
        for j in range(32):
            w = f32(f32(x[j]) * f32(x[j]))
            qv = f32(VALS[L[j]])
            sumqx = f32(sumqx + f32(f32(w * qv) * f32(x[j])))
            sumq2 = f32(sumq2 + f32(f32(w * qv) * qv))
        d = f32(sumqx / sumq2) if sumq2 > 0 else f32(0)
        best_ = f32(d * sumqx)
        for itry in range(-ntry, ntry + 1):
            idd = f32(f32(itry) + f32(VALS[0])) / mx if mx != 0 else f32(0)
            L2 = [best_scalar(idd * f32(x[j])) for j in range(32)]
            s1 = f32(0); s2 = f32(0)
            for j in range(32):
                w = f32(f32(x[j]) * f32(x[j]))
                qv = f32(VALS[L2[j]])
                s1 = f32(s1 + f32(f32(w * qv) * f32(x[j])))
                s2 = f32(s2 + f32(f32(w * qv) * qv))
            if s2 > 0 and f32(s1 * s1) > f32(best_ * s2):
                d = f32(s1 / s2)
                best_ = f32(d * s1)
        scales0 = d
    dh = f32(scales0)
    idd = (f32(1.0) / scales0) if scales0 != 0 else f32(0)
    L = [best_scalar(idd * f32(x[j])) for j in range(32)]
    for j in range(16):
        q4[j] = L[j] | (L[16 + j] << 4)
    return struct.pack("<e", float(dh)) + bytes(q4)


def ref_q2_0_block(x):
    """Literal quantize_row_q2_0_ref (ggml-quants.c:72)."""
    amax = f32(0)
    for j in range(64):
        a = f32(abs(x[j]))
        if a > amax:
            amax = a
    d = amax
    idd = f32(1.0) / d if d > 0 else f32(0)
    qs = [0] * 16
    for j in range(64):
        q = int(roundf_away(f32(f32(x[j]) * idd))) + 1
        q = 0 if q < 0 else (3 if q > 3 else q)
        qs[j // 4] |= (q << ((j % 4) * 2))
    return struct.pack("<e", float(d)) + bytes(qs)


def roundf_away(v):
    """C roundf(): half away from zero."""
    return math.floor(float(v) + 0.5) if v >= 0 else -math.floor(-float(v) + 0.5)


def rnd_vector(kind, n):
    if kind == "normal":
        return [float(np.random.normal(0, 1)) for _ in range(n)]
    if kind == "heavy":
        return [float(np.random.normal(0, 1) * (8 if np.random.rand() < 0.05 else 1)) for _ in range(n)]
    if kind == "sparse":
        return [0.0 if np.random.rand() < 0.7 else float(np.random.normal(0, 0.3)) for _ in range(n)]
    if kind == "zero":
        return [0.0] * n
    if kind == "tiny":
        return [float(np.random.normal(0, 1e-16)) for _ in range(n)]
    if kind == "single":
        v = [0.0] * n
        v[random.randrange(n)] = float(np.random.choice([-1, 1])) * 3.7
        return v
    if kind == "negmax":
        return [float(np.random.uniform(0, 1)) for _ in range(n - 1)] + [-9.5]
    raise SystemExit(kind)


def t_best_index():
    al = np.concatenate([
        np.random.normal(0, 40, 5000).astype(np.float32),
        np.array(VALS, dtype=np.float32),
        np.array([(VALS[i] + VALS[i + 1]) / 2 for i in range(15)], dtype=np.float32),
        np.array([-200.0, -127.0, -126.9999, 112.9999, 113.0, 300.0, 0.0, -0.0], dtype=np.float32),
    ])
    got = ar.best_index_iq4nl(al)
    bad = [(float(a), int(g), best_scalar(a)) for a, g in zip(al, got) if int(g) != best_scalar(a)]
    print("T1 best_index_int8 over %d probes: %d mismatches%s" % (len(al), len(bad), ("  e.g. %s" % bad[:4]) if bad else ""))
    if bad:
        fails.append("T1")


def t_iq4nl_carry():
    """Gate: my decoder+packer must reproduce an existing IQ4_NL payload byte for byte.
    Blocks whose stored scale is 0 are excluded: every value collapses to 0 there, so the codes
    are unrecoverable by construction, not by a codec error."""
    rng = np.random.default_rng(7)
    tot = bad = 0
    for trial in range(40):
        nb = 200
        codes = rng.integers(0, 16, (nb, 32), dtype=np.int8)
        d0 = [0.0, -1.5, 1.5, 1e-4, 3.25, -0.0078125, 127.0][trial % 7]
        d_all = np.full(nb, d0 * (1 if trial % 3 else -1), dtype=np.float32)
        if trial % 5 == 0:
            d_all[: nb // 3] = 0.0
        raw = np.zeros((nb,), ar.DT_IQ4_NL)
        raw["d"] = d_all.astype(np.float16)
        raw["qs"] = ar._pack_iq4nl(codes)
        v, dd = ar.decode_iq4nl(raw.tobytes())
        re_, _ = ar.encode_iq4nl_carry(v, dd)
        reb = np.frombuffer(re_, dtype=ar.DT_IQ4_NL)
        keep = dd != 0
        tot += int(keep.sum())
        bad += int(((raw["qs"][keep] != reb["qs"][keep]).any(axis=1) | (raw["d"][keep] != reb["d"][keep])).sum())
    print("T2 IQ4_NL decode->carry re-encode over %d nonzero-scale blocks: %d mismatched" % (tot, bad))
    if bad:
        fails.append("T2")


def t_q2_0_carry():
    rng = np.random.default_rng(11)
    tot = bad = 0
    for trial in range(20):
        nb = 100
        codes = rng.integers(0, 4, (nb, 64), dtype=np.uint8)
        d = np.full(nb, [0.0, 2.5, -2.5, 0.0625, 40.0][trial % 5], dtype=np.float32)
        raw = np.zeros((nb,), ar.DT_Q2_0)
        raw["d"] = d.astype(np.float16)
        raw["qs"] = (codes[:, 0::4] | (codes[:, 1::4] << 2) | (codes[:, 2::4] << 4) | (codes[:, 3::4] << 6)).astype(np.uint8)
        v, dd = ar.decode_q2_0(raw.tobytes())
        re_, _ = ar.encode_q2_0_carry(v, dd)
        reb = np.frombuffer(re_, dtype=ar.DT_Q2_0)
        keep = dd != 0
        tot += int(keep.sum())
        bad += int(((raw["qs"][keep] != reb["qs"][keep]).any(axis=1) | (raw["d"][keep] != reb["d"][keep])).sum())
    print("T3 Q2_0 decode->carry re-encode over %d nonzero-scale blocks: %d mismatched" % (tot, bad))
    if bad:
        fails.append("T3")


def t_fork_vs_scalar():
    kinds = ["normal", "heavy", "sparse", "zero", "tiny", "single", "negmax"]
    nbad = ntot = 0
    worst = []
    for kind in kinds:
        for _ in range(12):
            blocks = [rnd_vector(kind, 32) for _ in range(60)]
            vec = np.array(sum(blocks, []), dtype=np.float32)
            mine = ar.encode_iq4nl_fork(vec)[0]
            ref = b"".join(ref_iq4nl_block(b) for b in blocks)
            ntot += 1
            if mine != ref:
                nbad += 1
                idx = [i for i in range(len(mine)) if mine[i] != ref[i]]
                worst.append((kind, len(idx), len(mine), idx[0]))
    print("T4 encode_iq4nl_fork vs scalar C transliteration: %d/%d blocks identical  mismatches=%d" % (ntot - nbad, ntot, nbad))
    for w in worst[:5]:
        print("   ", w)
    if nbad:
        fails.append("T4")


def t_q2_0_vs_scalar():
    kinds = ["normal", "heavy", "sparse", "zero", "tiny", "single", "negmax"]
    nbad = ntot = 0
    for kind in kinds:
        for _ in range(12):
            blocks = [rnd_vector(kind, 64) for _ in range(40)]
            vec = np.array(sum(blocks, []), dtype=np.float32)
            mine = ar.encode_q2_0_fork(vec)[0]
            ref = b"".join(ref_q2_0_block(b) for b in blocks)
            ntot += 1
            if mine != ref:
                nbad += 1
    print("T5 encode_q2_0_fork vs scalar C transliteration: %d/%d blocks identical  mismatches=%d" % (ntot - nbad, ntot, nbad))
    if nbad:
        fails.append("T5")


def t_q8_to_iq4nl_pipeline():
    """The actual job shape: a Q8_0 payload -> floats -> IQ4_NL payload, and the error we accept."""
    rng = np.random.default_rng(23)
    n = 16384
    v = (rng.normal(0, 1, n) * np.where(rng.random(n) < 0.03, 9.0, 1.0)).astype(np.float32)
    raw = np.zeros((n // 32,), ar.DT_Q8_0)
    amax = np.abs(v.reshape(-1, 32)).max(axis=1)
    raw["d"] = amax.astype(np.float16)
    raw["q"] = np.clip(ar.round_away(v.reshape(-1, 32) / np.where(amax[:, None] > 0, amax[:, None], 1)), -128, 127).astype(np.int8)
    vq, _ = ar.decode_q8_0(raw.tobytes())
    A, _ = ar.encode_iq4nl_fork(vq)
    va, _ = ar.decode_iq4nl(A)
    B, _ = ar.encode_iq4nl_carry(vq, raw["d"].astype(np.float32))
    vb, _ = ar.decode_iq4nl(B)
    ea = ar.err(va, vq); eb = ar.err(vb, vq)
    print("T6 Q8_0 -> IQ4_NL on a synthetic tensor: variantA rel_rmse=%.4f  variantB rel_rmse=%.4f" % (ea["rel_rmse"], eb["rel_rmse"]))
    if min(ea["rel_rmse"], eb["rel_rmse"]) > 0.12:
        fails.append("T6 quality suspicious: %.4f" % min(ea["rel_rmse"], eb["rel_rmse"]))


def t_round_away():
    xs = [0.5, -0.5, 1.5, -1.5, 2.4999, -2.4999, 0.4999999, -0.4999999, 0.0, 7.5, -7.5]
    got = ar.round_away(np.array(xs, dtype=np.float32))
    bad = [(x, float(g), roundf_away(f32(x))) for x, g in zip(xs, got) if float(g) != roundf_away(f32(x))]
    print("T7 round_away vs C roundf: %d mismatches%s" % (len(bad), ("  %s" % bad) if bad else ""))
    if bad:
        fails.append("T7")


t_best_index()
t_round_away()
t_iq4nl_carry()
t_q2_0_carry()
t_fork_vs_scalar()
t_q2_0_vs_scalar()
t_q8_to_iq4nl_pipeline()
print("\nVERDICT:", "ALL PASS" if not fails else "FAILURES: %s" % fails)
sys.exit(1 if fails else 0)
