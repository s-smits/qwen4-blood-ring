#!/usr/bin/env python3
"""Offline MLX/Metal affine quantizer (Q8_g64 / Q4_g64) for DFlash 2 checkpoints.

Usage:
    python3 scripts/quantize_dflash2.py <src_dir> <out_dir> [--bits 8|4]
"""
import argparse
import json
import os
import shutil
import struct
import time
import numpy as np


def bf16_to_f32(raw_u16):
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16(arr):
    u32 = arr.astype(np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def quantize_affine_g64(w_f32, bits):
    """Bit-exact affine quantization: w = q * scale + bias, gs=64, packed LE U32."""
    out_dim, in_dim = w_f32.shape
    assert in_dim % 64 == 0, f"in_dim {in_dim} not divisible by 64"
    ng = in_dim // 64
    g = w_f32.reshape(out_dim, ng, 64)
    w_min = g.min(axis=-1)
    w_max = g.max(axis=-1)
    qmax = float((1 << bits) - 1)
    scale = (w_max - w_min) / qmax
    scale = np.where(scale == 0.0, 1.0, scale).astype(np.float32)
    s_bf16 = f32_to_bf16(scale)
    b_bf16 = f32_to_bf16(w_min)
    s_exact = bf16_to_f32(s_bf16)[:, :, None]
    b_exact = bf16_to_f32(b_bf16)[:, :, None]
    q = np.clip(np.rint((g - b_exact) / s_exact), 0.0, qmax).astype(np.uint32)
    rec = q.astype(np.float32) * s_exact + b_exact
    rmse = float(np.sqrt(np.mean((rec - g) ** 2)))
    q_flat = q.reshape(out_dim, in_dim)
    if bits == 8:
        packed = q_flat.astype(np.uint8).view(np.uint32)
    elif bits == 4:
        q8 = q_flat.reshape(out_dim, in_dim // 8, 8)
        packed = (
            q8[:, :, 0]
            | (q8[:, :, 1] << 4)
            | (q8[:, :, 2] << 8)
            | (q8[:, :, 3] << 12)
            | (q8[:, :, 4] << 16)
            | (q8[:, :, 5] << 20)
            | (q8[:, :, 6] << 24)
            | (q8[:, :, 7] << 28)
        ).astype(np.uint32)
    else:
        raise ValueError(f"unsupported bits: {bits}")
    return np.ascontiguousarray(packed), np.ascontiguousarray(s_bf16), np.ascontiguousarray(b_bf16), rmse


def write_safetensors(path, tensors, metadata=None):
    header = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    chunks = []
    for name in sorted(tensors.keys()):
        dtype_str, shape, raw_bytes = tensors[name]
        n = len(raw_bytes)
        header[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [offset, offset + n]}
        chunks.append(raw_bytes)
        offset += n
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (16 - ((8 + len(hbytes)) % 16)) % 16
    hbytes += b" " * pad
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)
    return os.path.getsize(path)


def convert(src_dir, out_dir, bits, mixed_mlp_q4=False):
    t0 = time.perf_counter()
    if os.path.exists(os.path.join(src_dir, "mask_embedding.pt")):
        raise RuntimeError(
            f"Unsupported mask_embedding.pt found in {src_dir}; runtime does not merge external mask embeddings yet"
        )
    src_file = os.path.join(src_dir, "model.safetensors")
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy2(os.path.join(src_dir, "config.json"), os.path.join(out_dir, "config.json"))
    with open(src_file, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data_start = 8 + hlen
        out_tensors = {}
        rmses = []
        for k in sorted(hdr.keys()):
            if k == "__metadata__":
                continue
            info = hdr[k]
            s0, s1 = info["data_offsets"]
            f.seek(data_start + s0)
            raw = f.read(s1 - s0)
            shape = info["shape"]
            dtype = info["dtype"]
            is_linear = k.endswith(".weight") and len(shape) == 2 and (shape[1] % 64 == 0)
            if is_linear:
                assert dtype == "BF16", f"unexpected dtype {dtype} for {k}"
                t_bits = 4 if (mixed_mlp_q4 and ".mlp." in k) else bits
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                w_f32 = bf16_to_f32(u16)
                pk, sc, bi, rmse = quantize_affine_g64(w_f32, t_bits)
                rmses.append(rmse)
                prefix = k[: -len(".weight")]
                out_tensors[k] = ("U32", list(pk.shape), pk.tobytes())
                out_tensors[f"{prefix}.scales"] = ("BF16", list(sc.shape), sc.tobytes())
                out_tensors[f"{prefix}.biases"] = ("BF16", list(bi.shape), bi.tobytes())
            else:
                out_tensors[k] = (dtype, shape, raw)
    out_file = os.path.join(out_dir, "dflash2_weights.safetensors")
    fmt = "mixed_q8_mlp_q4_g64" if mixed_mlp_q4 else f"q{bits}_g64"
    sz = write_safetensors(
        out_file,
        out_tensors,
        metadata={"format": fmt, "source": "dflash2"},
    )
    dt = time.perf_counter() - t0
    print(
        f"{fmt}: {len(out_tensors)} tensors, {sz / (1024 * 1024):.1f} MiB, "
        f"mean_rmse={np.mean(rmses):.6f} ({dt:.2f}s) -> {out_file}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--bits", type=int, choices=[4, 8], default=8)
    ap.add_argument("--mixed-mlp-q4", action="store_true", help="Quantize MLP projections to Q4 while keeping attention/conv/fc at --bits")
    args = ap.parse_args()
    convert(args.src_dir, args.out_dir, args.bits, mixed_mlp_q4=args.mixed_mlp_q4)


if __name__ == "__main__":
    main()
