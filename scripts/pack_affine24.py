#!/usr/bin/env python3
"""Pack switched Q4 g64 expert metadata into a new worker shard, losslessly."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

WIDTH = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4, "I32": 4, "U8": 1, "I8": 1, "I64": 8}
EXPERT = re.compile(r"(language_model\.model\.layers\.\d+\.mlp\.switch_mlp\.(?:gate|up|down)_proj)\.(?:scales|biases|weight|affine24)")
BLOCK = 262144


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def read_header(f):
    size = os.fstat(f.fileno()).st_size
    length = int.from_bytes(f.read(8), "little")
    if not 0 < length <= min(16 << 20, size - 8):
        raise ValueError("invalid safetensors header size")
    hdr = json.loads(f.read(length).decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(hdr, dict):
        raise ValueError("invalid safetensors header")
    meta = hdr.get("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise ValueError("invalid safetensors metadata")
    meta = hdr.pop("__metadata__", None)
    spans = []
    for key, t in hdr.items():
        if not isinstance(t, dict) or set(t) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"invalid descriptor for {key}")
        dims, span = t["shape"], t["data_offsets"]
        if (not isinstance(dims, list) or len(dims) > 4 or not isinstance(span, list)
                or len(span) != 2 or any(type(n) is not int or not 0 <= n < 2**64 for n in dims + span)
                or not isinstance(t["dtype"], str) or t["dtype"] not in WIDTH
                or span[1] - span[0] != math.prod(dims) * WIDTH[t["dtype"]]):
            raise ValueError(f"invalid shape or span for {key}")
        spans.append(span)
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("hole or overlap in tensor payloads")
        cursor = end
    if cursor + 8 + length != size:
        raise ValueError("truncated file or trailing bytes")
    return meta, hdr, 8 + length


def read_at(f, start, size):
    raw = os.pread(f.fileno(), size, start)
    if len(raw) != size:
        raise EOFError("short read from input shard")
    return raw


def pack(sc, bi):
    a, b = sc & 0x7fff, bi & 0x7fff
    if np.any((a < 0x3a80) | (a >= 0x3e80) | (b < 0x3400) | (b >= 0x4400)):
        return None
    s = (sc & 0x8000) | ((bi & 0x8000) >> 1) | (a - 0x3a80) | (((b - 0x3400) & 0xf00) << 2)
    low = bi.astype("u1")
    sc2 = (s & 0x8000) | (0x3a80 + (s & 0x3ff))
    bi2 = ((s & 0x4000) << 1) | (0x3400 + ((s >> 2) & 0xf00) + low)
    if not np.array_equal(sc2, sc) or not np.array_equal(bi2, bi):
        raise ValueError("affine24 round trip failed")
    return s.astype("<u2", copy=False), low


def blocks(f, starts, count):
    for i in range(0, count, BLOCK):
        size = 2 * min(BLOCK, count - i)
        yield i, pack(*(np.frombuffer(read_at(f, p + 2 * i, size), "<u2") for p in starts))


def convert(src: Path, dst: Path):
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    with src.open("rb") as f:
        before = os.fstat(f.fileno())
        meta, hdr, base = read_header(f)
        targets = sorted({m[1] for key in hdr if (m := EXPERT.fullmatch(key))})
        if not targets:
            raise ValueError("no switched expert matrices found")
        output = dict(sorted(hdr.items(), key=lambda item: item[1]["data_offsets"]))
        packed = {}
        for prefix in targets:
            w, sc, bi = (hdr.get(prefix + suffix) for suffix in (".weight", ".scales", ".biases"))
            name = prefix + ".affine24"
            if (name in hdr or not w or not sc or not bi or w["dtype"] != "U32"
                    or sc["dtype"] != "BF16" or bi["dtype"] != "BF16" or sc["shape"] != bi["shape"]
                    or len(sc["shape"]) != 3 or not all(sc["shape"])
                    or w["shape"] != sc["shape"][:2] + [8 * sc["shape"][2]]):
                raise ValueError(f"expected regular Q4 g64 matrix: {prefix}")
            count = math.prod(sc["shape"])
            starts = [base + t["data_offsets"][0] for t in (sc, bi)]
            if any(pair is None for _, pair in blocks(f, starts, count)):
                continue
            del output[prefix + ".scales"], output[prefix + ".biases"]
            output[name] = {"dtype": "U8", "shape": sc["shape"] + [3]}
            packed[name] = starts, count
        cursor = 0
        for name, t in output.items():
            end = cursor + math.prod(t["shape"]) * WIDTH[t["dtype"]]
            output[name] = dict(t, data_offsets=[cursor, end])
            cursor = end
        # Metal reads Q4 codes in uint2 blocks and binds each plane on a
        # four-byte boundary. Check the final offsets before creating a file.
        for name, (_, count) in packed.items():
            w = output[name.removesuffix(".affine24") + ".weight"]
            if w["data_offsets"][0] % 8 or output[name]["data_offsets"][0] % 4 or count % 2:
                raise ValueError(f"unaligned packed projection: {name}")
        header = json.dumps(output if meta is None else dict(output, __metadata__=meta), separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dst.parent) as out:
            out.write(len(header).to_bytes(8, "little") + header)
            for name in output:
                if name in packed:
                    starts, count = packed[name]
                    pos = out.tell()  # U8 [E,N,G,3] stores a ushort plane followed by a byte plane.
                    for i, pair in blocks(f, starts, count):
                        if pair is None:
                            raise ValueError(f"{name} changed during conversion")
                        s, b = pair
                        out.seek(pos + 2 * i)
                        out.write(s)
                        out.seek(pos + 2 * count + i)
                        out.write(b)
                else:
                    start, end = hdr[name]["data_offsets"]
                    for i in range(start, end, 8 << 20):
                        out.write(read_at(f, base + i, min(8 << 20, end - i)))
            if out.tell() != 8 + len(header) + cursor:
                raise ValueError("unexpected output length")
            out.flush()
            os.fsync(out.fileno())
            after = os.fstat(f.fileno())
            if before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size:
                raise ValueError("input changed while converting")
            os.link(out.name, dst)  # Atomic publication, fails if another writer got there first.
        return len(packed), len(targets), sum(n for _, n in packed.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    done, total, saved = convert(args.src, args.dst)
    print(f"Packed {done}/{total} matrices, saved {saved:,} payload bytes in {args.dst}")
