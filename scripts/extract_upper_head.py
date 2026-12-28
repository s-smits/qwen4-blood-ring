#!/usr/bin/env python3
"""Extract the upper half [offset .. vocab) of language_model.lm_head from rank0_weights.safetensors.

Produces a compact 197.03 MiB zero-copy-mmapable `lm_head_upper.safetensors` for R3 in
R0/R3 Split lm_head mode (zero resharding of existing stage weights).
"""
import argparse, json, os, struct, sys

def extract_upper_head(src_path: str, out_path: str, vocab_offset: int) -> None:
    with open(src_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len

        keys = [
            "language_model.lm_head.weight",
            "language_model.lm_head.scales",
            "language_model.lm_head.biases",
        ]
        out_hdr = {}
        slices = []
        cursor = 0
        for k in keys:
            if k not in header:
                raise KeyError(f"missing {k} in {src_path}")
            meta = header[k]
            shape = meta["shape"]
            if len(shape) != 2:
                raise ValueError(f"{k} expected 2D shape, got {shape}")
            n_rows, cols = int(shape[0]), int(shape[1])
            if vocab_offset <= 0 or vocab_offset >= n_rows or (vocab_offset % 64) != 0:
                raise ValueError(f"invalid vocab_offset={vocab_offset} for n_rows={n_rows}")
            a, b = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            total_b = b - a
            if total_b % n_rows != 0:
                raise ValueError(f"{k} byte_len {total_b} not divisible by n_rows {n_rows}")
            row_b = total_b // n_rows
            keep_rows = n_rows - vocab_offset
            src_off = data_base + a + vocab_offset * row_b
            keep_b = keep_rows * row_b
            # Keep 64-byte alignment inside output payload for zero-copy Metal safety
            pad = (64 - (cursor % 64)) % 64
            cursor += pad
            out_hdr[k] = {
                "dtype": meta["dtype"],
                "shape": [keep_rows, cols],
                "data_offsets": [cursor, cursor + keep_b],
            }
            slices.append((pad, src_off, keep_b))
            cursor += keep_b

        out_hdr["__metadata__"] = {
            "vocab_offset": str(vocab_offset),
            "vocab_size": str(n_rows),
        }
        hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
        # Pad header JSON to 64-byte boundary so payload starts aligned
        hdr_pad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
        hdr_bytes += b" " * hdr_pad

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "wb") as out:
            out.write(struct.pack("<Q", len(hdr_bytes)))
            out.write(hdr_bytes)
            for pad, src_off, keep_b in slices:
                if pad:
                    out.write(b"\x00" * pad)
                f.seek(src_off)
                rem = keep_b
                while rem > 0:
                    chunk = f.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(f"unexpected EOF reading {src_path}")
                    out.write(chunk)
                    rem -= len(chunk)
        os.replace(tmp_path, out_path)
        print(f"OK: wrote {out_path} ({os.path.getsize(out_path) / (1024*1024):.2f} MiB, offset={vocab_offset}, rows={keep_rows})")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rank0_safetensors")
    ap.add_argument("out_safetensors")
    ap.add_argument("--offset", type=int, default=124160)
    args = ap.parse_args()
    extract_upper_head(args.rank0_safetensors, args.out_safetensors, args.offset)

if __name__ == "__main__":
    main()
