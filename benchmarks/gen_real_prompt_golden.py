#!/usr/bin/env python3
"""Generate R0 coda references with MLX and the verifier's 32-token prompt.

The one-token case uses the first token. Prefill repeats the prompt twice.
The input consists of four identical embedding streams, without layers 0–29.
Each file contains contiguous little-endian BF16 tensors, without a header:
input [1,L,8192], raw coda output [1,L,8192], last logits [1,1,248320].

With --continuation, also save 356 input rows and two runs of 100 decode
steps after 64 and 256 prompt tokens. Each step stores an int32 greedy ID
and 8192 raw BF16 values. Both runs use the original prompt embeddings.
"""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="MLX reference directory containing stage_model.py and optionally vendor/")
    parser.add_argument("--stage-dir", type=Path, required=True, help="Rank 0 checkpoint directory")
    parser.add_argument("--golden-dir", type=Path, required=True,
                        help="Directory containing token_ids.bin and r0_embed_out.bin")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for new references")
    parser.add_argument("--l1-only", action="store_true", help="Skip the 64-token prefill diagnostic")
    parser.add_argument("--continuation", action="store_true", help="Replay the eight-request prompt file")
    args = parser.parse_args()
    if not (args.source / "stage_model.py").is_file():
        parser.error("--source must contain stage_model.py")
    cases = [(1, "r0_real_l1.bin")]
    if not args.l1_only:
        cases.append((64, "r0_real_p64.bin"))
    continuation = "r0_continuation.bin"
    outputs = [name for _, name in cases]
    if args.continuation:
        outputs.append(continuation)
    for name in outputs:
        if (args.output / name).exists():
            parser.error(f"Reference already exists at {args.output / name}")

    os.environ.update(QWEN4_ANE="off", QWEN4_ANE_DECODE="off", QWEN4_ZINC_MOE="1")
    sys.path[:0] = [str(args.source.resolve()), str(args.source.resolve() / "vendor")]
    import mlx.core as mx
    import numpy as np
    from stage_model import Qwen4StageModel

    def bf16_bytes(x):
        return np.asarray(x.astype(mx.bfloat16).view(mx.uint16), dtype="<u2").tobytes()

    token_bytes = (args.golden_dir / "token_ids.bin").read_bytes()
    if len(token_bytes) != 32 * 4:
        parser.error("Expected 32 little-endian int32 prompt tokens")
    ids = np.frombuffer(token_bytes, dtype="<i4").copy()
    if np.any((ids < 0) | (ids >= 248320)):
        parser.error("Prompt contains an out-of-range token")
    args.output.mkdir(parents=True, exist_ok=True)
    model = Qwen4StageModel(rank=0, stage_dir=args.stage_dir, kv_bits=8,
                            draft_lm_head_bits=0, compile_mlp=True)
    try:
        if list(model.coda_ids) != list(range(30, 40)):
            raise ValueError("Expected the R0 split with layers 30–39")
        if model.text.hc_count != 4 or model.text.hidden_size != 2048:
            raise ValueError("Expected four hidden streams of width 2048")
        embeddings = model.embed_tokens(mx.array(ids[None, :], dtype=mx.int32))
        if bf16_bytes(embeddings) != (args.golden_dir / "r0_embed_out.bin").read_bytes():
            raise ValueError("MLX prompt embeddings disagree with the existing reference")
        for length, name in cases:
            h = mx.tile(embeddings[:, :length, :], (1, 2 if length == 64 else 1, 4))
            logits, raw, *_ = model.forward_coda(h, model.make_cache(), head_mode="last")
            if h.shape != (1, length, 8192) or raw.shape != h.shape or logits.shape != (1, 1, 248320):
                raise ValueError(f"Unexpected tensor shapes {h.shape}, {raw.shape}, {logits.shape}")
            if not all(bool(mx.all(mx.isfinite(x)).item()) for x in (h, raw, logits)):
                raise ValueError(f"Nonfinite values for L={length}")
            path = args.output / name
            with path.open("xb") as f:
                for tensor in (h, raw, logits):
                    f.write(bf16_bytes(tensor))
            print(f"{path}  bytes={path.stat().st_size}  top1={mx.argmax(logits).item()}")
        if args.continuation:
            from coordinator import load_qwen4_tokenizer
            text = Path(__file__).with_name("eight_prompts.txt").read_text(encoding="utf-8")
            tokenizer = load_qwen4_tokenizer(args.stage_dir)
            tokens = tokenizer.tokenize_segment(text, allow_special=False)[:356]
            h = mx.tile(model.embed_tokens(mx.array([tokens], dtype=mx.int32)), (1, 1, 4))
            if h.shape != (1, 356, 8192) or not mx.all(mx.isfinite(h)).item():
                raise ValueError("Invalid continuation embeddings")
            path = args.output / continuation
            with path.open("xb") as f:
                f.write(bf16_bytes(h))
                for length in (64, 256):
                    cache = model.make_cache()
                    model.forward_coda(h[:, :length], cache, head_mode="none")
                    for i in range(length, length + 100):
                        logits, raw, *_ = model.forward_coda(h[:, i:i+1], cache, head_mode="last")
                        if not all(mx.all(mx.isfinite(x)).item() for x in (raw, logits)):
                            raise ValueError(f"Nonfinite continuation output at token {i}")
                        f.write(int(mx.argmax(logits).item()).to_bytes(4, "little"))
                        f.write(bf16_bytes(raw))
            print(f"{path}  bytes={path.stat().st_size}  steps=200")
    finally:
        model.close()


if __name__ == "__main__":
    main()
