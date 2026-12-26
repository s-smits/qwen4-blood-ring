import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import pack_affine24 as packer


ROOT = "language_model.model.layers.21.mlp.switch_mlp."
SC = [0x3a80, 0x3e7f, 0xba80, 0xbe7f, 0x3c15, 0x3c15, 0xbc15, 0xbc15]
BI = [0x3400, 0xc3ff, 0xc3ff, 0x3400, 0x37a9, 0xb7a9, 0x37a9, 0xb7a9]


def fixture(path, bad=None, tail=2):
    hdr = {"__metadata__": {"note": "synthetic"}}
    payload = bytearray()

    def add(key, dtype, shape, raw):
        start = len(payload)
        payload.extend(raw)
        hdr[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(payload)])

    for proj in ["down_proj", "up_proj", "gate_proj"]:
        prefix = ROOT + proj
        add(prefix + ".weight", "U32", [2, 2, 16], bytes(range(256)))
        for kind, words in [("scales", SC), ("biases", BI)]:
            data = words.copy()
            if bad and proj == "up_proj" and bad[0] == kind:
                data[-1] = bad[1]
            add(prefix + "." + kind, "BF16", [2, 2, 2], struct.pack("<8H", *data))
    add("other.scales", "BF16", [tail], bytes.fromhex("ff7f0080")[:2 * tail])
    header = json.dumps(hdr).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def load(path):
    with path.open("rb") as f:
        meta, hdr, base = packer.read_header(f)
    raw = path.read_bytes()[base:]
    return meta, {k: (v["dtype"], v["shape"], raw[slice(*v["data_offsets"])]) for k, v in hdr.items()}


class TestPacking(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "rank3_weights.safetensors"
        self.dst = self.src.parent / "packed" / self.src.name

    @patch.object(packer, "BLOCK", 3)
    def test_exact_planes_and_unchanged_tensors(self):
        fixture(self.src)
        before = self.src.read_bytes()
        self.assertEqual(packer.convert(self.src, self.dst), (3, 3, 24))
        self.assertEqual(self.src.read_bytes(), before)
        meta, original = load(self.src)
        packed_meta, actual = load(self.dst)
        self.assertEqual(packed_meta, meta)
        # Independently calculated golden words, including both sign bits.
        golden = struct.pack("<8H", 0, 0x7fff, 0xfc00, 0x83ff, 0x0d95, 0x4d95, 0x8d95, 0xcd95)
        for proj in ["down_proj", "gate_proj", "up_proj"]:
            key = ROOT + proj
            del original[key + ".scales"], original[key + ".biases"]
            original[key + ".affine24"] = ("U8", [2, 2, 2, 3], golden + b"\x00\xff\xff\x00" + b"\xa9"*4)
        self.assertEqual(actual, original)
        with self.assertRaises(FileExistsError):
            packer.convert(self.src, self.dst)
        self.assertEqual(load(self.dst)[1], original)

    @patch.object(packer, "BLOCK", 3)
    def test_late_outlier_keeps_whole_projection(self):
        for field, value in [("scales", 0xba7f), ("scales", 0x3e80), ("biases", 0x33ff), ("biases", 0xc400)]:
            fixture(self.src, (field, value))
            dst = self.dst.with_name(str(value))
            self.assertEqual(packer.convert(self.src, dst), (2, 3, 16))
            raw, actual = load(self.src)[1], load(dst)[1]
            for kind in ["scales", "biases", "weight"]:
                key = ROOT + "up_proj." + kind
                self.assertEqual(actual[key], raw[key])

    def test_all_encodings(self):
        # All 1024 scale offsets, all 4096 bias offsets and sign combinations.
        x = np.arange(16384, dtype="<u2")
        self.assertIsNotNone(packer.pack((x % 1024 + 0x3a80) | ((x & 4096) << 3),
                                         (x % 4096 + 0x3400) | ((x & 8192) << 2)))

    def test_invalid_input_never_published(self):
        fixture(self.src)
        raw = self.src.read_bytes()
        for bad in [raw[:-1], raw + b"X", raw.replace(b'"BF16"', b'"F32 "'),
                    raw.replace(b".scales", b".absent"), raw.replace(b".scales", b".biases"),
                    raw.replace(b"[0, 256]", b"[1, 257]"), raw.replace(b"[2, 2, 16]", b"[2, 4,  8]")]:
            self.assertNotEqual(bad, raw)
            self.src.write_bytes(bad)
            with self.assertRaises(ValueError):
                packer.convert(self.src, self.dst)
            self.assertFalse(self.dst.exists())

    def test_unaligned_planes_never_published(self):
        fixture(self.src, tail=1)
        with self.assertRaisesRegex(ValueError, "unaligned"):
            packer.convert(self.src, self.dst)
        self.assertFalse(self.dst.exists())

    def test_publication_race(self):
        fixture(self.src)
        link = os.link

        def competing_writer(tmp, dst):
            dst.write_bytes(b"already here")
            link(tmp, dst)

        with patch.object(packer.os, "link", competing_writer), self.assertRaises(FileExistsError):
            packer.convert(self.src, self.dst)
        self.assertEqual(self.dst.read_bytes(), b"already here")
        self.assertEqual(list(self.dst.parent.iterdir()), [self.dst])


if __name__ == "__main__":
    unittest.main()
