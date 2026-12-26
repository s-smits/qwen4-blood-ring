"""Offline checks for the eight-request HTTP benchmark."""
import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from unittest.mock import patch

import bench_qwen4 as bench


class EightRequests(unittest.TestCase):
    def measure(self, standard=False, tokens=60, fixed=False, done=True):
        calls = Counter()

        def stream(req, timeout):
            body = json.loads(req.data)
            self.assertEqual(body.get("ignore_eos", False), fixed)
            self.assertEqual(body["stream_options"], {"include_usage": True})
            prompt = body["messages"][0]["content"]
            calls[prompt] += 1
            # One request changes once, then repeats the changed reply.
            changed = prompt.startswith("Request #0:") and calls[prompt] > 1
            delta = {"content": "answer", "reasoning_content": "B" if changed else "A"}
            packet = {"choices": [{"delta": delta}], "usage": {"completion_tokens": tokens}}
            data = "data: " + json.dumps(packet) + "\n\n"
            return io.BytesIO((data + ("data: [DONE]\n" if done else "")).encode())

        with patch.object(bench.urllib.request, "urlopen", stream), \
                patch.object(bench.time, "perf_counter", side_effect=range(0, 160, 8)), \
                redirect_stdout(io.StringIO()) as log:
            rc = bench.cmd_eight("http://localhost", min_tps=60, ignore_eos=fixed, standard_prompts=standard)
        self.assertEqual(sorted(calls.values()), [10] * 8 if standard else [2] * 40)
        return rc, log.getvalue()

    def test_standard_compares_each_repeat_to_first(self):
        rc, output = self.measure(standard=True)
        self.assertEqual(rc, 0)
        self.assertIn("identical_replies=63/72", output)
        self.assertIn("waves=10/10 pooled_pass=True", output)

    def test_varied_uses_actual_completion_counts(self):
        rc, output = self.measure(tokens=59)
        self.assertEqual(rc, 1)
        self.assertIn("identical_replies=40/40", output)
        self.assertIn("requests=80 tokens=4720 wall=80.0000s", output)

    def test_fixed_requires_full_usage(self):
        with self.assertRaises(ValueError):
            self.measure(standard=True, fixed=True, tokens=63)

    def test_incomplete_stream(self):
        with self.assertRaisesRegex(RuntimeError, "without"):
            self.measure(done=False)


if __name__ == "__main__":
    unittest.main()
