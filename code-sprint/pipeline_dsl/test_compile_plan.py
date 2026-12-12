"""Verify lossless supported compilation and fail-closed output parsing."""
import unittest

from benchmark.generate import generate
from pipeline_dsl.compile_plan import decode, encode


class PipelineCompileTests(unittest.TestCase):
    def test_roundtrip(self):
        for rows in generate(train_per_family=16, held_per_group=4).values():
            for row in rows:
                self.assertEqual(row["code"], decode(encode(row["code"], row["family"])))

    def test_reject_nongrammatical(self):
        for text in ("list: sort; size", "list: sort, neg; result",
                     "integer: div 0, abs; result", "integer: abs, neg; size",
                     "list: sort, trim \n; result", "list: first 20, drop 2; result",
                     "list: sort, reverse; result; arbitrary"):
            self.assertEqual(decode(text), "", text)


if __name__ == "__main__":
    unittest.main()
