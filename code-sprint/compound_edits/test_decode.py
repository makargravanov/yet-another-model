import unittest

from compound_edits.decode import decode


class CompoundActions(unittest.TestCase):
    def test_patch_offsets_use_original_source_and_order_is_irrelevant(self):
        src="def solve(x):\n    return x >= 2 and x != 3\n\n# Make two changes."
        a="PATCH >= TO >\nPATCH 3 TO 4\n"
        b="PATCH 3 TO 4\nPATCH >= TO >\n"
        self.assertIn("x > 2 and x != 4",decode(src,a))
        self.assertEqual(decode(src,a),decode(src,b))
        self.assertFalse(decode(src,"PATCH >= TO >\n"))
        self.assertFalse(decode(src,"PATCH 2 TO 3\nPATCH 2 TO 4\n"))

if __name__=="__main__":
    unittest.main()
