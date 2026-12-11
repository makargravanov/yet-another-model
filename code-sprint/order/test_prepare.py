from collections import Counter
import random
import unittest
from order.prepare import format_task


class OrderTests(unittest.TestCase):
    def test_reverse_changes_only_addresses(self):
        row={"id":"example","family":"integer","code":"def solve(x):\n    x = x + 3\n    x = x * 2\n    return x","prompt":"original"}
        a=format_task(row,"ordered",random.Random(5))
        b=format_task(row,"reverse",random.Random(5))
        self.assertNotEqual(a["prompt"],b["prompt"])
        self.assertEqual(Counter(a["prompt"].split()),Counter(b["prompt"].split()))
        self.assertEqual(a["code"],b["code"])


if __name__=="__main__":
    unittest.main()
