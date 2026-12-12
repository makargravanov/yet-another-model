import unittest

from linked_edits.wording import descriptions


class WordingTests(unittest.TestCase):
    def test_refer_by_name_instead_of_operator(self):
        src = "def solve(price, amount):\n    return amount > price\n"
        wording = descriptions(src)[(">",">=")]
        self.assertIn("price",wording[0])
        self.assertIn("include",wording[0])
        self.assertNotIn(">",wording[0])
        self.assertNotIn(">",wording[1])

    def test_same_binding_has_distinct_numbers(self):
        src = "def solve(items):\n    offset = 1\n    return offset+len(items)\n"
        d=descriptions(src)
        self.assertNotEqual(d[("1","2")],d[("1","3")])
        self.assertIn("offset",d[("1","2")][0])

    def test_no_anchor_for_undirected_constant(self):
        self.assertFalse(descriptions("def solve():\n    return 3\n"))


if __name__=="__main__":
    unittest.main()
