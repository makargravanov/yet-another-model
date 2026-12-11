import unittest
from mixed_data import ALPHABET, _NAMES
from memory_stress import NEW, records


class StressDesignTest(unittest.TestCase):
    def test_new_names_have_known_characters_but_are_new_words(self):
        self.assertTrue(set(NEW).isdisjoint(_NAMES))
        self.assertTrue(set("".join(NEW)) <= set(ALPHABET))

    def test_swaps_keep_queries_and_change_both_answers(self):
        for label in ("control", "unseen_names", "filler_two", "filler_four"):
            rows = list(records(label))
            self.assertEqual(len(rows), 512)
            for i in range(0, len(rows), 4):
                first, second, swap_first, swap_second = rows[i:i+4]
                self.assertEqual([x[1] for x in rows[i:i+4]], [first[1], second[1], second[1], first[1]])
                self.assertNotEqual(first[1], second[1])
                for a, b in ((first, swap_first), (second, swap_second)):
                    self.assertEqual(a[0].split("Что")[1], b[0].split("Что")[1])
                    self.assertNotEqual(a[0], b[0])
                    self.assertTrue(set(a[0] + b[0]) <= set(ALPHABET))


if __name__ == "__main__":
    unittest.main()
