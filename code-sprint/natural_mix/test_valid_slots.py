import unittest

from architecture.lex import Vocabulary
from natural_mix.valid_slots import ValidSlots


class PerInputSlotMask(unittest.TestCase):
    def test_only_undefined_local_ids_are_masked(self):
        vocab=Vocabulary.fit(["Implement solve 1 1 2 2"],symbols=3,arg_slots=2)
        text="Implement solve(foo). Return 10."
        mask=ValidSlots.make_mask(vocab,[{"prompt":text},{"prompt":"No assignments."}])
        first=len(vocab.tokens)-5
        self.assertFalse(mask[:,:,:first].any())
        self.assertEqual(int(mask[0].sum()),3)
        self.assertEqual(int(mask[1].sum()),5)
        for token in vocab.bindings(text).values():
            self.assertFalse(mask[0,0,token])


if __name__=="__main__":
    unittest.main()
