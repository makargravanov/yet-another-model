import unittest

from architecture.hybrid import HybridVocabulary, join_pair, learn_merges


class Subwords(unittest.TestCase):
    def test_merge_and_rank(self):
        self.assertEqual(join_pair(tuple("aaaa"),("a","a")),("aa","aa"))
        self.assertEqual(learn_merges({"prefixA":8,"prefixB":12},set(),2),
                         learn_merges({"prefixB":12,"prefixA":8},set(),2))

    def test_roundtrip_slots_known_and_unknown(self):
        v=HybridVocabulary.fit(["Implement solve "+str(i)+" "+" ".join(
          ("prefix"+chr(65+i%26)+chr(65+j%26)) for j in range(26)) for i in range(100)],
          max_tokens=330,symbols=8,arg_slots=4)
        self.assertGreater(len(v.merges),0)
        prompt="Implement solve(foo). French été and prefixes: 123, 123."
        bind=v.bindings(prompt)
        for text,ids in [(prompt,v.encode_source(prompt,bind)),
                         ("def solve(foo): return 'prefixWHAT123\t🦊'\n",None)]:
            if ids is None:
                ids=v.encode(text,bind)
            self.assertEqual(v.decode(ids,bind),text)
        self.assertNotEqual(bind["123"],bind["foo"])


if __name__=="__main__":
    unittest.main()
