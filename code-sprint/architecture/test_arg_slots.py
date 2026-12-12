"""Reversible signature bindings use no target or tests."""
import unittest

from architecture.lex import Vocabulary, formals


class ArgumentSlots(unittest.TestCase):
    def setUp(self):
        self.vocab = Vocabulary.fit(["Implement solve a a 12 12"], symbols=2, arg_slots=4)

    def test_roundtrip(self):
        src = "Implement the Python function solve(a, unusual_name).\nReturn a subset of 12."
        code = "def solve(a, unusual_name):\n    return a[:12] + unusual_name\n"
        b = self.vocab.bindings(src)
        self.assertEqual(list(b), ["12", "a", "unusual_name"])
        self.assertEqual(b["unusual_name"],b["a"]+1)
        self.assertNotEqual(b["12"],b["a"])
        self.assertEqual(self.vocab.encode_source(src,b).count(b["a"]),1)
        self.assertEqual(self.vocab.encode(code,b).count(b["a"]),2)
        self.assertEqual(self.vocab.decode(self.vocab.encode_source(src,b),b),src)
        self.assertEqual(self.vocab.decode(self.vocab.encode(code,b),b),code)

    def test_invalid_or_nonliteral_formals_are_unbound(self):
        for prompt in ("Implement solve(x=1).", "Implement solve(for).", "Write solve(x,x).",
                       "Write solve(x: int).", "Define solve(solve).", "Find solve(a)."):
            self.assertEqual(formals(prompt),((),0))
        self.assertEqual(formals("Write solve(y, n) in Python.")[0],("y","n"))

    def test_control_reserves_matched_parameters_but_hides_arguments(self):
        v=Vocabulary(self.vocab.tokens,2,4,True)
        prompt="Implement solve(a). Keep 12."
        self.assertEqual(len(v.tokens),len(self.vocab.tokens))
        self.assertEqual(v.bindings(prompt),{"12":self.vocab.bindings(prompt)["12"]})
        self.assertEqual(v.encode_source(prompt,v.bindings(prompt)),v.encode(prompt,v.bindings(prompt)))

    def test_disabled_uses_existing_encoding(self):
        v=Vocabulary.fit(["Implement solve a a 12 12"],symbols=2)
        prompt="Implement solve(a). Return 12."
        b=v.bindings(prompt)
        self.assertNotIn("a",b)
        self.assertEqual(v.encode_source(prompt,b),v.encode(prompt,b))

if __name__=="__main__":
    unittest.main()
