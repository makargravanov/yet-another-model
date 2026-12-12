"""Features visible to the deployed selector: public text and training code only."""
import ast
from collections import Counter
import math
import re

from natural_mix.retrieval import HEADER, STOP, WORD

PART = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")


def stem(term):
    """Small deterministic morphological normalizer, not a task ontology."""
    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"
    if len(term) > 3 and term.endswith("s") and not term.endswith(("ss", "us", "is")):
        return term[:-1]
    if len(term) > 5 and term.endswith("ing"):
        term = term[:-3]
        if term[-1] == term[-2]:
            term = term[:-1]
    return term


def weighted(pieces):
    counts = Counter()
    for name, coefficient in pieces:
        counts[name] += coefficient
    return {k:math.sqrt(v) for k,v in counts.items()}


class Prompt:
    def __init__(self, text):
        header = HEADER.match(text)
        if not header:
            raise ValueError("A public signature is required")
        signature = ast.parse(header[1], mode="eval").body
        if not isinstance(signature, ast.Call) or any(not isinstance(a, ast.Name) for a in signature.args):
            raise ValueError("Expected positional parameter names")
        self.args = tuple(a.id for a in signature.args)
        self.names = {stem(s.lower()) for arg in self.args for s in PART.findall(arg) if not s.isdigit()}
        words = WORD.findall(text[header.end():].lower())
        self.terms = tuple(stem(s) for s in words if s not in STOP)
        self.words = set(self.terms)
        self.bigrams = set(zip(self.terms, self.terms[1:]))
        self.numbers = {s for s in self.words if s.isdigit()}

    def features(self):
        def pieces():
            yield "arity:" + str(len(self.args)), 0.3
            for name in self.names:
                yield "param:" + name, 0.65
            for i, word in enumerate(self.terms):
                yield "word:" + word, 1.8 if i == 0 else 1.0
                spelling = "^" + word + "$"
                for j in range(len(word)):
                    yield "tri:" + spelling[j:j+3], 0.07
            for left, right in self.bigrams:
                yield "pair:" + left + ":" + right, 0.45
        return weighted(pieces())


class Code:
    """Remove local spellings. Preserve parameter positions, APIs, literals and AST edges."""
    def __init__(self, code):
        tree = ast.parse(code)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise ValueError("Expected one function")
        fn = tree.body[0]
        names = {arg.arg: "arg" + str(i) for i, arg in enumerate(fn.args.args)}
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.setdefault(node.id, "local")
        self.names = set()
        self.numbers = set()

        def name(node):
            if isinstance(node, ast.Name):
                if node.id not in names:
                    self.names.add(stem(node.id.lower()))
                return names.get(node.id, "api:" + node.id)
            if isinstance(node, ast.Attribute):
                self.names.add(stem(node.attr.lower()))
                return "method:" + node.attr
            if isinstance(node, ast.Constant):
                if type(node.value) is int:
                    self.numbers.add(str(node.value))
                value = repr(node.value)
                return "lit:" + (value if len(value) <= 16 else type(node.value).__name__)
            return type(node).__name__

        def pieces(parent, field, node):
            if isinstance(node, ast.expr_context):
                return
            word = name(node)
            yield "node:" + word, 1.0
            yield f"path:{parent}/{field}/{word}", 0.7
            for attr, value in ast.iter_fields(node):
                if isinstance(value, ast.AST):
                    yield from pieces(word, attr, value)
                elif isinstance(value, list):
                    for child in value:
                        if isinstance(child, ast.AST):
                            yield from pieces(word, attr, child)

        self.features = weighted(pair for node in fn.body for pair in pieces("fn", "body", node))
        self.length = len(list(ast.walk(fn)))


def coverage(a, b):
    return len(a & b) / max(1, len(a))


def dice(a, b):
    return 2*len(a & b) / max(1, len(a) + len(b))


def order_similarity(a, b):
    """Ordered subsequence overlap of content tokens."""
    previous = [0] * (len(b)+1)
    for x in a:
        current = [0]
        for j,y in enumerate(b):
            current.append(previous[j]+1 if x == y else max(previous[j+1], current[-1]))
        previous = current
    return 2 * previous[-1] / max(1, len(a)+len(b))


FEATURES = ("word", "char", "word_coverage", "candidate_coverage", "dice", "bigram",
            "ordered", "first", "verb_in_candidate", "length_ratio", "name_exact",
            "name_overlap", "param_tokens", "query_number_overlap", "number_conflict",
            "code_number_overlap", "code_name_overlap", "code_length")


def lexical(query, source, code, neighbor):
    q, s = query, source
    starts = q.terms[:1]
    length = max(1, len(q.terms), len(s.terms))
    return [
        neighbor["word"], neighbor["char"],
        coverage(q.words, s.words), coverage(s.words, q.words), dice(q.words, s.words),
        dice(q.bigrams, s.bigrams), order_similarity(q.terms[:64], s.terms[:64]),
        float(starts == s.terms[:1]), float(bool(starts and starts[0] in s.words)),
        min(len(q.terms), len(s.terms)) / length, float(q.args == s.args),
        dice(q.names, s.names), coverage(q.names, s.words),
        dice(q.numbers, s.numbers), float(bool(q.numbers ^ s.numbers)),
        coverage(q.numbers, code.numbers), coverage(code.names, q.words),
        math.log1p(code.length),
    ]

