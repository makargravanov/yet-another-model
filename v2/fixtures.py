"""Synthetic Python tasks, LibCST edits and test execution."""

import ast
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import random

import libcst as cst

from controller import FILE, FUNCTION, LEFT, RIGHT


FILES = ("ledger.py", "shipping.py", "scores.py", "billing.py")
FUNCTIONS = ("adjust", "combine", "settle")
FAMILIES = ("difference", "extremum", "reduction")
MODES = ("standard", "alternate")
OPERATIONS = ("<left> - <right>", "<right> - <left>", "min(<left>, <right>)",
              "max(<left>, <right>)", "<left> + <right>", "<left> * <right>")
NUMERIC = (lambda a, b: a - b, lambda a, b: b - a, min, max, lambda a, b: a + b, lambda a, b: a * b)
TRAIN_NAMES = ("total", "cost", "units", "score", "value", "base", "weight", "rate", "amount", "size")
VALIDATION_NAMES = ("parcel_mass", "sensor_readout", "euros_net", "lake_depth", "credit_limit", "tax_delta",
                    "kilowatt_hours", "pixel_width", "flight_delay", "order_subtotal")
HELDOUT_NAMES = ("gross_invoice", "rpm_limit", "water_level", "batch_weight", "sea_temp", "sales_tax",
                 "launch_delay", "render_width", "power_draw", "startup_cost")
PUBLIC = ((2, 7), (-5, 3), (9, -4), (0, 3))
HIDDEN = ((-4, -9), (3, 5), (11, 0), (1, -6), (19, 13))
PROMPTS = (
    "Repair {symbol} in {file}. Contract: {family}. Mode: {mode}. Offset: {offset}.",
    "In {file}, fix {symbol} for the {mode} {family} contract with offset {offset}.",
    "Fix {file}. Function to change: {symbol}. Offset: {offset}. Contract: {family}. Mode: {mode}.",
    "For {file}, update the implementation of {symbol}. Apply a {family} in {mode} mode. Add {offset} to the result.",
)
CLAUSES = (
    ("Repair {symbol} in {file}.", "In {file}, repair {symbol}.", "Fix {symbol} in {file}.",
     "Target file: {file}. Target function: {symbol}."),
    ("Contract: {family}.", "Use the {family} contract."),
    ("Mode: {mode}.", "Use {mode} mode."),
    ("Offset: {offset}.", "Use offset {offset}.", "Add {offset} after the calculation."),
)
REVIEWS = (("Keep the current mode.", "Switch to the other mode."),
           ("Stay in this mode.", "Use the opposite mode."))


class Action(IntEnum):
    READ = 0
    TEST = 1
    PATCH = 2
    FINISH = 3
    REPORT = 4


class Event(IntEnum):
    TASK = 0
    SOURCE = 1
    TEST = 2
    PATCH = 3
    REVIEW = 4
    MESSAGE = 5


@dataclass(frozen=True)
class Task:
    file: int
    slot: int
    family: int
    mode: int
    offset: int
    named_result: bool
    report: bool
    switch: bool
    prompt: str
    review_variant: int
    layout: tuple
    parameters: tuple
    original_ops: tuple

    @property
    def instruction(self):
        text = self.prompt.format(
            file=FILES[self.file], symbol=self.layout[self.file][self.slot],
            family=FAMILIES[self.family], mode=MODES[self.mode], offset=self.offset,
        )
        style = "Use a named local result." if self.named_result else "Return the expression directly."
        report = "Report the change." if self.report else "Finish silently."
        return f"{text} {style} {report} Leave other functions unchanged."

    @property
    def review(self):
        return REVIEWS[self.review_variant][self.switch]

    def operator(self, reviewed):
        return self.family * 2 + (self.mode ^ (reviewed and self.switch))

    def expected_value(self, a, b, reviewed):
        return NUMERIC[self.operator(reviewed)](a, b) + self.offset

    def test_cases(self, hidden=False):
        return HIDDEN if hidden else PUBLIC

    def parameter_text(self, file, slot, a, b):
        return f"{a}, {b}"

    def is_named_body(self, body):
        if len(body) != 2 or not isinstance(body[0], ast.Assign) or not isinstance(body[1], ast.Return):
            return False
        name = body[0].targets[0]
        return isinstance(body[1].value, ast.Name) and body[1].value.id == name.id

    def patch_target(self, reviewed):
        expression = OPERATIONS[self.operator(reviewed)]
        if self.offset:
            expression = f"({expression}) + {self.offset}"
        if self.named_result:
            return f"result_<left> = {expression}\nreturn result_<left>"
        return f"return {expression}"


def generate(seed, split="familiar"):
    rng = random.Random(seed)
    names = (
        VALIDATION_NAMES if split == "validation_names"
        else HELDOUT_NAMES if split in ("names", "heldout", "paraphrase")
        else TRAIN_NAMES
    )
    layout = tuple(tuple(rng.sample(FUNCTIONS, len(FUNCTIONS))) for _ in FILES)
    parameters = tuple(tuple(tuple(rng.sample(names, 2)) for _ in FUNCTIONS) for _ in FILES)
    original_ops = tuple(tuple(rng.randrange(len(OPERATIONS)) for _ in FUNCTIONS) for _ in FILES)
    prompt = PROMPTS[rng.randrange(2)]
    if split in ("heldout", "paraphrase"):
        prompt = PROMPTS[2 if split == "heldout" else 3]
    if split == "augmented" and seed % 4 != 0:
        wording = random.Random(seed + 8_000_000)
        parts = [wording.choice(choices) for choices in CLAUSES]
        wording.shuffle(parts)
        prompt = " ".join(parts)
    return Task(
        rng.randrange(len(FILES)), rng.randrange(len(FUNCTIONS)), rng.randrange(len(FAMILIES)),
        rng.randrange(2), rng.choice((0, 0, 0, 1, 2, 3, 5, 7)), bool(rng.randrange(2)),
        bool(rng.randrange(2)), bool(rng.randrange(2)), prompt, rng.randrange(len(REVIEWS)),
        layout, parameters, original_ops,
    )


def original_source(task, file):
    blocks = []
    for slot, function in enumerate(task.layout[file]):
        a, b = task.parameters[file][slot]
        expression = "<left>" if (file, slot) == (task.file, task.slot) else OPERATIONS[task.original_ops[file][slot]]
        expression = expression.replace("<left>", a).replace("<right>", b)
        parameters = task.parameter_text(file, slot, a, b)
        blocks.append(f"def {function}({parameters}):\n    # Contract implementation.\n    return {expression}")
    return "\n\n".join(blocks) + "\n"


def functions(module):
    return [statement for statement in module.body if isinstance(statement, cst.FunctionDef)]


def validate_body(text, parameters):
    """Accept the arithmetic subset used by this test fixture before execution."""
    body = ast.parse(text).body
    names = set(parameters)

    def expression(node):
        if isinstance(node, ast.Name):
            return node.id in names
        if isinstance(node, ast.Constant):
            return type(node.value) is int and abs(node.value) <= 100
        if isinstance(node, ast.BinOp):
            return isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)) and expression(node.left) and expression(node.right)
        if isinstance(node, ast.Call):
            return (
                isinstance(node.func, ast.Name) and node.func.id in {"min", "max"}
                and not node.keywords and len(node.args) == 2 and all(map(expression, node.args))
            )
        return False

    # Accept an optional local assignment followed by a return.
    if len(body) == 2:
        assignment = body.pop(0)
        if (
            not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1
            or not isinstance(assignment.targets[0], ast.Name) or not expression(assignment.value)
        ):
            raise ValueError("Expected one local assignment")
        name = assignment.targets[0].id
        if name in names | {"min", "max"}:
            raise ValueError("The new local name must be fresh")
        names.add(name)
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not expression(body[0].value):
        raise ValueError("Expected an arithmetic return expression")


class Repository:
    def __init__(self, task, directory):
        self.task = task
        self.directory = Path(directory)
        self.originals = tuple(original_source(task, file) for file in range(len(FILES)))
        for file, code in enumerate(self.originals):
            self.path(file).write_text(code, encoding="utf-8")
        self.sources = {}

    def path(self, file):
        return self.directory / FILES[file]

    def read(self, file):
        source = self.path(file).read_text(encoding="utf-8")
        self.sources[file] = source
        return source

    def references(self, file, slot):
        if file not in self.sources:
            raise ValueError("Read the file before editing")
        function = functions(cst.parse_module(self.sources[file]))[slot]
        a, b = (parameter.name.value for parameter in function.params.params)
        return {LEFT: a, RIGHT: b, FUNCTION: function.name.value, FILE: FILES[file]}

    def patch(self, file, slot, text):
        refs = self.references(file, slot)
        validate_body(text, (refs[LEFT], refs[RIGHT]))
        self.replace_body(file, slot, cst.parse_module(text + "\n").body)

    def replace_body(self, file, slot, replacement):
        source = self.sources[file]
        module = cst.parse_module(source)
        function = functions(module)[slot]
        old_body = function.body.body
        # The leading comment on the old return belongs to the function body.
        first = replacement[0].with_changes(leading_lines=old_body[0].leading_lines)
        new_function = function.with_changes(body=function.body.with_changes(body=(first, *replacement[1:])))
        patched = module.with_changes(body=tuple(new_function if node is function else node for node in module.body)).code
        if self.path(file).read_text(encoding="utf-8") != source:
            raise ValueError("Source changed since reading")
        self.path(file).write_text(patched, encoding="utf-8")
        self.sources[file] = patched

    def check(self, reviewed, hidden=False, *, diagnostics=False):
        passed = total = 0
        failure = None
        for file, filename in enumerate(FILES):
            if not hidden and file != self.task.file:
                continue
            code = self.path(file).read_text(encoding="utf-8")
            environment = {"__builtins__": {
                "min": min, "max": max, "list": list, "int": int,
                "abs": abs, "len": len, "range": range,
            }}
            exec(compile(code, filename, "exec"), environment)
            for slot, name in enumerate(self.task.layout[file]):
                is_target = (file, slot) == (self.task.file, self.task.slot)
                if not hidden and not is_target:
                    continue
                cases = self.task.test_cases(hidden) if is_target else (HIDDEN if hidden else PUBLIC)
                original_op = self.task.original_ops[file][slot]
                for a, b in cases:
                    expected = (
                        self.task.expected_value(a, b, reviewed)
                        if is_target else NUMERIC[original_op](a, b)
                    )
                    actual = environment[name](a, b)
                    passed += actual == expected
                    if diagnostics and is_target and failure is None and actual != expected:
                        failure = f" Input left={a!r}, right={b!r}. Expected {expected!r}. Actual {actual!r}."
                    total += 1
        report = f"Tests {'passed' if passed == total else 'failed'}. {passed} of {total} cases passed."
        return passed == total, report + (failure or "")

    def preserves_other_functions(self):
        for file, original in enumerate(self.originals):
            before = functions(cst.parse_module(original))
            after = functions(cst.parse_module(self.path(file).read_text(encoding="utf-8")))
            if any(not a.deep_equals(b) for slot, (a, b) in enumerate(zip(before, after, strict=True))
                   if (file, slot) != (self.task.file, self.task.slot)):
                return False
        return True

    def uses_named_result(self):
        code = self.path(self.task.file).read_text(encoding="utf-8")
        func = ast.parse(code).body[self.task.slot]
        return self.task.is_named_body(func.body)
