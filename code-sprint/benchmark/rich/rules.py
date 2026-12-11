"""Tiny integer/list building blocks: English phrases, source and separate oracles."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Rule:
    text: str
    python: str
    oracle: Callable

    def instance(self, k):
        return Term(self.text.format(k), self.python.format(k), self.oracle, k)


@dataclass(frozen=True)
class Term:
    text: str
    python: str
    oracle: Callable
    k: int

    def __call__(self, value):
        return self.oracle(value, self.k)


PAIR_CHECKS = (
    Rule("x exceeds y by more than {}", "x - y > {}", lambda p, k: p[0] > p[1] + k),
    Rule("y exceeds x by at least {}", "y - x >= {}", lambda p, k: p[1] >= p[0] + k),
    Rule("the distance between x and y is at most {}", "abs(x - y) <= {}",
         lambda p, k: abs(p[1]-p[0]) <= k),
    Rule("the sum of x and y is below {}", "x + y < {}", lambda p, k: sum(p) < k),
    Rule("the product of x and y is at least {}", "x * y >= {}", lambda p, k: p[0]*p[1] >= k),
    Rule("x is divisible by {}", "x % {} == 0", lambda p, k: not p[0] % k),
    Rule("y is not divisible by {}", "y % {} != 0", lambda p, k: bool(p[1] % k)),
    Rule("the magnitude of x exceeds {}", "abs(x) > {}", lambda p, k: not -k <= p[0] <= k),
    Rule("y is less than minus {}", "y < -{}", lambda p, k: -p[1] > k),
    Rule("the smaller input is below {}", "min(x, y) < {}", lambda p, k: any(v < k for v in p)),
    Rule("the larger input is above {}", "max(x, y) > {}", lambda p, k: any(v > k for v in p)),
)
PAIR_VALUES = (
    Rule("x plus {}", "x + {}", lambda p, k: p[0]+k),
    Rule("y minus {}", "y - {}", lambda p, k: p[1]-k),
    Rule("{} minus x", "{} - x", lambda p, k: k-p[0]),
    Rule("y multiplied by {}", "y * {}", lambda p, k: k*p[1]),
    Rule("x floor divided by {}", "x // {}", lambda p, k: divmod(p[0], k)[0]),
    Rule("y modulo {}", "y % {}", lambda p, k: divmod(p[1], k)[1]),
    Rule("the sum of {} and the magnitude of y", "abs(y) + {}", lambda p, k: abs(p[1])+k),
    Rule("the distance from x to {}", "abs(x - {})", lambda p, k: abs(k-p[0])),
    Rule("the sum of the inputs", "x + y", lambda p, k: sum(p)),
    Rule("x minus y", "x - y", lambda p, k: p[0]-p[1]),
    Rule("the larger input", "max(x, y)", lambda p, k: max(p)),
    Rule("the smaller input", "min(x, y)", lambda p, k: min(p)),
)

ITEM_CHECKS = (
    Rule("v exceeds {}", "v > {}", lambda v, k: k < v),
    Rule("v is at most {}", "v <= {}", lambda v, k: k >= v),
    Rule("v is below minus {}", "v < -{}", lambda v, k: -v > k),
    Rule("v is at least minus {}", "v >= -{}", lambda v, k: -v <= k),
    Rule("the magnitude of v exceeds {}", "abs(v) > {}", lambda v, k: not -k <= v <= k),
    Rule("the magnitude of v is at most {}", "abs(v) <= {}", lambda v, k: -k <= v <= k),
    Rule("v is divisible by {}", "v % {} == 0", lambda v, k: not v % k),
    Rule("v is not divisible by {}", "v % {} != 0", lambda v, k: bool(v % k)),
    Rule("v modulo {} equals 1", "v % {} == 1", lambda v, k: divmod(v, k)[1] == 1),
    Rule("v is odd and above {}", "v % 2 == 1 and v > {}", lambda v, k: bool(v % 2) and v > k),
    Rule("v floor divided by {} equals 1", "v // {} == 1", lambda v, k: k <= v < 2*k),
    Rule("v is nonnegative and below {}", "0 <= v < {}", lambda v, k: v in range(k)),
)
ITEM_VALUES = (
    Rule("v plus {}", "v + {}", lambda v, k: v+k),
    Rule("v minus {}", "v - {}", lambda v, k: v-k),
    Rule("{} minus v", "{} - v", lambda v, k: k-v),
    Rule("v times {}", "v * {}", lambda v, k: k*v),
    Rule("v floor divided by {}", "v // {}", lambda v, k: divmod(v, k)[0]),
    Rule("v modulo {}", "v % {}", lambda v, k: divmod(v, k)[1]),
    Rule("the sum of {} and the magnitude of v", "abs(v) + {}", lambda v, k: abs(v)+k),
    Rule("the distance from v to {}", "abs(v - {})", lambda v, k: abs(k-v)),
    Rule("the sum of {} and the square of v", "v * v + {}", lambda v, k: v**2+k),
    Rule("the smaller of v and {}", "min(v, {})", lambda v, k: min((v, k))),
    Rule("the larger of v and {}", "max(v, {})", lambda v, k: max((v, k))),
    Rule("the square of v", "v * v", lambda v, k: v**2),
    Rule("v", "v", lambda v, k: v),
)
