"""Two independent value paths. Teachers supply only the final output characters."""

import adaptive  # noqa: F401 - register the shared v13 and v14 modules

# isort: split
from mixed import NAMES, split


def chain(rng, hops, part, ask=None):
    if not 0 <= hops <= 3:
        raise ValueError(hops)
    while True:
        names = rng.sample(NAMES, 2 * (hops + 1))
        digits = rng.sample("0123456789", 2)
        paths = [names[:2]]
        facts = "".join(f"{n} = {v}\n" for n, v in zip(paths[0], digits))
        if split(facts) != part:
            continue
        for i in range(hops):
            latest = names[2 * i + 2 : 2 * i + 4]
            lines = [f"{n} = {v}\n" for n, v in zip(latest, paths[-1])]
            rng.shuffle(lines)
            facts += "".join(lines)
            paths.append(latest)
        selected = paths[hops if ask is None else ask]
        return [(facts, f"print({n})\n", d + "\n") for n, d in zip(selected, digits)]


def chains(rng, n, part, hops=None, ask=None):
    groups = {}
    while len(groups) < n:
        group = chain(rng, rng.choice((1, 2)) if hops is None else hops, part, ask)
        groups[group[0][0]] = group
    return list(groups.values())


def eval_sets(n=128):
    import random

    from benchmark import tests
    from compositions import suite

    reg = tests()
    sets = {
        k: reg[k]
        for k in (
            "spaces_1",
            "spaces_4",
            "spaces_8",
            "code_3",
            "copy_and_reassign",
            "story_3",
            "write_known",
        )
    }
    sets["write_novel"] = [[row] for group in suite() for row in group]
    # The *same* 128 held-out programs at each depth. Only the requested name changes.
    for ask in range(4):
        sets[f"ask_{ask}"] = chains(random.Random(1976), n, "test", 3, ask)
    for length in (1, 2):
        sets[f"chain_{length}"] = chains(random.Random(12418 + length), n, "test", length)
    return sets
