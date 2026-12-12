"""Prespecified independent reruns. Never replace the original seed-17 checkpoint."""
from .index import CACHE, HERE, digest
from . import train, dev, score


def main():
    if digest(HERE / "PLAN.md") != "088921d4c711c2b12ecc258c7f37c6882b514f3c2cca660d862d22be564857d8":
        raise ValueError("Original plan changed")
    for seed in (83, 137):
        folder = CACHE / f"seed-{seed}"
        train.main(seed, folder)
        dev.main(seed, folder)
        score.main(folder)


if __name__ == "__main__":
    main()
