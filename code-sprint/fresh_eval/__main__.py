"""Reproduce the fixed, offline held-out task files."""
import json

from .seal import freeze

if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2, sort_keys=True))
