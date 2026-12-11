"""Exploratory control: give the word reader both current and delayed snapshots."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "memory_followup"))
from memory import MODES  # noqa: E402

MODES["hybrid"] = (0, 1, 2, 3)

if __name__ == "__main__":
    from run import main
    main()
