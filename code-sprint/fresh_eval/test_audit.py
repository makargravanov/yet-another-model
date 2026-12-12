"""Source-only fixture checks plus optional offline overlap integration."""
import hashlib
import json
import unittest

from benchmark.guard import prepare
from benchmark.natural_exclude import ROOT, body_hash, prompt_hash
from .seal import FROZEN, audit, prompts_only, rows, serialize, verified_artifacts


class AuditTests(unittest.TestCase):
    def test_artifacts_match_committed_hashes(self):
        facts = json.loads(FROZEN.read_text())
        tasks = rows()
        prompts = prompts_only(tasks)
        self.assertTrue(all(set(r) == {"id", "entry_point", "prompt"} for r in prompts))
        self.assertEqual([x["id"] for x in tasks], [x["id"] for x in prompts])
        for name, items in (("tasks.jsonl", tasks), ("prompts.jsonl", prompts)):
            self.assertEqual(hashlib.sha256(serialize(items)).hexdigest(), facts["sha256"][name])
        summary = audit([json.loads(line) for line in serialize(tasks).splitlines()], (set(), set()))
        for key in ("n", "groups", "cases", "families", "pair_disagreements"):
            self.assertEqual(summary[key], facts[key])

    def test_duplicate_sources_are_blocked(self):
        task = rows()[0]
        text = prompt_hash(task["prompt"])
        body = body_hash(prepare(task["code"]))
        for prior in (({text}, set()), (set(), {body})):
            with self.assertRaisesRegex(ValueError, "Prior overlap"):
                audit([task], prior)

    def test_roles_and_answer_integrity(self):
        tasks = rows()
        with self.assertRaisesRegex(ValueError, "role"):
            audit([dict(tasks[0], split="train")], (set(), set()))
        tasks[0]["cases"][0]["expected"] = "not the declared output"
        with self.assertRaisesRegex(ValueError, "Failed guarded reference"):
            audit(tasks, (set(), set()))

    @unittest.skipUnless((ROOT / "benchmark/cache/oci_extended/checked.jsonl").exists(),
                         "No local frozen reference caches")
    def test_replay_and_reference_exclusion(self):
        facts, _ = verified_artifacts()
        self.assertEqual(facts, json.loads(FROZEN.read_text()))


if __name__ == "__main__":
    unittest.main()
