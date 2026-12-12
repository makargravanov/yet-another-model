"""Parity of paused and continuous CPU training with stochastic perturbation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT=Path(__file__).resolve().parents[1]


def exact(a,b):
    if torch.is_tensor(a):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(exact(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(exact(l,r) for l,r in zip(a,b))
    return a==b


class ExactRecovery(unittest.TestCase):
    def test_interruption_preserves_training_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data={}
            for fold,count in (("train",27),("val",9)):
                path=root/(fold+".jsonl")
                data[fold]=path
                with path.open("w") as file:
                    for i in range(count):
                        row=dict(id=f"{fold}/{i}",split=fold,
                            prompt=f"Implement solve(value). Add {i%13}.",
                            code=f"def solve(value):\n    return value+{i%13}\n")
                        print(json.dumps(row),file=file)
            flags=["architecture/train.py","--train",str(data["train"]),"--val",str(data["val"]),
                   "--model","stencil","--steps","9","--seed","17","--batch","8","--width","32",
                   "--val-every","3","--log-every","3","--threads","1","--symbols","4",
                   "--dropout",".13","--byte-rate",".18","--recover"]
            for name,extra in (("whole",()),("pause",("--pause-after","3")),("pause",())):
                subprocess.run([sys.executable,"-B",*flags,"--out",str(root/name),*extra],
                               cwd=ROOT,check=True,capture_output=True)
            a,b=[torch.load(root/p/"resume.pt",weights_only=True,map_location="cpu")
                 for p in ("whole","pause")]
            for k in ("model","optimizer","torch_rng","step","best"):
                self.assertTrue(exact(a[k],b[k]),k)
            self.assertEqual(a["counters"][:3],b["counters"][:3])
            rows=[json.loads(line) for line in (root/"pause"/"events.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in rows if r["event"]=="train"],[3,6,9])


if __name__=="__main__":
    unittest.main()
