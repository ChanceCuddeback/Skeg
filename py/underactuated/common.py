"""Writes reference answers in the format that `tests/common/mod.rs` of skeg-lab-optimal reads.

    answers = Answers("lqr", __file__)
    answers["pendulum.gain"] = K        # numbers, vectors, or matrices (row by row)
    answers.save()

`save` writes crates/skeg-lab-optimal/tests/reference/<topic>.txt. With `--check` on the command line it
compares the file with the fresh answers instead.

    pip install drake==1.60.0 underactuated==2026.9.8 scipy
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class Answers(dict):
    def __init__(self, topic, script, crate="skeg-lab-optimal"):
        super().__init__()
        self.file = ROOT / "crates" / crate / "tests/reference" / f"{topic}.txt"
        self.script = Path(script).name

    def save(self, tolerance=1e-6):
        fresh = {k: np.asarray(v, dtype=float).reshape(-1) for k, v in self.items()}
        if "--check" in sys.argv:
            old = {}
            for line in self.file.read_text().splitlines():
                if line and not line.startswith("#"):
                    name, values = line.split(" = ")
                    old[name] = np.array(values.split(" "), dtype=float)
            assert old.keys() == fresh.keys(), old.keys() ^ fresh.keys()
            for name, values in fresh.items():
                worst = np.max(np.abs(values - old[name]) / (1 + np.abs(old[name])))
                assert worst < tolerance, f"{name} is off by {worst}"
            print(f"{self.file.name}: {len(fresh)} answers are the same")
            return
        lines = [f"# Written by py/underactuated/{self.script}. Do not edit."]
        for name, values in fresh.items():
            assert np.all(np.isfinite(values)), name
            lines.append(f"{name} = " + " ".join(f"{v:.15g}" for v in values))
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text("\n".join(lines) + "\n")
        print(f"wrote {self.file}")
