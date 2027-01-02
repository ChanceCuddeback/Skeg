"""What the code of Unitree says that its motors do, for `skeg_body::Motor`.

    git clone https://github.com/unitreerobotics/unitree_rl_lab && git -C unitree_rl_lab checkout 4960b84732b0c2ec593dccbfe963fda1bcd7b1e3
    pip install numpy
    python py/motor_reference.py unitree_rl_lab

It runs `_clip_effort` of their class `UnitreeActuator` itself, with NumPy in place of PyTorch, for all motors in that file. Then it compares the numbers of these motors with those in
`examples/ua-legs/src/motors.rs`, and writes `crates/skeg-body/tests/reference/motor.txt`: how hard the motor pushes and brakes, up to which speed, the speed where nothing is left, what somebody asks for, the
speed, and what it does.
"""
import ast
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILE = "source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py"

tree = ast.parse((Path(sys.argv[1]) / FILE).read_text())
classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
# Only the two functions with the curve, so that nothing else of their code has to run.
wanted = [node for node in classes["UnitreeActuator"].body if isinstance(node, ast.FunctionDef) and node.name in ("_clip_effort", "_compute_effort_limit")]
for function in wanted:
    function.returns = None
    for argument in function.args.args:
        argument.annotation = None


class Tensor(np.ndarray):
    """As much of PyTorch as they need."""

    def clip(self, min=None, max=None):
        return np.clip(self, min, max)

    def abs(self):
        return np.abs(self)


torch = SimpleNamespace(where=np.where, clip=np.clip)
code = {"torch": torch}
exec(compile(ast.Module(wanted, []), FILE, "exec"), code)

motors = {}
for name, node in classes.items():
    if name.startswith("UnitreeActuatorCfg_"):
        motors[name.removeprefix("UnitreeActuatorCfg_")] = {line.targets[0].id: ast.literal_eval(line.value) for line in node.body if isinstance(line, ast.Assign)}

rows = []
rng = np.random.default_rng(0)
for name, x in motors.items():
    strong, fast = max(x["Y1"], x["Y2"]), x["X2"]
    asked = rng.uniform(-1.5, 1.5, 80) * strong
    # Also exactly at the corners. (Not at 0, where their code takes any torque for braking, as ours does, but where a sign of rounding would matter.)
    speed = np.r_[x["X1"], -x["X1"], fast, -fast, rng.uniform(-1.2, 1.2, 76) * fast]
    motor = SimpleNamespace(_joint_vel=speed.view(Tensor), _effort_y1=np.float64(x["Y1"]), _effort_y2=np.float64(x["Y2"]), _velocity_x1=x["X1"], _velocity_x2=x["X2"])
    motor._compute_effort_limit = lambda most, motor=motor: code["_compute_effort_limit"](motor, np.asarray(most).view(Tensor))
    does = code["_clip_effort"](motor, asked.view(Tensor))
    rows += [" ".join(f"{float(v):.17g}" for v in (x["Y1"], x["Y2"], x["X1"], x["X2"], *row)) for row in zip(asked, speed, does)]

    # The numbers in the examples.
    ours = re.search(rf"`{name}`.*?Motor::new\(([^)]*)\)", (ROOT / "examples/ua-legs/src/motors.rs").read_text(), re.S)
    if ours:
        numbers = [float(v) for v in ours[1].replace("\n", " ").split(",") if v.strip()]
        assert numbers == [x["Y1"], x["Y2"], x["X1"], x["X2"]], f"{name}: {numbers}, and not {x}"
        rotor = re.search(rf"ROTOR_{name.split('p')[0]}: f64 = ([0-9_.]+);", (ROOT / "examples/ua-legs/src/motors.rs").read_text())
        if "armature" in x:
            assert float(rotor[1].replace("_", "")) == x["armature"], f"{name}: {rotor[1]}, and not {x['armature']}"
        print(f"{name} is the same in the examples")

file = ROOT / "crates/skeg-body/tests/reference/motor.txt"
text = "\n".join(["# Written by py/motor_reference.py. Do not edit.", *rows]) + "\n"
if "--check" in sys.argv:
    assert file.read_text() == text
else:
    file.write_text(text)
print(f"{len(rows)} rows for {len(motors)} motors")
