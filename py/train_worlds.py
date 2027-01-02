"""Many robots in MuJoCo at once, for `skeg-train`, which starts this by itself and talks to it through pipes.

    pip install mujoco mujoco-warp numpy

With `--engine warp`, it runs on a graphics card of NVIDIA (or, slowly, on the CPU with `--device cpu`), and with `--engine mujoco`, on all cores of the CPU. Both do the same.

The motors are as in `Motor` of `skeg-body`: they have less to give the faster they turn. MuJoCo does not know such motors. So before each step of the simulation, `weaker` moves the goal of each joint closer, so that nobody asks for more than there is.

Nothing here knows what a robot should learn. It only moves them. What it says and hears, all numbers with the lowest byte first:

- First, it says a line of JSON: how many numbers there are for each robot, where its joints are if it stands, and its motors.
- It hears `p`, a count, so many numbers of worlds (u32), and then for each of them where the robot is and how fast it moves (f32): it puts them there.
- It hears `s` and what each motor should do (f32): all worlds go on for one step of the controller, and it says where each robot is, how fast it moves, how hard each foot pushes the ground, and if there is more in the file, where the middle of each sole is and how that moves.
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

words = argparse.ArgumentParser()
words.add_argument("robot")
words.add_argument("--count", type=int, default=4096)
words.add_argument("--engine", choices=("warp", "mujoco"), default="warp")
words.add_argument("--device", default="cuda:0")
words.add_argument("--steps", type=int, default=4, help="so many steps of the simulation for each of the controller")
words.add_argument("--threads", type=int, default=os.cpu_count())
words.add_argument("--seed", type=int, default=0)
words.add_argument("--ground", help="a file with the heights of rough ground. Otherwise, it is level")
words.add_argument("--varies", type=json.loads, default={}, help="the lowest and the highest number of each, as JSON, see `varied`")
OPTIONS = words.parse_args()

# Libraries like to print things. Nobody should take that for an answer.
SAYS = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
HEARS = sys.stdin.buffer
if os.name == "nt":
    # Windows would turn some bytes into line ends.
    import msvcrt

    for stream in (SAYS, HEARS):
        msvcrt.setmode(stream.fileno(), os.O_BINARY)


def varied(model, count):
    """What is different in each world, as no two robots and no two floors are the same. Each robot keeps its own.

    `friction`: how slippery the ground is. `mass`: each part of the robot is so many times heavier. `load`: so many kg more in its base. `rubs`: its joints rub so many times harder. `strong`: its motors pull so many times harder.
    `hard`: how long the ground gives way, in s (`solref`).
    """
    rng = np.random.default_rng(OPTIONS.seed)
    of = lambda what, *shape: rng.uniform(*OPTIONS.varies.get(what, (1, 1)), (count, *shape))
    its = {}
    if "friction" in OPTIONS.varies:
        its["geom_friction"] = np.tile(model.geom_friction, (count, 1, 1))
        its["geom_friction"][:, :, 0] = of("friction", 1)
    if "mass" in OPTIONS.varies or "load" in OPTIONS.varies:
        times = of("mass", model.nbody)
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if "load" in OPTIONS.varies:
            times[:, base] += of("load") / model.body_mass[base]
        its["body_mass"] = model.body_mass * times
        its["body_inertia"] = model.body_inertia * times[:, :, None]
    if "rubs" in OPTIONS.varies:
        its["dof_frictionloss"] = model.dof_frictionloss * of("rubs", model.nv)
        if model.ntendon:
            its["tendon_frictionloss"] = model.tendon_frictionloss * of("rubs", model.ntendon)
    if "strong" in OPTIONS.varies:
        times = of("strong", model.nu)[:, :, None]
        its["actuator_gainprm"], its["actuator_biasprm"] = model.actuator_gainprm * times, model.actuator_biasprm * times
    if "hard" in OPTIONS.varies:
        its["geom_solref"] = np.tile(model.geom_solref, (count, 1, 1))
        its["geom_solref"][:, :, 0] = of("hard", 1)
    return its


def read():
    """The robot, and the ground below it."""
    if not OPTIONS.ground:
        return mujoco.MjModel.from_xml_path(OPTIONS.robot)
    from train_ground import lay, read as read_ground

    with open(OPTIONS.ground, "rb") as file:
        return lay(mujoco.MjSpec.from_file(OPTIONS.robot), *read_ground(file))


def weaker(goals, places, speeds, pulls, damps, strong, motors):
    """Goals for the joints that make their motors pull as hard as real ones can at these speeds, and otherwise the same. `strong` is how strong each is compared with how it should be."""
    pushing, braking, full, fastest = motors.T
    asked = pulls * (goals - places) - damps * speeds
    left = np.clip((fastest - np.abs(speeds)) / np.maximum(fastest - full, 1e-9), 0, 1)
    most = np.where(asked * speeds > 0, pushing, braking) * left * strong
    return places + (np.clip(asked, -most, most) + damps * speeds) / pulls


def gains(model, its):
    """How hard the motors of each robot pull, how much they damp, and how strong they are compared with how they should be."""
    pulls = its["actuator_gainprm"][:, :, 0] if "actuator_gainprm" in its else model.actuator_gainprm[None, :, 0]
    damps = -its["actuator_biasprm"][:, :, 2] if "actuator_biasprm" in its else -model.actuator_biasprm[None, :, 2]
    return pulls, damps, pulls / model.actuator_gainprm[:, 0]


class Warp:
    """All worlds on the graphics card. (MuJoCo Warp.)"""

    def __init__(self, model, count):
        import mujoco_warp
        import warp

        self.warp, self.mjw = warp, mujoco_warp
        warp.config.quiet = True
        warp.set_device(OPTIONS.device)
        feet = int((model.sensor_type == mujoco.mjtSensor.mjSENS_TOUCH).sum())
        self.model = mujoco_warp.put_model(model)
        self.data = mujoco_warp.make_data(model, nworld=count, nconmax=(8 if model.nhfield else 2) * feet + 4, njmax=(32 if model.nhfield else 8) * feet + 2 * model.nv + model.ntendon + 20)
        its = varied(model, count)
        for name, numbers in its.items():
            old = getattr(self.model, name)
            setattr(self.model, name, warp.array(numbers.astype(np.float32), dtype=old.dtype))
        self.count = count
        self.goals = warp.zeros_like(self.data.ctrl)
        full = lambda numbers: warp.array(np.broadcast_to(numbers, (count, model.nu)).astype(np.float32), dtype=float)
        self.gains = [full(numbers) for numbers in gains(model, its)]
        self.motors = warp.array(model.numeric("motors").data.reshape(-1, 4).astype(np.float32), dtype=warp.vec4)

        # The same as `weaker`.
        @warp.kernel
        def weaken(goals: warp.array2d(dtype=float), places: warp.array2d(dtype=float), speeds: warp.array2d(dtype=float), pulls: warp.array2d(dtype=float), damps: warp.array2d(dtype=float),
                   strong: warp.array2d(dtype=float), motors: warp.array(dtype=warp.vec4), controls: warp.array2d(dtype=float)):
            world, i = warp.tid()
            place, speed, pull, damp, motor = places[world, 7 + i], speeds[world, 6 + i], pulls[world, i], damps[world, i], motors[i]
            asked = pull * (goals[world, i] - place) - damp * speed
            left = warp.clamp((motor[3] - warp.abs(speed)) / warp.max(motor[3] - motor[2], 1e-9), 0.0, 1.0)
            most = warp.where(asked * speed > 0.0, motor[0], motor[1]) * left * strong[world, i]
            controls[world, i] = place + (warp.clamp(asked, -most, most) + damp * speed) / pull

        self.weaken = weaken
        self.graph = None
        if warp.get_device().is_cuda:
            # Records all that a step does once, and then only plays it again.
            with warp.ScopedCapture() as capture:
                self.move()
            self.graph = capture.graph

    def move(self):
        for _ in range(OPTIONS.steps):
            self.warp.launch(self.weaken, dim=self.goals.shape, inputs=[self.goals, self.data.qpos, self.data.qvel, *self.gains, self.motors], outputs=[self.data.ctrl])
            self.mjw.step(self.model, self.data)

    def put(self, which, q, v):
        is_new = np.zeros(self.count, dtype=bool)
        is_new[which] = True
        self.mjw.reset_data(self.model, self.data, reset=self.warp.array(is_new, dtype=bool))
        for array, numbers in ((self.data.qpos, q), (self.data.qvel, v)):
            all = array.numpy()
            all[which] = numbers
            array.assign(all)

    def step(self, controls):
        self.goals.assign(controls)
        if self.graph:
            self.warp.capture_launch(self.graph)
        else:
            self.move()
        return self.data.qpos.numpy(), self.data.qvel.numpy(), self.data.sensordata.numpy()


class Cores:
    """Each world on its own, on all cores of the CPU."""

    def __init__(self, model, count):
        from copy import copy

        from mujoco import rollout

        # Each has a map of rough ground of its own, and not everybody has memory for thousands of them. So, some robots are the same then.
        some = min(count, 256) if model.nhfield else count
        models = [copy(model) for _ in range(some)]
        its = varied(model, some)
        for name, numbers in its.items():
            for one, number in zip(models, numbers):
                getattr(one, name)[:] = number
        self.gains = [numbers[np.arange(count) % len(numbers)] for numbers in gains(model, its)]
        self.motors = model.numeric("motors").data.reshape(-1, 4)
        self.models = [models[i % some] for i in range(count)]
        self.data = [mujoco.MjData(model) for _ in range(OPTIONS.threads)]
        self.nq, self.nv = model.nq, model.nv
        self.size = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.states = np.zeros((count, self.size))
        self.pool = rollout.Rollout(nthread=OPTIONS.threads)

    def put(self, which, q, v):
        self.states[which] = 0
        self.states[which, 1 : 1 + self.nq], self.states[which, 1 + self.nq : 1 + self.nq + self.nv] = q, v

    def step(self, controls):
        for _ in range(OPTIONS.steps):
            q, v = self.states[:, 1 : 1 + self.nq], self.states[:, 1 + self.nq : 1 + self.nq + self.nv]
            goals = weaker(controls, q[:, 7:], v[:, 6:], *self.gains, self.motors)
            states, feels = self.pool.rollout(self.models, self.data, self.states, goals[:, None])
            self.states = states[:, -1].copy()
        return self.states[:, 1 : 1 + self.nq], self.states[:, 1 + self.nq : 1 + self.nq + self.nv], feels[:, -1]


def hear(count, kind):
    size = count * np.dtype(kind).itemsize
    numbers = HEARS.read(size)
    if len(numbers) < size:
        # Nobody is there any more.
        sys.exit()
    return np.frombuffer(numbers, kind)


def main():
    model = read()
    count, (nq, nv, nu) = OPTIONS.count, (model.nq, model.nv, model.nu)
    worlds = (Warp if OPTIONS.engine == "warp" else Cores)(model, count)
    first = dict(places=nq, speeds=nv, motors=nu, feet=int((model.sensor_type == mujoco.mjtSensor.mjSENS_TOUCH).sum()), feels=model.nsensordata, stands=model.key_qpos[0].tolist(), pulls=model.actuator_gainprm[:, 0].tolist(), damps=(-model.actuator_biasprm[:, 2]).tolist(),
                 strongest=model.actuator_forcerange[:, 1].tolist(), step=model.opt.timestep * OPTIONS.steps)
    first["fastest"] = model.numeric("motors").data[3::4].tolist()
    # How big the balls are that are its feet. Flat feet end at the middle of their soles.
    first["ball"] = float(model.geom("foot0").size[0]) if 7 * first["feet"] == first["feels"] else 0.0
    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[0]
    mujoco.mj_forward(model, data)
    eyes = [(model.site(i).name.split("_")[1], i) for i in range(model.nsite) if model.site(i).name.startswith("eye")]
    # Its base is not turned then.
    first["eyes"] = [(kind, [*(data.site_xpos[i] - data.qpos[:3]), *data.site_xmat[i]]) for kind, i in sorted(eyes, key=lambda eye: model.site(eye[1]).name)]
    SAYS.write(json.dumps(first).encode() + b"\n")
    while True:
        what = HEARS.read(1)
        if what == b"p":
            some = hear(1, "<u4")[0]
            which = hear(some, "<u4")
            worlds.put(which, hear(some * nq, "<f4").reshape(some, nq), hear(some * nv, "<f4").reshape(some, nv))
        elif what == b"s":
            found = worlds.step(hear(count * nu, "<f4").reshape(count, nu))
            left = memoryview(np.hstack([np.ravel(x) for x in found]).astype("<f4").tobytes())
            while left:
                left = left[SAYS.write(left) :]
        else:
            return


if __name__ == "__main__":
    main()
