"""Builds the robots of `skeg-body` in MuJoCo, from the same numbers that the Rust tests read."""
import mujoco
import numpy as np


def text(x):
    return " ".join(repr(float(v)) for v in np.ravel(x))


def quaternion(turn):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ravel(turn))
    return q


def inertial(mass, center, inertia):
    """`inertia`: xx, xy, xz, yy, yz, zz, as in the tests."""
    xx, xy, xz, yy, yz, zz = inertia
    return f'<inertial pos="{text(center)}" mass="{mass!r}" fullinertia="{text([xx, yy, zz, xy, xz, yz])}"/>'


# The usual friction of MuJoCo creeps, most of all in light joints: an ankle that should stick turns slowly. This is as hard as it gets.
HARD = 'solreffriction="0.002 1" solimpfriction="0.9999 0.9999 0.001"'


def shared(frictions, pairs):
    """Two motors that move two joints together, as in the ankles of a G1: both push for the first joint, and against each other for the second one. So their friction is in the motors and not in the joints. While the first joint
    turns, nothing sticks in the second one. `frictions` are those of the joints if only one of them turns. (Fixed tendons, one for each motor.)"""
    return "".join(f'<fixed name="motor{a}_{b}_{way}" frictionloss="{frictions[a] / 2}" {HARD}><joint joint="j{a}" coef="1"/><joint joint="j{b}" coef="{way * frictions[b] / frictions[a]}"/></fixed>' for a, b in pairs for way in (1, -1))


def describe(links, base, gravity, extra=lambda link: "", options="", world="", ends=None, sensors="", sticky=0.0, assets="", after="", through=(), pairs=()):
    """The robot as MJCF. `links`: rows of 25 numbers, `base`: 10 numbers, as in `floating.txt`. `extra` adds something to a link, and -1 is the base.
    `ends`: how far each joint can go. `world` is what stands still around it, and `after` what moves: it comes last, so that the robot has the first places and speeds. The links in `through`, two by two, go through each other.
    `sticky` is the friction in each joint, in N m: one number for all, or one for each. If there is one for each, somebody measured it, and it is hard. Joints in `pairs` share two motors, see `shared`."""
    is_hard, own = np.ndim(sticky) > 0, np.broadcast_to(sticky, len(links)).astype(float)
    alone = {i for i in range(len(links)) if all(i not in pair for pair in pairs)}
    children = {i: [] for i in range(-1, len(links))}
    for i, link in enumerate(links):
        children[int(link[0])].append(i)

    def rubs(i):
        return f'frictionloss="{own[i] if i in alone else 0.0}"' + (f" {HARD}" if is_hard else "")

    def write(i):
        x = links[i]
        kind = "slide" if x[1] > 0.5 else "hinge"
        stops = "" if ends is None else f' limited="true" range="{text(ends[i])}"'
        return (f'<body name="b{i}" pos="{text(x[2:5])}" quat="{text(quaternion(x[5:14]))}">'
                f'<joint name="j{i}" type="{kind}" axis="0 0 1" armature="{float(x[24])!r}" {rubs(i)}{stops}/>'
                + inertial(float(x[14]), x[15:18], x[18:24]) + extra(i) + "".join(map(write, children[i])) + "</body>")

    name = lambda link: "base" if link < 0 else f"b{link}"
    apart = "".join(f'<exclude body1="{name(a)}" body2="{name(b)}"/>' for a, b in through)
    return (f'<mujoco><compiler angle="radian" autolimits="false"/><option gravity="{text(gravity)}" {options}/><asset>{assets}</asset><worldbody>{world}'
            f'<body name="base"><freejoint name="base"/>{inertial(float(base[0]), base[1:4], base[4:10])}{extra(-1)}'
            + "".join(map(write, children[-1])) + f"</body>{after}</worldbody><tendon>{shared(own, pairs)}</tendon><sensor>{sensors}</sensor><contact>{apart}</contact></mujoco>")


class Robot:
    """A robot, with speeds and forces in our order: the base moves, the base turns, and then each joint. MuJoCo has the same axes."""

    def __init__(self, links, base, gravity, **more):
        links = np.reshape(links, (-1, 25))
        self.model = mujoco.MjModel.from_xml_string(describe(links, base, gravity, **more))
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(f"j{i}") for i in range(len(links))]
        self.positions = np.array([j.qposadr[0] for j in joints], dtype=int)
        self.order = np.r_[0:6, [j.dofadr[0] for j in joints]].astype(int)

    def put(self, place, turn, q, v):
        self.data.qpos[:3], self.data.qpos[3:7] = place, turn
        self.data.qpos[self.positions] = q
        self.data.qvel[self.order] = v

    def body(self, link):
        return self.model.body("base" if link < 0 else f"b{link}").id
