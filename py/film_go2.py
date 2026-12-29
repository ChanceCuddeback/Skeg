"""A film of what `mujoco_go2.py` found: the runs themselves, and what came out of all of them.

    git clone https://github.com/google-deepmind/mujoco_menagerie && git -C mujoco_menagerie checkout 0b8773ab17a2
    pip install mujoco==4.2.0 pillow
    python py/mujoco_go2.py jumps loads stairs
    MUJOCO_GL=egl python py/film_go2.py mujoco_menagerie/unitree_go2/go2.xml       # `--stills` only draws one picture of each scene

It needs `ffmpeg` and the font Inter, and writes `output/go2/go2.mp4`. The robot looks like the one of Unitree in MuJoCo Menagerie, but it moves exactly as in the simulation: each picture is one of its states.
"""
import json
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mujoco_go2 import OUT, carry, climb, jump
from mujoco_legs import EDGE, STAIRS, simulate

LOOKS, FPS, W, H = sys.argv[1], 30, 1920, 1080
BACK, INK, SOFT, FAINT, BLUE, ORANGE, AQUA, GRAY = "#191919", "#efefef", "#a6a6a6", "#4a4a4a", "#338ced", "#e76624", "#00a888", "#8a8a8a"
FONTS = Path("/usr/share/fonts/opentype/inter")


@lru_cache
def font(size, weight="Medium"):
    return ImageFont.truetype(str(FONTS / f"Inter-{weight}.otf"), size)


def rgba(color, alpha=1.0):
    return [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [alpha]


class Stage:
    """The robot and what is around it, to look at only."""

    def __init__(self, size, run, stairs=None, edge=EDGE, load=0, sky="#2a2c30"):
        spec = mujoco.MjSpec.from_file(LOOKS)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = size
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.35] * 3, [0.35] * 3
        spec.visual.quality.shadowsize = 4096
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=rgba(sky)[:3], rgb2=rgba(sky)[:3], width=64, height=384)
        spec.add_texture(name="tiles", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.27, 0.28, 0.30], rgb2=[0.23, 0.24, 0.26], width=512, height=512)
        floor = spec.add_material(name="tiles", texrepeat=[2, 2], texuniform=True)
        floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
        world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
        world.add_light(pos=[1, -3, 6], dir=[0.1, 0.45, -1], diffuse=[0.75] * 3, castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        if stairs:
            # They are 10 m wide in the simulation. Here, they end in front of the camera, so that one can see the steps.
            rise, deep = stairs
            low, near, far = min(0, STAIRS * rise) - 0.2, run[:, 2].min() - 0.55, run[:, 2].max() + 3
            tops = [(edge - 5, edge, 0), *((edge + i * deep, edge + (i + 1) * deep, (i + 1) * rise) for i in range(STAIRS - 1)), (edge + (STAIRS - 1) * deep, edge + STAIRS * deep + 4, STAIRS * rise)]
            for i, (since, to, top) in enumerate(tops):
                shade = 0.40 if i % 2 else 0.33
                world.add_geom(type=box, size=[(to - since) / 2, (far - near) / 2, (top - low) / 2], pos=[(to + since) / 2, (far + near) / 2, (top + low) / 2], rgba=[shade, shade + 0.01, shade + 0.03, 1])
        else:
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[40, 40, 0.1], material="tiles")
        if load:
            spec.body("base").add_geom(type=box, size=[0.15, 0.10, 0.06], pos=[0, 0, 0.125], rgba=rgba("#d28e05"), mass=0, contype=0, conaffinity=0)
        self.model, self.run = spec.compile(), run
        self.data = mujoco.MjData(self.model)
        self.pen = mujoco.Renderer(self.model, size[1], size[0])
        self.eye = mujoco.MjvCamera()
        # The camera follows, but not each bump.
        width = 350
        kernel = np.hanning(width) / np.hanning(width).sum()
        self.path = np.stack([np.convolve(np.pad(run[:, i], width // 2, mode="edge"), kernel, "same")[width // 2 : width // 2 + len(run)] for i in (1, 2, 3)], axis=1)

    def draw(self, time, far=1.7, turn=90, tilt=-14, up=0.0, still=False, push=None):
        k = min(int(round(time / 0.002)), len(self.run) - 1)
        self.data.qpos[:] = self.run[k, 1:20]
        mujoco.mj_forward(self.model, self.data)
        self.eye.lookat[:] = self.path[0 if still else k] + [0, 0, up]
        self.eye.distance, self.eye.azimuth, self.eye.elevation = far, turn, tilt
        self.pen.update_scene(self.data, self.eye)
        if push is not None:
            scene, way = self.pen.scene, np.array(push) / np.linalg.norm(push)
            to = self.run[k, 1:4] + [0, 0, 0.1]
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba("#eb6263"), dtype=np.float32))
            mujoco.mjv_connector(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.03, to - way * 0.75, to - way * 0.2)
            scene.ngeom += 1
        return Image.fromarray(self.pen.render())


def page():
    picture = Image.new("RGB", (W, H), BACK)
    return picture, ImageDraw.Draw(picture)


def heading(draw, title, below=""):
    draw.text((80, 58), title, font=font(60, "SemiBold"), fill=INK)
    draw.text((80, 142), below, font=font(34, "Regular"), fill=SOFT)


# Two pictures next to each other.
PANE = (870, 690)
LEFT, TOP = (80, 970), 330


def pair(title, below, names, colors, stages, views, notes):
    """`notes`: a line below each picture, or `None`."""
    picture, draw = page()
    heading(draw, title, below)
    for x, name, color, stage, view, note in zip(LEFT, names, colors, stages, views, notes):
        draw.rounded_rectangle((x, 262, x + 14, 304), 4, fill=color)
        draw.text((x + 30, 258), name, font=font(38, "SemiBold"), fill=INK)
        picture.paste(stage.draw(**view), (x, TOP))
        if note:
            size = draw.textlength(note, font=font(40, "SemiBold"))
            draw.rounded_rectangle((x + 24, TOP + PANE[1] - 88, x + 60 + size, TOP + PANE[1] - 22), 10, fill=BACK)
            draw.text((x + 42, TOP + PANE[1] - 80), note, font=font(40, "SemiBold"), fill=INK)
    return picture


def ease(x):
    x = min(max(x, 0), 1)
    return 1 - (1 - x) ** 3


def bar(draw, x, bottom, width, tall, color, label):
    if tall > 5:
        draw.rounded_rectangle((x, bottom - tall, x + width, bottom), 5, fill=color)
        draw.rectangle((x, bottom - min(tall, 6), x + width, bottom), fill=color)
    else:
        draw.rectangle((x, bottom - 3, x + width, bottom), fill=color)
    draw.text((x + width / 2, bottom - max(tall, 3) - 12), label, font=font(30, "SemiBold"), fill=INK, anchor="mb")


def groups(title, below, sections, most, seconds, names=None, wide=60, unit="{:.0f}"):
    """Bars in groups: `sections` has the name of each, and its bars, with values and colors. They grow at first."""
    bottom, tall = 890, 540

    def at(time):
        picture, draw = page()
        heading(draw, title, below)
        if names:
            x = 80
            for name, color in names:
                draw.rounded_rectangle((x, 226, x + 28, 254), 4, fill=color)
                draw.text((x + 42, 240), name, font=font(32), fill=INK, anchor="lm")
                x += 100 + draw.textlength(name, font=font(32))
        draw.line((80, bottom, W - 80, bottom), fill=FAINT, width=2)
        each = (W - 160) / len(sections)
        for i, (name, bars) in enumerate(sections):
            grown, middle = ease((time - 0.15 - 0.08 * i) / 0.7), 80 + each * (i + 0.5)
            for j, (value, color) in enumerate(bars):
                x = middle + (j - len(bars) / 2) * (wide + 6) + 3
                bar(draw, x, bottom, wide, tall * value / most * grown, color, unit.format(value * grown))
            draw.multiline_text((middle, bottom + 24), name, font=font(32), fill=SOFT, anchor="ma", align="center")
        return picture

    return seconds, at


def read(what):
    return json.loads((OUT / f"{what}.json").read_text())


def scenes():
    """For each scene, something that gets it ready, in the process that draws it."""

    def begins():
        run = simulate(0.3, 0.6, "go2", [], 9, motors="real")
        stage = Stage((W, H), run, sky=BACK)
        runs = sum(len(row["cases"]) for what in ("stairs", "loads") for row in read(what)) + 2 * len(read("jumps"))

        def at(time):
            picture = stage.draw(3.2 + time, far=1.75, turn=125 - 5 * time, tilt=-11, up=0.17)
            draw = ImageDraw.Draw(picture)
            draw.text((80, 70), "Go2 on stairs, jumping, and carrying", font=font(76, "SemiBold"), fill=INK)
            draw.text((80, 172), f"What {runs:,} simulated runs say, with realistic motor limits", font=font(38, "Regular"), fill=SOFT)
            return picture

        return 4.5, at

    def on_stairs():
        # The same case for both: one of those where it ends as it usually does.
        rows = {row["planner"]: row for row in read("stairs") if row["rise"] == 0.1 and not row["knows"]}
        cases = zip(rows["none"]["cases"], rows["exact"]["cases"])
        case = next(i for i, (plain, exact) in enumerate(cases) if plain["up"] and not exact["up"] and 9 < exact["until"] < 13)
        runs = [climb((0.1, planner, False, case, 20, 18)) for planner in ("none", "exact")]
        stages = [Stage(PANE, run, stairs=(0.1, 0.3), edge=round(EDGE + 0.3 * case / 20, 4)) for run in runs]
        ends, speed = runs[1][-1, 0], 1.5

        def at(time):
            now = 2.8 + speed * time
            view = dict(time=now, far=2.1, turn=78, tilt=-17)
            notes = [f"still up after {ends:.0f} s" if now > ends else None, f"fell after {ends:.0f} s" if now > ends else None]
            return pair("Stairs: foothold planners make it worse", "10 cm steps. Same robot, same sensors, same start. Shown at 1.5× speed.", ("No planner", "With a planner (exact)"), (AQUA, GRAY), stages, [view, view], notes)

        return (ends - 2.8) / speed + 2.2, at

    def stairs_counted():
        rows = {(row["rise"], row["planner"]): row["up"] for row in read("stairs") if not row["knows"]}
        planners = ("exact", "tree", "nearest", "sparse", "grid", "route")
        sections = [(f"{100 * abs(rise):.0f} cm {'up' if rise > 0 else 'down'}", [(rows[rise, "none"], AQUA), (max(rows[rise, planner] for planner in planners), GRAY)]) for rise in (0.05, 0.1, 0.15, -0.05, -0.1)]
        return groups("Stairs: runs that stayed up, out of 20", "", sections, 20, 6.5, [("No planner", AQUA), ("Best of the six planners on those stairs", GRAY)], wide=110)

    def in_the_air():
        rows = [row for row in read("jumps") if row["load"] == 0 and row["plan"] == "naive"]
        row = max(rows, key=lambda row: row["flight"])
        runs = [jump((f"{row['flight']:.2f}", "naive", knows, 0)) for knows in (False, True)]
        stages, slow = [Stage(PANE, run) for run in runs], 0.2

        def at(time):
            now = 0.62 + slow * time
            view = dict(time=now, far=1.75, turn=90, tilt=-6, up=0.06, still=True)
            k = int(now / 0.002)
            notes = [f"+{100 * max(run[:k, 3].max() - run[0, 3], 0):.1f} cm" for run in runs]
            return pair("Jumps: a controller that knows its motors gets higher", "Same motors, same plan. Shown at 1/5 speed. The number is the highest point so far.", ("Does not know its motors", "Knows its motors"), (ORANGE, BLUE), stages, [view, view], notes)

        return 6.5, at

    def jumps_counted():
        rows = [row for row in read("jumps") if row["load"] == 0 and row["plan"] == "naive"]
        sections = [(f"{row['flight']:.2f} s", [(100 * row["naive"]["rise"], ORANGE), (100 * row["knows"]["rise"], BLUE)]) for row in rows]
        return groups("Jumps: height in cm", "", sections, 15.5, 6.5, [("Does not know its motors", ORANGE), ("Knows its motors", BLUE), ("Bottom: planned time in the air", BACK)], wide=74, unit="{:.1f}")

    def heavy():
        # Of the runs with a shove after 4 s, the one that ends closest to how they usually do.
        rows = {(row["load"], row["knows"]): row["cases"] for row in read("loads")}
        high = [case["high"] for case in rows[24, False]]
        case = min(range(1, 30, 3), key=lambda case: abs(high[case] - np.median(high)))
        runs = [carry((load, False, case)) for load in (10, 24)]
        stages = [Stage(PANE, run, load=1) for run in runs]
        angle = 0.3 + case * np.pi * (3 - 5**0.5)

        def at(time):
            now = 2.6 + time
            views = [dict(time=now, far=1.9, turn=62, tilt=-14, push=(np.cos(angle), np.sin(angle), 0) if 4.0 <= now < 4.3 else None) for _ in runs]
            notes = []
            for run in runs:
                x = run[min(int(now / 0.002), len(run) - 1)]
                notes.append(f"{100 * x[3]:.0f} cm high, leans {np.degrees(np.arccos(np.clip(1 - 2 * (x[5] ** 2 + x[6] ** 2), -1, 1))):.0f}°")
            return pair("Loads: fine up to 20 kg, then it tips", "Go2 weighs 16 kg, and nobody tells it about the box. The red arrow is a 120 N shove.", ("10 kg on its back", "24 kg on its back"), (GRAY, GRAY), stages, views, notes)

        return 6.4, at

    def loads_counted():
        rows = read("loads")
        panels = [("Height of the body, in cm", "high", 100, 35, (0, 10, 20, 30)), ("How far it leans, in degrees", "lean", 1, 60, (0, 20, 40, 60))]
        most = max(row["load"] for row in rows)

        def at(time):
            picture, draw = page()
            heading(draw, "Loads: how it stands at the end", "Dots: the middle one of 30 runs. Shaded: all of them, except the most extreme tenth on both sides.")
            x = 80
            for name, color in (("Does not know its motors", ORANGE), ("Knows its motors", BLUE)):
                draw.rounded_rectangle((x, 226, x + 28, 254), 4, fill=color)
                draw.text((x + 42, 240), name, font=font(32), fill=INK, anchor="lm")
                x += 100 + draw.textlength(name, font=font(32))
            for left, (title, what, scale, top, ticks) in zip((80, 1010), panels):
                low, high, start, end = 890, 400, left + 70, left + 810
                draw.text((left, 310), title, font=font(36, "SemiBold"), fill=INK)
                place = lambda load, value: (start + 20 + (end - start - 40) * load / most, low - (low - high) * value / top)
                for tick in ticks:
                    y = place(0, tick)[1]
                    draw.line((start, y, end, y), fill="#333333", width=2)
                    draw.text((start - 16, y), str(tick), font=font(28), fill=SOFT, anchor="rm")
                for load in range(0, most + 1, 5):
                    draw.text((place(load, 0)[0], low + 18), f"{load} kg", font=font(28), fill=SOFT, anchor="ma")
                shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                lines = []
                for knows, color in ((False, ORANGE), (True, BLUE)):
                    chosen = [row for row in rows if row["knows"] == knows]
                    chosen = chosen[: max(1, round(len(chosen) * ease((time - 0.2) / 1.6)))]
                    least, middle, highest = (np.array([np.quantile([scale * case[what] for case in row["cases"]], part) for row in chosen]).clip(0, top) for part in (0.1, 0.5, 0.9))
                    loads_ = [row["load"] for row in chosen]
                    if len(chosen) > 1:
                        band = [place(*x) for x in zip(loads_, highest)] + [place(*x) for x in zip(loads_[::-1], least[::-1])]
                        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                        ImageDraw.Draw(layer).polygon(band, fill=(*(int(255 * x) for x in rgba(color)[:3]), 60))
                        shade = Image.alpha_composite(shade, layer)
                    lines.append(([place(*x) for x in zip(loads_, middle)], color))
                picture.paste(shade, (0, 0), shade)
                draw = ImageDraw.Draw(picture)
                for points, color in lines:
                    draw.line(points, fill=color, width=4, joint="curve")
                    for x, y in points:
                        draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=color, outline=BACK, width=2)
            return picture

        return 7.5, at

    def says_it():
        jumps_ = max((row for row in read("jumps") if row["load"] == 0 and row["plan"] == "naive"), key=lambda row: row["flight"])
        up = {(planner, knows): sum(row["up"] for row in read("stairs") if row["planner"] == planner and row["knows"] == knows) for planner, knows in {(row["planner"], row["knows"]) for row in read("stairs")}}
        best = max(value for (planner, _), value in up.items() if planner != "none")
        gain = 100 * (jumps_["knows"]["rise"] / jumps_["naive"]["rise"] - 1)
        lean = {(row["load"], row["knows"]): np.median([case["lean"] for case in row["cases"]]) for row in read("loads")}
        assert lean[20, False] < 15 and lean[22, False] > 40
        loaded = f"It stands well with up to 20 kg. With 22 kg, it leans {lean[22, False]:.0f}°, or {lean[22, True]:.0f}° if it knows its motors."
        lines = [
            ("Stairs", f"Leave the planners off. Without one, {up['none', False]} of 100 runs stay up. The best has {best}."),
            ("Jumps", f"Let the controller know its motors. The highest jump gets {gain:.0f}% higher."),
            ("Loads", loaded),
        ]

        def at(time):
            picture, draw = page()
            draw.text((80, 110), "What we learned", font=font(76, "SemiBold"), fill=INK)
            for i, (name, line) in enumerate(lines):
                if time > 0.3 + 0.7 * i:
                    y = 330 + 190 * i
                    draw.text((80, y), name, font=font(56, "SemiBold"), fill=INK)
                    draw.text((80, y + 76), line, font=font(42, "Regular"), fill=SOFT)
            draw.text((80, 970), "All of it is simulation: MuJoCo, with Unitree’s motor curves. Heat, battery and real ground are missing.", font=font(32, "Regular"), fill=SOFT)
            return picture

        return 8.0, at

    return [begins, on_stairs, stairs_counted, in_the_air, jumps_counted, heavy, loads_counted, says_it]


def draw_scene(i):
    seconds, at = scenes()[i]()
    if "--stills" in sys.argv:
        for name, part in (("a", 0.45), ("b", 0.97)):
            at(seconds * part).save(OUT / f"still{i}{name}.png")
        return seconds
    done, temporary, count = OUT / f"scene{i}.mp4", OUT / f"scene{i}.part.mp4", round(seconds * FPS)
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", f"fade=in:0:8,fade=out:{count - 8}:8",
                               "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p", str(temporary)], stdin=subprocess.PIPE)
    for k in range(count):
        ffmpeg.stdin.write(at(k / FPS).tobytes())
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0
    temporary.rename(done)
    print(f"scene {i}: {seconds:.1f} s", flush=True)
    return seconds


if __name__ == "__main__":
    count = len(scenes())
    with Pool(2, maxtasksperchild=1) as pool:
        lasts = pool.map(draw_scene, range(count), chunksize=1)
    print("all scenes:", [round(x, 1) for x in lasts], "s, so", round(sum(lasts), 1), "s")
    if "--stills" not in sys.argv:
        (OUT / "scenes.txt").write_text("".join(f"file 'scene{i}.mp4'\n" for i in range(count)))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-i", str(OUT / "scenes.txt"), "-c", "copy", "-movflags", "+faststart", str(OUT / "go2.mp4")], check=True)
