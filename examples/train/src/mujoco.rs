use std::{
    io::{BufRead as _, BufReader, Read as _, Write as _},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

use anyhow::Context as _;
use serde::Deserialize;

use crate::Ground;

/// Where the simulation runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Engine {
    /// On a graphics card of NVIDIA. The text says on which one, such as `cuda:0`. With `cpu`, it works everywhere, but slowly. (`MuJoCo` Warp.)
    Warp(String),
    /// On all cores of the CPU.
    Cores,
}

/// What the simulation says about a robot.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Machine {
    /// How many numbers say where it is: its place (3), how it is turned (4, w first), and its joints.
    pub places: usize,
    /// How many numbers say how it moves: its base in the axes of the room (3), how that turns in its own axes (3), and its joints.
    pub speeds: usize,
    /// How many motors it has, one for each joint.
    pub motors: usize,
    /// How many points of its feet feel how hard they push.
    pub feet: usize,
    /// How many numbers there are for its feet altogether: these, and for each foot, where the middle of its sole is (3) and how that moves (3), in the axes of the room.
    pub feels: usize,
    /// If its feet are balls, how big they are, in m. Then, the middle of such a ball is what counts as the middle of its sole.
    pub ball: f32,
    /// Where it is if it stands.
    pub stands: Vec<f32>,
    /// How hard each motor pulls its joint to where it should be, in N m/rad.
    pub pulls: Vec<f32>,
    /// How much it damps, in N m s/rad.
    pub damps: Vec<f32>,
    /// The most that it can do, in N m.
    pub strongest: Vec<f32>,
    /// How fast each motor can turn its joint at most, in rad/s. At that speed, nothing is left of its torque. But something else can turn it even faster, such as the ground or its own weight.
    pub fastest: Vec<f32>,
    /// How long a step takes, in s.
    pub step: f32,
    /// Its eyes: of which kind, see `py/train_robots.py`, and where each is on its base if it stands, in m, and how that is turned, as the rows of a matrix.
    pub eyes: Vec<(String, [f32; 12])>,
}

/// Where all robots are after a step. Each list has the numbers of one robot after the other.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Moved {
    /// Where they are, see [`Machine::places`].
    pub places: Vec<f32>,
    /// How they move, see [`Machine::speeds`].
    pub speeds: Vec<f32>,
    /// What its feet feel, see [`Machine::feels`]. First, how hard each point pushes the ground, in N.
    pub feet: Vec<f32>,
}

/// Many robots in `MuJoCo`. It runs in a process of its own, `py/train_worlds.py`, because `MuJoCo` Warp is made for Python.
#[derive(Debug)]
pub struct Mujoco {
    child: Child,
    /// Only `None` while it ends.
    says: Option<ChildStdin>,
    hears: BufReader<ChildStdout>,
    machine: Machine,
    count: usize,
    bytes: Vec<u8>,
}

/// The folder of this repo.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

impl Mujoco {
    /// Starts it, with `count` of the robots in `examples/train/robots`.
    ///
    /// `varies` says what is different in each world, as JSON: the lowest and the highest number of each, as in `{"friction": [0.4, 1.2]}`. `varied` in `py/train_worlds.py` has the list.
    ///
    /// Without `ground`, it is level.
    ///
    /// The environment variable `SKEG_PYTHON` says which Python it should take, if that is not `python`.
    ///
    /// # Errors
    ///
    /// If Python or a package is missing, or if there is no such robot.
    pub fn new(
        robot: &str,
        count: usize,
        engine: &Engine,
        varies: &str,
        ground: Option<&Ground>,
        seed: u64,
    ) -> anyhow::Result<Self> {
        let python = std::env::var("SKEG_PYTHON").unwrap_or_else(|_| "python".into());
        let mut command = Command::new(&python);
        command
            .arg(root().join("py/train_worlds.py"))
            .arg(root().join(format!("examples/train/robots/{robot}.xml")))
            .args(["--count", &count.to_string(), "--seed", &seed.to_string()])
            .args(["--varies", varies]);
        match engine {
            Engine::Warp(device) => command.args(["--engine", "warp", "--device", device]),
            Engine::Cores => command.args(["--engine", "mujoco"]),
        };
        // Only until it has read that.
        let file = std::env::temp_dir().join(format!("skeg-ground-{}-{seed}", std::process::id()));
        if let Some(ground) = ground {
            std::fs::write(&file, ground.bytes())?;
            command.arg("--ground").arg(&file);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("cannot start {python}"))?;
        let says = child.stdin.take();
        let mut hears = BufReader::new(child.stdout.take().context("it has no output")?);
        let mut line = String::new();
        hears.read_line(&mut line)?;
        if ground.is_some() {
            std::fs::remove_file(&file)?;
        }
        let machine = serde_json::from_str(&line)
            .context("the simulation did not start. What it wrote above says why")?;
        Ok(Self {
            child,
            says,
            hears,
            machine,
            count,
            bytes: Vec::new(),
        })
    }

    /// What kind of robot it is.
    #[must_use]
    pub fn machine(&self) -> &Machine {
        &self.machine
    }

    /// How many there are.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Puts some of them elsewhere. `places` and `speeds` have the numbers of one robot of `which` after the other.
    ///
    /// # Errors
    ///
    /// If it is gone.
    ///
    /// # Panics
    ///
    /// If the numbers are too many or too few, or if there is no such robot.
    pub fn put(&mut self, which: &[usize], places: &[f32], speeds: &[f32]) -> anyhow::Result<()> {
        let Machine {
            places: q,
            speeds: v,
            ..
        } = self.machine;
        assert!(places.len() == which.len() * q && speeds.len() == which.len() * v);
        assert!(which.iter().all(|i| *i < self.count), "no such robot");
        if which.is_empty() {
            return Ok(());
        }
        self.bytes.clear();
        self.bytes.push(b'p');
        self.bytes.extend(u32::try_from(which.len())?.to_le_bytes());
        for i in which {
            self.bytes.extend(u32::try_from(*i)?.to_le_bytes());
        }
        self.tell(&[places, speeds])
    }

    /// All go on for one step, and each motor pulls its joint to one of `goals`, in rad.
    ///
    /// # Errors
    ///
    /// If it is gone.
    ///
    /// # Panics
    ///
    /// If the goals are too many or too few.
    pub fn step(&mut self, goals: &[f32], out: &mut Moved) -> anyhow::Result<()> {
        let Machine {
            places,
            speeds,
            motors,
            feels,
            ..
        } = self.machine;
        assert_eq!(goals.len(), self.count * motors, "one goal for each motor");
        self.bytes.clear();
        self.bytes.push(b's');
        self.tell(&[goals])?;
        self.bytes
            .resize(4 * self.count * (places + speeds + feels), 0);
        self.hears
            .read_exact(&mut self.bytes)
            .context("the simulation is gone")?;
        let (words, _) = self.bytes.as_chunks::<4>();
        let mut numbers = words.iter().map(|word| f32::from_le_bytes(*word));
        for (list, width) in [
            (&mut out.places, places),
            (&mut out.speeds, speeds),
            (&mut out.feet, feels),
        ] {
            list.clear();
            list.extend(numbers.by_ref().take(self.count * width));
        }
        Ok(())
    }

    /// Sends what is in `bytes`, and then these numbers.
    fn tell(&mut self, lists: &[&[f32]]) -> anyhow::Result<()> {
        for x in lists.iter().copied().flatten() {
            self.bytes.extend(x.to_le_bytes());
        }
        let says = self.says.as_mut().context("the simulation is gone")?;
        says.write_all(&self.bytes)
            .context("the simulation is gone")?;
        Ok(says.flush()?)
    }
}

impl Drop for Mujoco {
    fn drop(&mut self) {
        // It ends by itself if nobody talks to it any more.
        drop(self.says.take());
        let _ = self.child.wait();
    }
}
