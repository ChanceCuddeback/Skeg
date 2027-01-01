/// What came out of one step in all worlds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    /// What each robot sees now, one after the other. Those that ended have started again already, so this is what they see after that.
    pub seen: Vec<f32>,
    /// What is really true about each of them now, as far as it matters for what will come.
    pub known: Vec<f32>,
    /// The same at the end of their step, before any of them started again.
    pub last: Vec<f32>,
    /// How good the step was.
    pub rewards: Vec<f32>,
    /// It failed, or it reached its goal. Nothing comes after that.
    pub ended: Vec<bool>,
    /// Its time is up, although it could have gone on.
    pub cut: Vec<bool>,
}

/// Many worlds that do not know of each other, with the same kind of robot in each. They all take a step at once.
///
/// **A robot only sees what its own sensors say.** The teacher may know more, for example how fast the robot really moves. It only judges, and nobody needs it after the lessons. (Asymmetric actor and critic.)
///
/// Who ends starts again within the same step, so nobody has to wait. (A vectorized environment with automatic reset.)
pub trait Worlds {
    /// How many there are.
    fn count(&self) -> usize;
    /// How many numbers each robot sees.
    fn sees(&self) -> usize;
    /// How many numbers the teacher knows about each robot.
    fn knows(&self) -> usize;
    /// How many numbers each robot answers with.
    fn does(&self) -> usize;

    /// All start again. This is what they see, one after the other, and what the teacher knows.
    ///
    /// # Errors
    ///
    /// If a simulation that runs elsewhere is gone.
    fn start(&mut self) -> anyhow::Result<[Vec<f32>; 2]>;

    /// All do something. `actions` has the numbers of one robot after the other.
    ///
    /// # Errors
    ///
    /// If a simulation that runs elsewhere is gone.
    fn step(&mut self, actions: &[f32], out: &mut Batch) -> anyhow::Result<()>;
}
