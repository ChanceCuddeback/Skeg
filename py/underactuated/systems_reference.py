"""The derivatives of the model systems according to Drake, at random states."""
import numpy as np
from common import Answers
from pydrake.all import MultibodyPlant, Parser
from pydrake.examples import AcrobotPlant, PendulumPlant, VanDerPolOscillator
from underactuated import ConfigureParser
from underactuated.quadrotor2d import Quadrotor2D

rng = np.random.default_rng(1)
answers = Answers("systems", __file__)


def cart_pole():
    plant = MultibodyPlant(0.0)
    parser = Parser(plant)
    ConfigureParser(parser)
    parser.AddModelsFromUrl("package://underactuated/models/cartpole.urdf")
    plant.Finalize()
    return plant


def sample(name, plant, n, m, port=0):
    context = plant.CreateDefaultContext()
    for i in range(5):
        x, u = rng.uniform(-3, 3, n), rng.uniform(-4, 4, m)
        if m:
            plant.get_input_port(port).FixValue(context, u)
        context.SetContinuousState(x)
        answers[f"{name}{i}.x"] = x
        answers[f"{name}{i}.u"] = u if m else [0.0]
        answers[f"{name}{i}.rates"] = plant.EvalTimeDerivatives(context).CopyToVector()


sample("pendulum", PendulumPlant(), 2, 1)
sample("acrobot", AcrobotPlant(), 4, 1)
plant = cart_pole()
sample("cart_pole", plant, 4, 1, plant.get_actuation_input_port().get_index())
sample("quadrotor", Quadrotor2D(), 6, 2)
sample("van_der_pol", VanDerPolOscillator(), 2, 0)
answers.save()
