"""2D heat equation on a periodic box, with a Fourier spectral method."""
import sys

from modules.solvers_spectral.cda import timestepper_CDA
from modules.solvers_spectral.setup import setup
from modules.solvers_spectral.timesteppers import timestepper
from .make_rhs import make_rhs


def main(save_dir, cda=False):
    run = setup(save_dir, "u")
    equation = make_rhs(run.grid)
    if cda:
        timestepper_CDA(run, equation, is_flow=False)
    else:
        timestepper(run, equation, is_flow=False)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise RuntimeError("Must provide save_dir as argument")
    main(sys.argv[1])
