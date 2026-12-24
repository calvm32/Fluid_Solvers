"""2D Navier-Stokes on a periodic box, with a Fourier spectral method."""
import sys

from modules.solvers_spectral.cda import timestepper_CDA
from modules.solvers_spectral.setup import setup
from modules.solvers_spectral.timesteppers import timestepper
from .make_rhs import make_rhs


def main(save_dir, cda=False):
    run = setup(save_dir, "psi")
    equation = make_rhs(run.grid, run.nu)
    if cda:
        timestepper_CDA(run, equation, is_flow=True)
    else:
        timestepper(run, equation, is_flow=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise RuntimeError("Must provide save_dir as argument")
    main(sys.argv[1])
