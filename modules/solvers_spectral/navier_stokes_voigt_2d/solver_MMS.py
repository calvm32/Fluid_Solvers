"""2D Navier-Stokes-Voigt: convergence test with a known exact solution."""
import sys

from modules.solvers_spectral.setup import setup
from modules.solvers_spectral.timesteppers import convergence_test
from .make_rhs import make_rhs


def main(save_dir):
    def setup_run(save_dir, **kwargs):
        return setup(save_dir, "psi", **kwargs)

    def make_equation(run):
        return make_rhs(run.grid, run.nu, run.cfg["alpha"])

    return convergence_test(setup_run, make_equation, save_dir, is_flow=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise RuntimeError("Must provide save_dir as argument")
    main(sys.argv[1])
