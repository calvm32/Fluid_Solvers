"""2D Navier-Stokes-Voigt with continuous data assimilation. The settings come from solver.py."""
import sys

from .solver import main

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise RuntimeError("Must provide save_dir as argument")
    main(sys.argv[1], cda=True)
