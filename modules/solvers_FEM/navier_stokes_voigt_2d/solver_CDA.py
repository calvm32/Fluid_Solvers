"""Data assimilation run: same set-up as solver.py, then the twin experiment in cda.py."""
import sys

from .solver import main

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise RuntimeError("Must provide save_dir as argument")
    main(sys.argv[1], cda=True)