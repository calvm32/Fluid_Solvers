"""Everything that the spectral solvers read from a save directory."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from modules.processing.config_setup import load_run_configs, load_run_numpy
from modules.processing.printoff import COMM_WORLD
from .grid import Grid


def setup(save_dir, unknown, Nx=None, Ny=None):
    """
    Settings, grid, initial condition and forcing of a run.

    unknown    "psi" (streamfunction) for flows, "u" (temperature) for the heat equation
    Nx, Ny     replace the values in the settings (used by convergence tests)
    """
    if COMM_WORLD.size > 1:
        raise RuntimeError("The spectral solvers use one process. Run them without --np.")

    cfg, _ = load_run_configs(save_dir)
    grid = Grid(cfg["L"], cfg["H"], Nx or cfg["Nx"], Ny or cfg["Ny"])
    names = {"L": grid.L, "H": grid.H}

    if unknown == "psi":
        # same definition as in the FEM solvers: nu = Umax*char_length/Re
        names.update(Re=cfg["Re"], alpha=cfg.get("alpha", 0.0), nu=np.nan)
        expressions = load_run_numpy(save_dir, names)
        psi0_hat = grid.to_hat(expressions["numpy_psi0"](grid.X, grid.Y, cfg["t0"]))
        Umax = cfg.get("Umax") or float(np.sqrt((grid.velocity(psi0_hat)**2).sum(axis=0)).max())
        if Umax == 0.0:
            raise ValueError("The flow starts from rest. Set Umax in user_settings.yaml: nu = Umax*char_length/Re")
        names["nu"] = Umax*cfg["char_length"]/cfg["Re"]
    else:
        Umax = None

    expressions = load_run_numpy(save_dir, names)

    def exact_hat(t):
        return grid.to_hat(expressions[f"numpy_{unknown}0"](grid.X, grid.Y, t))

    last = {}

    def forcing(t):
        if t not in last:
            last.clear()
            last[t] = grid.to_hat(expressions["numpy_f"](grid.X, grid.Y, t))
        return last[t]

    return SimpleNamespace(cfg=cfg, grid=grid, expressions=expressions, exact_hat=exact_hat, forcing=forcing,
                           Umax=Umax, nu=names.get("nu"), out_dir=Path(save_dir), solver=cfg["solver"], theta=cfg["theta"])
