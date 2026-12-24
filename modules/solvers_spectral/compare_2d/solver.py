"""Relative L2 difference between NSE and NSV for several alpha, as in solvers_FEM/compare_2d."""
import sys
import time

import numpy as np

from modules.processing.post_processing.compare import plot_comparison
from modules.processing.printoff import green, iter_info_verbose, text
from modules.solvers_spectral.flow import Flow
from modules.solvers_spectral.navier_stokes_2d.make_rhs import make_rhs as make_rhs_nse
from modules.solvers_spectral.navier_stokes_voigt_2d.make_rhs import make_rhs as make_rhs_nsv
from modules.solvers_spectral.setup import setup
from modules.solvers_spectral.timesteppers import check_step, warn_if_dt_is_large


def main(save_dir):
    run = setup(save_dir, "psi")
    cfg, grid = run.cfg, run.grid
    t0, T, dt, sample_every = cfg["t0"], cfg["T"], cfg["dt"], cfg["sample_every"]
    alphas = np.sort(np.array(cfg["alphas"], dtype=float))
    if len(alphas) < 2 or alphas[0] <= 0:
        raise ValueError("alphas must hold at least two values, all above 0")

    # every flow starts from the same field and sees the same forcing
    psi0 = run.exact_hat(t0)
    equations = [make_rhs_nse(grid, run.nu)] + [make_rhs_nsv(grid, run.nu, a) for a in alphas]
    flows = [Flow(e, run.forcing, psi0, run.solver, run.theta) for e in equations]
    warn_if_dt_is_large(grid, psi0, dt)

    def velocity_norm(psi_hat):
        return grid.norm(grid.velocity_hat(psi_hat))

    def vorticity_norm(psi_hat):
        return grid.norm(grid.ksq*psi_hat)

    times, velocity, vorticity = [], [], []
    num_steps = int(np.rint((T - t0)/dt))
    text(f"*** Comparing NSE with NSV for alpha = {alphas.tolist()} ***", spaced=True)
    start = time.perf_counter()

    for step in range(1, num_steps + 1):
        for flow in flows:
            flow.step(t0 + (step - 1)*dt, dt)

        if step % sample_every == 0 or step == num_steps:
            nse, nsv = flows[0].u, [flow.u for flow in flows[1:]]
            for u in [nse] + nsv:
                check_step(flows[0], step, velocity_norm(u))
            times.append(t0 + step*dt)
            velocity.append([velocity_norm(u - nse)/velocity_norm(nse) for u in nsv])
            vorticity.append([vorticity_norm(u - nse)/vorticity_norm(nse) for u in nsv])
            iter_info_verbose("TIME STEP COMPLETED", f"difference from {velocity[-1][0]:.2e} to {velocity[-1][-1]:.2e}",
                              i=step, n=num_steps)

    times, velocity, vorticity = np.array(times), np.array(velocity), np.array(vorticity)
    np.savez(run.out_dir/"compare_data.npz", time=times, alpha=alphas, velocity=velocity, vorticity=vorticity)
    plot_comparison(times, alphas, velocity, vorticity, run.out_dir/"plots")
    green(f"\nCompleted after {(time.perf_counter() - start)/60} minutes", spaced=True)
    return times, alphas, velocity, vorticity


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise RuntimeError("Must provide save_dir as argument")
    main(sys.argv[1])
