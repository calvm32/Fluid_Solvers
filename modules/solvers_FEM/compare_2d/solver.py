import sys
import time
from pathlib import Path

import numpy as np
from firedrake import *

from modules.processing.post_processing.compare import plot_comparison
from modules.processing.printoff import green, iter_info_verbose, text
from modules.solvers_FEM.flow import Flow
from modules.solvers_FEM.navier_stokes_2d import make_weak_form as nse
from modules.solvers_FEM.navier_stokes_voigt_2d import make_weak_form as nsv


def compare_alphas(get_data, Z, dx, ds, t0, T, dt, alphas, gamma, Re, theta=None, sample_every=25, out_dir=".", **kwargs):
    """
    Relative L2 difference of velocity and vorticity between NSE and NSV, for each alpha,
    with BDF2 (theta=None) or Crank-Nicolson (theta given).
    kwargs go to the time-step solvers (bcs, nullspace, solver_parameters, appctx, Umax, char_length).
    """
    alphas = np.sort(np.array(alphas, dtype=float))
    if len(alphas) < 2 or alphas[0] <= 0:
        raise ValueError("alphas must hold at least two values, all above 0")

    nse_forms = (nse.make_weak_form_BDF2, nse.make_weak_form_CN)
    nsv_forms = (nsv.make_weak_form_BDF2, nsv.make_weak_form_CN)
    reference = Flow(Z, dx, ds, get_data, nse_forms, (gamma, Re, None, kwargs), theta=theta)
    flows = [Flow(Z, dx, ds, get_data, nsv_forms, (gamma, Re, a, kwargs), theta=theta) for a in alphas]

    for flow in [reference] + flows:
        flow.set_initial(get_data(t0))

    # the forms are built once, and assembled again at every sample
    u = reference.velocity
    sizes = inner(u, u)*dx, curl(u)**2*dx
    differences = [(inner(w.velocity - u, w.velocity - u)*dx, curl(w.velocity - u)**2*dx)
                   for w in flows]

    times, velocity, vorticity = [], [], []
    num_steps = int(np.rint((T - t0)/dt))
    text(f"*** Comparing NSE with NSV for alpha = {alphas.tolist()} ***", spaced=True)
    start = time.perf_counter()

    for step in range(1, num_steps + 1):
        t = t0 + (step - 1)*dt
        for flow in [reference] + flows:
            flow.step(t, dt)

        if step % sample_every == 0 or step == num_steps:
            size_u, size_w = (float(assemble(form)) for form in sizes)
            times.append(t + dt)
            velocity.append([np.sqrt(float(assemble(du))/size_u) for du, _ in differences])
            vorticity.append([np.sqrt(float(assemble(dw))/size_w) for _, dw in differences])
            iter_info_verbose("TIME STEP COMPLETED", f"difference from {velocity[-1][0]:.2e} to {velocity[-1][-1]:.2e}",
                              i=step, n=num_steps)

    times, velocity, vorticity = np.array(times), np.array(velocity), np.array(vorticity)
    if Z.mesh().comm.rank == 0:
        out_dir = Path(out_dir)
        np.savez(out_dir / "compare_data.npz", time=times, alpha=alphas, velocity=velocity, vorticity=vorticity)
        plot_comparison(times, alphas, velocity, vorticity, out_dir / "plots")
    green(f"\nCompleted after {(time.perf_counter() - start)/60} minutes", spaced=True)
    return times, alphas, velocity, vorticity


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise RuntimeError("Must provide save_dir as argument")

    # mesh, boundary conditions and settings come from the normal NSE solver
    from modules.solvers_FEM.navier_stokes_2d.solver import main
    main(sys.argv[1], compare=True)