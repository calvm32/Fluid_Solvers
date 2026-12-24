"""
Continuous data assimilation (Azouani, Olson and Titi) for the spectral solvers, as in solvers_FEM/cda.py.

A reference flow u and an assimilated flow w run side by side. w starts from rest and only sees
the averages of u over boxes of side H_obs, through the term mu*I_H(u - w).
"""
import time

import numpy as np

from modules.processing.post_processing.cda import plot_cda
from modules.processing.printoff import green, iter_info_verbose, text
from .flow import Flow
from .timesteppers import check_step


def timestepper_CDA(run, equation, is_flow=True):
    cfg, grid = run.cfg, run.grid
    t0, T, dt, mu, H_obs, spinup = (cfg[k] for k in ("t0", "T", "dt", "mu", "H_obs", "spinup"))
    if mu*dt > 0.5:
        raise ValueError(f"mu*dt = {mu*dt:.3g}. The nudging term is explicit: keep mu*dt below 0.5.")

    u0_hat = run.exact_hat(t0)
    ref = Flow(equation, run.forcing, u0_hat, run.solver, run.theta)
    w = Flow(equation, run.forcing, np.zeros_like(u0_hat), run.solver, run.theta)

    def nudging():
        """Both flows are predicted at the same time in the same way, so this vanishes once w = u."""
        difference = ref.predicted() - w.predicted()
        if not is_flow:
            return mu*grid.to_hat(grid.box_average(grid.to_grid(difference), H_obs))
        # observe the velocity, then return to the streamfunction: psi = lap^{-1}(v_x - u_y)
        a, b = (grid.to_hat(grid.box_average(c, H_obs)) for c in grid.velocity(difference))
        return -mu*grid.inv_ksq*(1j*grid.kx*b - 1j*grid.ky*a)

    def size(u):
        return grid.norm(grid.velocity_hat(u) if is_flow else u)

    times, errors, rel_errors = [], [], []

    def record(t):
        times.append(t)
        errors.append(size(ref.u - w.u))
        rel_errors.append(errors[-1]/size(ref.u))

    num_steps = int(np.rint((T - t0)/dt))
    num_spinup = int(np.rint(spinup/dt))
    text(f"*** CDA: mu = {mu}, H = {H_obs}, nudging starts after {num_spinup} steps ***", spaced=True)
    start = time.perf_counter()

    for step in range(1, num_steps + 1):
        t = t0 + (step - 1)*dt
        assimilate = step > num_spinup
        if step == num_spinup + 1:
            record(t)
        if assimilate:
            w.nudge = nudging()
        ref.step(t, dt)
        check_step(ref, step, size(ref.u))
        if assimilate:
            w.step(t, dt)
            record(t + dt)
        msg = f"relative error = {rel_errors[-1]:.3e}" if rel_errors else "reference spin-up"
        iter_info_verbose("TIME STEP COMPLETED", msg, i=step, n=num_steps)

    np.savez(run.out_dir/"cda_data.npz", time=times, error=errors, rel_error=rel_errors,
             mu=mu, H_obs=H_obs, spinup=spinup)
    plot_cda(times, rel_errors, mu, H_obs, run.out_dir/"plots")
    green(f"\nCompleted after {(time.perf_counter() - start)/60} minutes", spaced=True)
    return times, rel_errors
