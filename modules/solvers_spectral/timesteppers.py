"""The time loop of the spectral solvers. Same samples, output files and checkpoints as the FEM time loop."""
import time

import matplotlib.pyplot as plt
import numpy as np

from modules.processing.post_processing.heat import plot_heat
from modules.processing.post_processing.ns import plot_nse
from modules.processing.post_processing.spectral import plot_flow_balance
from modules.processing.printoff import green, iter_info_verbose, text
from .flow import Flow
from .output import Animation, Checkpointer, ParaviewFile
from .statistics import FlowStatistics


def check_step(flow, step, size):
    if not np.isfinite(size):
        raise RuntimeError(f"The solution blew up at step {step}. Use a smaller dt.")


def warn_if_dt_is_large(grid, u_hat, dt):
    """Advection is explicit, so dt is limited by the time to cross one grid cell."""
    u, v = np.abs(grid.velocity(u_hat))
    cfl = dt*float((u/grid.dx + v/grid.dy).max())
    if cfl > 0.5:
        text(f"WARNING: the flow crosses {cfl:.2f} grid cells per step. Keep this below about 0.5: "
             f"use dt <= {0.5*dt/cfl:.2g}", spaced=True)


def timestepper(run, equation, is_flow=True, alpha=0.0):
    """Advance one solution from t0 to T, and write statistics, plots, ParaView files and checkpoints."""
    cfg, grid = run.cfg, run.grid
    t0, T, dt = cfg["t0"], cfg["T"], cfg["dt"]
    num_steps = int(np.rint((T - t0)/dt))
    sample_every = cfg.get("sample_every", 25)
    write_every = 20*sample_every
    start_sampling = 1000 if num_steps > 1000 else 0
    stats_start = cfg.get("stats_start")
    stats_start = t0 if stats_start is None else stats_start

    flow = Flow(equation, run.forcing, run.exact_hat(t0), run.solver, run.theta)
    names = ["all_time", "energy", "every_time"]
    if is_flow:
        names += ["divergence", "palinstrophy", "stream_func", "enstrophy", "probe_time", "values_at_probes"]
        stats = FlowStatistics(grid)
        probes = [list(map(float, p)) for p in cfg["probes"]]
        sample_probes = grid.probe_sampler(probes)
        warn_if_dt_is_large(grid, flow.u, dt)
    series = {name: [] for name in names}

    def norm_of_solution():
        """|u| for a flow, |temperature| for the heat equation. The FEM solvers call it energy too."""
        return grid.norm(grid.velocity_hat(flow.u) if is_flow else flow.u)

    def record_step(t):
        series["all_time"].append(t)
        series["energy"].append(norm_of_solution())
        if is_flow:
            u_hat, v_hat = grid.velocity_hat(flow.u)
            series["divergence"].append(grid.norm(1j*grid.kx*u_hat + 1j*grid.ky*v_hat))

    def record_sample(t):
        series["every_time"].append(t)
        if is_flow:
            w_hat = -grid.ksq*flow.u
            series["enstrophy"].append(grid.norm(w_hat))
            series["palinstrophy"].append(grid.norm(np.sqrt(grid.ksq)*w_hat))
            series["stream_func"].append(grid.norm(flow.u*(grid.ksq > 0)))
            if t >= stats_start:
                stats.sample(flow.u)

    def picture():
        return grid.to_grid(-grid.ksq*flow.u if is_flow else flow.u)

    def write_fields(t):
        if is_flow:
            vis.write(t, velocity=grid.velocity(flow.u), vorticity=picture())
        else:
            vis.write(t, temperature=picture())

    def save(path):
        data = {name: np.array(values) for name, values in series.items()}
        if is_flow:
            nan = np.full(len(series["every_time"]), np.nan)    # no body, so no forces
            data.update(drag=nan, lift=nan, drag_voigt=nan, lift_voigt=nan, probes=np.array(probes),
                        nu=run.nu, alpha=alpha, **stats.results())
        np.savez(path, **data)

    # -------- start, or resume from a checkpoint --------
    animation = Animation(grid, num_steps)
    checkpointer = Checkpointer(dict(L=grid.L, H=grid.H, Nx=grid.Nx, Ny=grid.Ny, dt=dt, solver=run.solver))
    saved = checkpointer.load()
    if saved is not None:
        step, t = saved["step"], saved["t"]
        flow.restore(saved["flow"])
        series.update(saved["series"])
        animation.frames = saved["frames"]
        if is_flow:
            stats.restore(saved["stats"])
        vis = ParaviewFile(grid, entries=saved["vis"])
        text(f"*** Resuming from checkpoint at step {step}, t = {t:.6f} ***", spaced=True)
    else:
        step, t = 0, t0
        vis = ParaviewFile(grid)
        record_step(t0)
        animation.add(0, t0, picture())
        write_fields(t0)

    def get_state():
        return dict(step=step, t=t, flow=flow.state(), series=series, frames=animation.frames, vis=vis.entries,
                    stats=stats.state() if is_flow else None)

    text(f"*** Beginning solve with {run.solver}, {grid.Nx} x {grid.Ny} points, step size {dt:.6f} ***", spaced=True)
    start = time.perf_counter()

    # -------- time stepping --------
    while step < num_steps:
        flow.step(t, dt)
        step += 1
        t = t0 + step*dt

        record_step(t)
        energy = series["energy"][-1]
        check_step(flow, step, energy)
        iter_info_verbose("TIME STEP COMPLETED", f"energy = {energy}", i=step, n=num_steps)

        if (step % sample_every == 0 and step >= start_sampling) or step == num_steps:
            record_sample(t)
        if is_flow:
            series["probe_time"].append(t)
            series["values_at_probes"].append(sample_probes(grid.velocity_hat(flow.u)).T)
        if step % animation.every == 0:
            animation.add(step, t, picture())
        if step % write_every == 0:
            save("plot_data.npz")
            write_fields(t)

        if step < num_steps and checkpointer.after_step(get_state):
            green(f"\nTime limit reached: checkpoint saved at step {step} of {num_steps}. "
                  "Run again to continue.", spaced=True)
            raise SystemExit(0)

    # -------- results --------
    minutes = (time.perf_counter() - start)/60
    save("plot_final_data.npz")
    if is_flow:
        plot_nse("plot_final_data.npz")
        plot_flow_balance("plot_final_data.npz")
        animation.save("plots/vorticity.gif", "vorticity")
    else:
        plot_heat("plot_final_data.npz")
        animation.save("plots/temperature.gif", "temperature")
    green(f"\nCompleted after {minutes} minutes", spaced=True)


def convergence_test(setup_run, make_equation, save_dir, is_flow=True):
    """
    Compare with the exact solution at T: on finer and finer grids, and with smaller and smaller dt.
    On the grids the error should drop to the time error at once. In dt it should fall with
    order 4 for RK4, 2 for BDF2 and 2 for CN with theta = 0.5.
    """
    def error(run, dt):
        cfg, grid = run.cfg, run.grid
        steps = max(int(np.rint((cfg["T"] - cfg["t0"])/dt)), 1)
        dt = (cfg["T"] - cfg["t0"])/steps
        flow = Flow(make_equation(run), run.forcing, run.exact_hat(cfg["t0"]), run.solver, run.theta)
        for n in range(steps):
            flow.step(cfg["t0"] + n*dt, dt)
        check_step(flow, steps, grid.norm(flow.u))
        # on the grid, so that modes that a coarse grid cannot hold count as an error
        name = "numpy_psi0" if is_flow else "numpy_u0"
        difference = grid.to_grid(flow.u) - run.expressions[name](grid.X, grid.Y, cfg["T"])
        return dt, float(np.sqrt(np.sum(difference**2)*grid.dx*grid.dy))

    first = setup_run(save_dir)
    unknown = "streamfunction" if is_flow else "temperature"
    dt, Nx, Ny = first.cfg["dt"], first.grid.Nx, first.grid.Ny

    sizes, space = [], []
    for factor in (8, 4, 2, 1):
        run = setup_run(save_dir, Nx=Nx//factor, Ny=Ny//factor)
        sizes.append(run.grid.Nx)
        space.append(error(run, dt)[1])
        green(f"{run.grid.Nx} x {run.grid.Ny} points, dt = {dt:g}: L2 error ({unknown}) = {space[-1]:0.8e}")

    steps, times = [], []
    for factor in (8, 4, 2, 1):
        used, e = error(first, factor*dt)
        steps.append(used)
        times.append(e)
        order = f", order {np.log(times[-2]/e)/np.log(steps[-2]/used):.2f}" if len(times) > 1 else ""
        green(f"dt = {used:g}: L2 error ({unknown}) = {e:0.8e}{order}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    left.semilogy(sizes, space, "-o")
    left.set_xlabel("grid points in x")
    left.set_title(f"Finer grids, dt = {dt:g}")
    right.loglog(steps, times, "-o")
    right.set_xlabel("dt")
    right.set_title(f"Smaller time steps, {first.solver}")
    for ax in (left, right):
        ax.set_ylabel(rf"$L^2$ error of the {unknown}")
        ax.grid(True, which="both")
    (run.out_dir/"plots").mkdir(exist_ok=True)
    fig.savefig(run.out_dir/"plots"/"MMS_convergence_plot.png", dpi=200)
    plt.close(fig)
    return sizes, space, steps, times
