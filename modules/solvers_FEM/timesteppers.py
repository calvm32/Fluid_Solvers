from firedrake import *
from mpi4py import MPI
import time
from pathlib import Path
import numpy as np

from .create_timestep_solvers import *
from modules.processing.printoff import iter_info_verbose, text, green
from modules.processing.statistics.pdf_sampler_2d import pdf_sampler_2d
from modules.processing.statistics.structure_funcs_2d import structure_funcs_2d
from modules.processing.post_processing import *
from modules.processing.statistics.MPI_energy_spectra_2d import MPI_energy_spectra_2d
from modules.processing.statistics.FFT_energy_spectra_2d import FFT_energy_spectra_2d
from modules.processing.statistics.probe_sampler import ProbeSampler
from modules.processing.checkpoint import Checkpointer

def timestepper_BDF2(*args, **kwargs):
    """BDF2. Takes the arguments of _time_loop, except theta."""
    return _time_loop(*args, **kwargs)


def timestepper_CN(get_data, Z, dx, ds, t0, T, dt, make_weak_form, theta, sample_xmax, sample_ymax, **kwargs):
    """
    Theta scheme: theta = 0.5 is Crank-Nicolson, theta = 1 is backward Euler.
    Same loop as BDF2, so forces, statistics, probes and checkpoints are the same code.
    """
    return _time_loop(get_data, Z, dx, ds, t0, T, dt, make_weak_form_BDF2=None, make_weak_form_CN=make_weak_form,
                      sample_xmax=sample_xmax, sample_ymax=sample_ymax, theta=theta, **kwargs)


def _time_loop(get_data, Z, dx , ds, t0, T, dt, make_weak_form_BDF2, make_weak_form_CN, sample_xmax, sample_ymax, sample_zmax=None, gamma=None, Re=None,
                alpha=None, bcs=None, nullspace=None, solver_parameters=None, appctx=None, vtkfile_name="Soln", Umax=1, char_length=1, probes=[[6.2, 4, 0]], stats_start=None, sample_every=25,
                checkpoint=False, theta=None):
    """
    The time loop behind timestepper_BDF2 (theta=None) and timestepper_CN (theta given)
    """

    if theta is not None and not 0.5 <= theta <= 1.0:
        raise ValueError(f"theta = {theta}, but it must be between 0.5 (Crank-Nicolson) and 1 (backward Euler)")

    num_steps = int(np.rint((T-t0)/dt))
    is_mixed = isinstance(Z.ufl_element(), MixedElement)
    compute_every = sample_every
    probe_every = 1
    start_sampling = 1000 #10
    write_every = compute_every*20
    plot_data = {}

    if num_steps <= start_sampling:
        start_sampling = 0

    # PDFs and structure functions only use t >= stats_start, so that the
    # start-up transient can be left out. Time series are always recorded.
    if stats_start is None:
        stats_start = t0

    # --------
    # Tracking
    # --------

    energy_list = []
    palinstrophy_list = []
    stream_func_list = []
    enstrophy_list = []
    lift_list = []
    drag_list = []
    lift_voigt_list = []
    drag_voigt_list = []
    every_time_list = []
    all_time_list = []
    values_at_probes = []
    probe_time_list = []
    cpu_time = 0

    if is_mixed:
        v_error_list = []
        p_error_list = []
        div_list = []
    else:
        u_error_list = []
    
    output_file1 = Path("plot_data.npz")
    output_file2 = Path("plot_final_data.npz")

    # -------------
    # Setup problem
    # -------------

    # old and new solutions
    u_older = Function(Z)
    u_old = Function(Z)
    u = Function(Z)
    u_exact = Function(Z)
    u_t = Function(Z)
    stage = Function(Z)   # Crank-Nicolson only: holds the previous stage pressure

    mesh = Z.mesh().meshes[-1] if hasattr(Z.mesh(), "meshes") else Z.mesh()

    base_mesh = mesh.meshes[0]
    markers = getattr(base_mesh.exterior_facets, "unique_markers", [])
    have_interior_body = 6 in markers

    cell = mesh.ufl_cell()
    dim = cell.topological_dimension() if callable(cell.topological_dimension) else cell.topological_dimension
    if dim == 2 and is_mixed:
        pdfs = pdf_sampler_2d(mesh, Z.sub(0), vel_range=2.0*Umax, vort_range=40.0*Umax/char_length)
        struct_func = structure_funcs_2d(
            u_old.sub(0),
            mesh,
            r_max=0.25*min(sample_xmax,sample_ymax),
            nbins=30
        )
    elif dim == 3 and is_mixed:
        pdfs = pdf_sampler_3d(mesh)
        struct_func = structure_funcs_3d(
            u_old.sub(0),
            mesh,
            r_max=0.25*min(sample_xmax,sample_ymax),
            nbins=30
        )

    if is_mixed:
        # interpolate each before the next get_data call, which changes the time in both
        for t_data, w in ((t0 - dt, u_older), (t0, u_old)):
            data = get_data(t_data)
            w.sub(0).interpolate(data["ufl_v0"])  # velocity
            w.sub(1).interpolate(data["ufl_p0"])  # pressure

        # for L2 error
        v_error = 0
        p_error = 0

    else:
        u_old.interpolate(get_data(t0)["ufl_u0"])
        u_older.assign(u_old)

        # for L2 error
        u_error = 0

    # create timestep solvers
    common = dict(bcs=bcs, nullspace=nullspace, solver_parameters=solver_parameters,
                  appctx=appctx, Umax=Umax, char_length=char_length)
    older = u_older if is_mixed else None

    # start with backward Euler: one step for BDF2, two for Crank-Nicolson, which would
    # otherwise keep the oscillations of an initial velocity that does not fit the walls
    start_steps = 1 if theta is None else 2
    solver_start = create_timestep_solver_CN(get_data, Z, dx, ds, u_old, u, make_weak_form_CN, is_mixed,
                                             1.0, gamma, Re, alpha, u_older=older, **common)
    if theta is None:
        solver = create_timestep_solver_BDF2(get_data, Z, dx, ds, u_older, u_old, u, make_weak_form_BDF2, is_mixed,
                                             gamma, Re, alpha, **common)
    else:
        solver = create_timestep_solver_CN(get_data, Z, dx, ds, u_old, u, make_weak_form_CN, is_mixed,
                                           theta, gamma, Re, alpha, u_older=older, **common)

    # e_x and e_y on the body, zero at all other nodes (used for the forces)
    if is_mixed and have_interior_body:
        ext_x, ext_y = Function(Z.sub(0).collapse()), Function(Z.sub(0).collapse())
        DirichletBC(ext_x.function_space(), Constant((1.0, 0.0)), 6).apply(ext_x)
        DirichletBC(ext_y.function_space(), Constant((0.0, 1.0)), 6).apply(ext_y)

    # get energy + report run starting
    energy = sqrt(assemble(inner(u_old.sub(0), u_old.sub(0)) * dx))

    # ------------------------------
    # Probe DOF selection (MPI safe)
    # ------------------------------

    # evaluates the velocity at the probe coordinates themselves
    if is_mixed:
        probe_sampler = ProbeSampler(u.sub(0).function_space(), probes)

    # ---------------------
    # setup stream function
    # ---------------------

    if is_mixed:
        Vpsi = FunctionSpace(mesh, "CG", 1)
        psi = Function(Vpsi)
        phi = TestFunction(Vpsi)
        psi_trial = TrialFunction(Vpsi)

        # L2 projection of curl(u); same degree as the velocity so that
        # grad(omega) (palinstrophy) converges
        Vom = FunctionSpace(mesh, "CG", Z.sub(0).ufl_element().degree())
        omega_f = Function(Vom, name="vorticity")
        om_trial, om_test = TrialFunction(Vom), TestFunction(Vom)
        solver_omega = LinearVariationalSolver(
            LinearVariationalProblem(om_trial*om_test*dx, curl(u_old.sub(0))*om_test*dx, omega_f),
            solver_parameters={"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-10},
        )

        # u = (psi_y, -psi_x)  =>  grad(psi) = (-v, u). Only the bottom wall is
        # pinned (psi = 0); psi on the other boundaries follows from the flow.
        a_psi = inner(grad(psi_trial), grad(phi)) * dx
        v_psi = u_old.sub(0)
        L_psi = inner(as_vector((-v_psi[1], v_psi[0])), grad(phi)) * dx
        bcs_psi = DirichletBC(Vpsi, 0.0, 3)

        problem_psi = LinearVariationalProblem(a_psi, L_psi, psi, bcs=bcs_psi)

        solver_psi = LinearVariationalSolver(
            problem_psi,
            solver_parameters={
                "ksp_type": "cg",
                "pc_type": "hypre",
                "ksp_rtol": 1e-8,
                "ksp_max_it": 500,
            },
        )

    # ------------------
    # Setup timestepping
    # ------------------

    # initialize
    t = t0
    step = 0

    # -------- resume from a checkpoint if there is one --------
    checkpointer = None
    resumed = None
    if is_mixed and checkpoint:
        checkpointer = Checkpointer(
            mesh,
            fields={"u": u, "u_old": u_old, "u_older": u_older, "stage": stage},
            lists={
                "energy": energy_list, "palinstrophy": palinstrophy_list,
                "stream_func": stream_func_list, "enstrophy": enstrophy_list,
                "lift": lift_list, "drag": drag_list,
                "lift_voigt": lift_voigt_list, "drag_voigt": drag_voigt_list,
                "every_time": every_time_list, "all_time": all_time_list,
                "values_at_probes": values_at_probes, "probe_time": probe_time_list,
                "v_error": v_error_list, "p_error": p_error_list, "div": div_list,
            },
            samplers={"pdfs": pdfs, "struct_func": struct_func},
        )
        resumed = checkpointer.load()

    if resumed is not None:
        step, t = resumed
        text(f"*** Resuming from checkpoint at step {step}, t = {t:.6f} ***", spaced=True)
    else:
        all_time_list.append(t0)
        energy_list.append(energy)
        if is_mixed:
            div_list.append(sqrt(assemble(div(u.sub(0))**2 * dx)))

    # initialize VTK
    visfile = VTKFile(f"vis/{vtkfile_name}.pvd", comm=Z.mesh().comm,
                      mode="w" if resumed is None else "a")

    # rename
    if is_mixed:
        u.sub(0).rename("velocity")
        u.sub(1).rename("pressure")

        u.sub(0).assign(u_old.sub(0))
        u.sub(1).assign(u_old.sub(1))

        if resumed is None:
            visfile.write(u.sub(0), u.sub(1), time=t)
    else:
        u.rename("temperature")
        u.assign(u_old)

        visfile.write(u, time=t)

    iter_info_verbose("INITIAL CONDITIONS", f"energy = {energy}", i=0, spaced=True)
    text(f"*** Beginning solve with step size {dt:.6f} ***", spaced=True)
    
    # Use perf_counter instead of process_time for MPI agreement
    start = time.perf_counter()

    # --------------------
    # Perform timestepping
    # --------------------

    while step < num_steps:

        # Perform time-step
        if step < start_steps:
            solver_start(t, dt)
        else:
            solver(t, dt)
        t += dt

        # Crank-Nicolson gives the pressure at t - (1 - theta)*dt. Extrapolate it to t.
        if is_mixed and theta is not None:
            p_new = u.sub(1).copy(deepcopy=True)
            if step >= start_steps:
                spacing = theta if step == start_steps else 1.0
                u.sub(1).assign(p_new + (1.0 - theta)/spacing*(p_new - stage.sub(1)))
            stage.sub(1).assign(p_new)

        # time derivative at t (second order), needed for the forces
        if is_mixed and ((step + 1) % compute_every == 0 or step + 1 == num_steps):
            u_t.assign((1.5*u - 2.0*u_old + 0.5*u_older)/dt)

        u_older.assign(u_old)
        u_old.assign(u)

        if is_mixed:
            div_list.append(sqrt(assemble(div(u.sub(0))**2 * dx)))

        # count steps to print
        step += 1

        # -------
        # logging
        # -------

        # -------- energy --------
        energy = sqrt(assemble(inner(u_old.sub(0), u_old.sub(0)) * dx))
        energy_list.append(energy)
        all_time_list.append(t)

        iter_info_verbose("TIME STEP COMPLETED", f"energy = {energy}", i=step, n=(num_steps))

        # the last step is always sampled, so that short runs report an error too
        if (step % compute_every == 0 and step >= start_sampling) or step == num_steps:
            every_time_list.append(t)
            
            if is_mixed:

                # -------- vorticity = curl(v) --------
                solver_omega.solve()

                # -------- stream --------
                solver_psi.solve()
                stream_func_list.append(sqrt(assemble(inner(psi, psi) * dx)))

                # -------- palinstrophy --------
                palinstrophy_list.append(sqrt(assemble(inner(grad(omega_f), grad(omega_f)) * dx)))

                # -------- enstrophy --------
                enstrophy_list.append(sqrt(assemble(curl(u_old.sub(0))**2 * dx)))
                
                # -------- force coefficients --------
                if have_interior_body:
                    # Force on the body from the momentum residual tested with e_x, e_y
                    # extended into the first layer of cells. For NSV this includes the
                    # stress alpha^2 grad(u_t). It is far more accurate than the surface
                    # integral on a polygonal body.
                    v = u_old.sub(0)
                    p = u_old.sub(1)
                    v_t = u_t.sub(0)

                    nu = Umax*char_length/Re
                    coef = 2.0/(char_length*Umax**2)
                    f_body = get_data(t)["ufl_f"]
                    a2 = alpha**2 if alpha is not None else 0.0

                    for ext, lst in ((ext_x, drag_list), (ext_y, lift_list)):
                        lst.append(-coef*assemble((
                            inner(v_t, ext) + a2*inner(grad(v_t), grad(ext))
                            + inner(dot(v, nabla_grad(v)), ext)
                            + nu*inner(grad(v), grad(ext))
                            + (gamma or 0.0)*div(v)*div(ext)
                            - p*div(ext) - inner(f_body, ext)
                        )*dx))  

                    # Voigt part alone (surface integral; n points into the body).
                    # Subtract it from drag/lift for the pressure + viscous force.
                    if alpha is not None:
                        n = FacetNormal(mesh)
                        traction_v = a2*dot(grad(v_t), n)
                        drag_voigt_list.append(-coef*assemble(traction_v[0]*ds(6)))
                        lift_voigt_list.append(-coef*assemble(traction_v[1]*ds(6)))
                    else:
                        drag_voigt_list.append(0.0)
                        lift_voigt_list.append(0.0)
                        
                else:
                    for lst in (drag_list, lift_list, drag_voigt_list, lift_voigt_list):
                        lst.append(np.nan)

                # -------- compute stats!!! --------
                if t >= stats_start:
                    pdfs.sample_velocity(u_old.sub(0))
                    pdfs.sample_vorticity(omega_f)

                    struct_func.sample(nsamples=20000)
                
            # -------- error --------
            # get data at current time
            data_new = get_data(t)
            
            if is_mixed:
                u_exact.sub(0).interpolate(data_new["ufl_v0"])  # velocity
                u_exact.sub(1).interpolate(data_new["ufl_p0"])  # pressure

                v_error_list.append(sqrt(assemble(inner(u_exact.sub(0) - u.sub(0), u_exact.sub(0) - u.sub(0))*dx)))
                p_error_list.append(sqrt(assemble(inner(grad(u_exact.sub(1)) - grad(u.sub(1)), 
                                    grad(u_exact.sub(1)) - grad(u.sub(1)))*dx)))

            else:
                u_exact.interpolate(data_new["ufl_u0"])  # just velocity

                u_error_list.append(sqrt(assemble(inner(u_exact - u, u_exact - u)*dx)))

        if (step % probe_every == 0) and is_mixed:
            # -------- energy spec probe --------
            probe_time_list.append(t)
            values_at_probes.append(probe_sampler.sample(u.sub(0)))

        if (step % write_every == 0) and step > 0:
            
            if mesh.comm.rank == 0 and is_mixed:
                np.savez(
                    output_file1,

                    # time series
                    all_time=np.array(all_time_list),
                    energy=np.array(energy_list),
                    divergence=np.array(div_list),

                    every_time=np.array(every_time_list),
                    palinstrophy=np.array(palinstrophy_list),
                    stream_func=np.array(stream_func_list),
                    enstrophy=np.array(enstrophy_list),
                    drag=np.array(drag_list),
                    lift=np.array(lift_list),
                    drag_voigt=np.array(drag_voigt_list),
                    lift_voigt=np.array(lift_voigt_list),

                    # probe
                    probes=np.array(probes),
                    probe_time=np.array(probe_time_list),
                    values_at_probes=np.array(values_at_probes)
                )

            elif mesh.comm.rank == 0 and not is_mixed:
                np.savez(
                    output_file1,

                    # time series
                    all_time=np.array(all_time_list),
                    energy=np.array(energy_list),

                    every_time=np.array(every_time_list),
                    palinstrophy=np.array(palinstrophy_list),
                    stream_func=np.array(stream_func_list),
                    enstrophy=np.array(enstrophy_list),
                )

            # -------- solution --------
            if is_mixed:
                visfile.write(u.sub(0), u.sub(1), time=t)
            else:
                visfile.write(u, time=t)

        # -------- checkpoint --------
        if checkpointer is not None and step < num_steps and checkpointer.after_step(step, t):
            green(f"\nTime limit reached: checkpoint saved at step {step} of {num_steps}. "
                  "Run again to continue.", spaced=True)
            raise SystemExit(0)

    # ----------------------------------
    # Report done; find and return error
    # ----------------------------------
    end = time.perf_counter()
    cpu_time = (end - start) / 60

    # synchronize for finalization process
    comm = mesh.comm
    comm.Barrier()
    if is_mixed:
        pdfs.sync()

    if mesh.comm.rank == 0 and is_mixed:
    
        if dim == 2:
            velocity_x_vals, velocity_y_vals, omega_vals = pdfs.finalize()
        elif dim == 3:
            velocity_x_vals, velocity_y_vals, velocity_z_vals, omega_vals = pdfs.finalize()
            
        r_vals, S2 = struct_func.compute()
        
        np.savez(
            output_file2,

            # time series
            all_time=np.array(all_time_list),
            energy=np.array(energy_list),
            divergence=np.array(div_list),

            every_time=np.array(every_time_list),
            palinstrophy=np.array(palinstrophy_list),
            stream_func=np.array(stream_func_list),
            enstrophy=np.array(enstrophy_list),
            drag=np.array(drag_list),
            lift=np.array(lift_list),
            drag_voigt=np.array(drag_voigt_list),
            lift_voigt=np.array(lift_voigt_list),

            # probe
            probes=np.array(probes),
            probe_time=np.array(probe_time_list),
            values_at_probes=np.array(values_at_probes),

            # rest of stats
            velocity_x=np.array(velocity_x_vals),
            velocity_y=np.array(velocity_y_vals),
            velocity_edges=pdfs.vel_edges,
            omega_edges=pdfs.vort_edges,
            omega=np.array(omega_vals),
            r_vals=np.array(r_vals),
            S2=np.array(S2),
            # k_vals=np.array(k_bals),
            # E_k=np.array(E_k),
        )

    elif mesh.comm.rank == 0 and not is_mixed:
        np.savez(
            output_file2,

            # time series
            all_time=np.array(all_time_list),
            energy=np.array(energy_list),

            every_time=np.array(every_time_list),
            palinstrophy=np.array(palinstrophy_list),
            stream_func=np.array(stream_func_list),
            enstrophy=np.array(enstrophy_list),
        )

    # report completed
    green(f"\nCompleted after {cpu_time} minutes", spaced=True)

    if is_mixed:
        return v_error_list, p_error_list
    else:
        return u_error_list
