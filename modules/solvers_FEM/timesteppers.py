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

def timestepper_CN(get_data, Z, dx , ds, t0, T, dt, make_weak_form, theta, sample_xmax, sample_ymax, sample_zmax=None, gamma=None, Re=None, alpha=None,
                bcs=None, nullspace=None, solver_parameters=None, appctx=None, vtkfile_name="Soln", Umax=1, char_length=1, probes=[[6.2, 4, 0]]):
    """
    Crank-Nicolson theta-scheme timestepper for velocity or velocity x pressure function spaces
    """

    num_steps = int(np.rint((T-t0)/dt))
    is_mixed = isinstance(Z.ufl_element(), MixedElement)
    compute_every = 5
    probe_every = 1
    start_sampling = 10
    write_every = compute_every*20

    if num_steps <= start_sampling:
        start_sampling = 0

    # --------
    # Tracking
    # --------

    energy_list = []
    palinstrophy_list = []
    stream_func_list = []
    enstrophy_list = []
    lift_list = []
    drag_list = []
    every_time_list = []
    all_time_list = []
    values_at_probes = []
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
    u_old = Function(Z)
    u = Function(Z)
    u_exact = Function(Z)

    mesh = Z.mesh().meshes[-1] if hasattr(Z.mesh(), "meshes") else Z.mesh()
    
    base_mesh = mesh.meshes[0]
    markers = getattr(base_mesh.exterior_facets, "unique_markers", [])
    have_interior_body = 6 in markers

    cell = mesh.ufl_cell()
    dim = cell.topological_dimension() if callable(cell.topological_dimension) else cell.topological_dimension
    if dim == 2:
        pdfs = pdf_sampler_2d(mesh)
        struct_func = structure_funcs_2d(
            u_old.sub(0),
            mesh,
            r_max=0.25*min(sample_xmax,sample_ymax),
            nbins=30
        )
    elif dim == 3:
        pdfs = pdf_sampler_3d(mesh)
        struct_func = structure_funcs_3d(
            u_old.sub(0),
            mesh,
            r_max=0.25*min(sample_xmax,sample_ymax),
            nbins=30
        )

    data_new0 = get_data(t0) # get the functions at initial time

    if is_mixed:
        u_old.sub(0).interpolate(data_new0["ufl_v0"])  # velocity
        u_old.sub(1).interpolate(data_new0["ufl_p0"])  # pressure

        # for L2 error
        v_error = 0
        p_error = 0

    else:
        u_old.interpolate(data_new0["ufl_u0"])  # just velocity

        # for L2 error
        u_error = 0

    # create timestep solver
    solver = create_timestep_solver_CN(get_data, Z, dx , ds, u_old, u,
                                    make_weak_form, is_mixed, theta, gamma, Re, alpha, 
                                    bcs=bcs, nullspace=nullspace,
                                    solver_parameters=solver_parameters, appctx=appctx,
                                    Umax=Umax, char_length=char_length)

    # get energy + report run starting
    energy = sqrt(assemble(inner(u_old.sub(0), u_old.sub(0)) * dx))

    # ------------------------------
    # Probe DOF selection (MPI safe)
    # ------------------------------

    # velocity function
    u_vel = u.sub(0)
    comm = mesh.comm

    # mesh coordinates (nodal positions)
    if hasattr(mesh, 'coordinates'):
        coords = mesh.coordinates.dat.data_ro
    elif hasattr(mesh, 'meshes'):
        coords = mesh.meshes[0].coordinates.dat.data_ro
    else:
        raise AttributeError(f"Cannot extract coordinates from mesh of type {type(mesh)}").copy()  # shape (num_local_nodes, 2)

    probe_dofs = []
    for probe in probes:

        target = np.asarray(probe[:dim])
        local_distances = np.linalg.norm(coords - target, axis=1)

        local_min_index = np.argmin(local_distances)
        local_min_dist = local_distances[local_min_index]

        global_min_dist = comm.allreduce(local_min_dist, op=MPI.MIN)

        if np.isclose(local_min_dist, global_min_dist):
            probe_dof = local_min_index
        else:
            probe_dof = -1

        probe_dofs.append(probe_dof)

    # ---------------------
    # setup stream function
    # ---------------------

    if is_mixed:
        Vpsi = FunctionSpace(mesh, "CG", 1)
        psi = Function(Vpsi)
        phi = TestFunction(Vpsi)
        psi_trial = TrialFunction(Vpsi)

        omega_f = Function(Vpsi, name="vorticity")

        a_psi = inner(grad(psi_trial), grad(phi)) * dx
        L_psi = omega_f * phi * dx

        bcs_psi = DirichletBC(Vpsi, 0.0, "on_boundary")

        problem_psi = LinearVariationalProblem(a_psi, L_psi, psi, bcs=bcs_psi)

        solver_psi = LinearVariationalSolver(
            problem_psi,
            solver_parameters={
                "ksp_type": "cg",
                "pc_type": "hypre",
                "ksp_rtol": 1e-8,
                "ksp_max_it": 50,
            },
        )

    # ------------------
    # Setup timestepping
    # ------------------

    # initialize
    t = t0
    step = 0

    all_time_list.append(t0)
    energy_list.append(energy)
    if is_mixed:
        div_list.append(sqrt(assemble(div(u.sub(0))**2 * dx)))

    # initialize VTK
    visfile = VTKFile(f"vis/{vtkfile_name}.pvd", comm=Z.mesh().comm)

    # rename
    if is_mixed:
        u.sub(0).rename("velocity")
        u.sub(1).rename("pressure")

        u.sub(0).assign(u_old.sub(0))
        u.sub(1).assign(u_old.sub(1))

        visfile.write(u.sub(0), u.sub(1), time=t)
    else:
        u.rename("temperature")
        u.assign(u_old)

        visfile.write(u, time=t)

    # --------------------
    # Perform timestepping
    # --------------------

    iter_info_verbose("INITIAL CONDITIONS", f"energy = {energy:.16f}", i=0, spaced=True)
    text(f"*** Beginning solve with step size {dt:.6f} ***", spaced=True)
    
    # Use perf_counter instead of process_time for MPI agreement
    start = time.perf_counter()

    while step < num_steps:

        # Perform time-step
        solver(t, dt)
        t += dt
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

        if (step % compute_every == 0) and (step >= start_sampling):
            every_time_list.append(t)
            
            if is_mixed:

                # -------- vorticity = curl(v) --------
                omega = curl(u_old.sub(0))
                omega_f.interpolate(omega)

                # -------- stream --------
                solver_psi.solve()
                stream_func_list.append(sqrt(assemble(inner(psi, psi) * dx)))

                # -------- palinstrophy --------
                palinstrophy_list.append(sqrt(assemble(inner(grad(omega_f), grad(omega_f)) * dx)))

                # -------- enstrophy --------
                enstrophy_list.append(sqrt(assemble(inner(omega_f, omega_f) * dx)))

                # -------- force coefficients --------
                if have_interior_body:
                    n = FacetNormal(mesh)
                    tan_n = as_vector((-n[1], n[0]))

                    v = u_old.sub(0)
                    p = u_old.sub(1)

                    v_dt_tangent = dot(grad(dot(v, tan_n)), n) # velocity derivative in tangent direction

                    nu = Umax*char_length/Re

                    Cd = (2.0/(char_length*Umax**2) * assemble((nu*v_dt_tangent*n[1] - p*n[0]) * ds(6)))
                    Cl = (-2.0/(char_length*Umax**2) * assemble((nu*v_dt_tangent*n[0] + p*n[1]) * ds(6)))

                    drag_list.append(Cd)
                    lift_list.append(Cl)
                else:
                    drag_list.append(np.nan)
                    lift_list.append(np.nan)

                # -------- compute stats!!! --------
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
        
        if (step % probe_every == 1) and is_mixed:

                # -------- energy spec probe --------
                comm = u.sub(0).function_space().mesh().comm
                local_val = np.zeros(2)

                values = []
                for probe_dof in probe_dofs:

                    if probe_dof != -1:
                        local_val[:] = u.sub(0).dat.data_ro[probe_dof]

                    global_val = comm.allreduce(local_val, op=MPI.SUM)

                    if dim == 2:
                        ux, uy = global_val
                        values.append([ux, uy])
                    elif dim == 3:
                        ux, uy, uz = global_val
                        values.append([ux, uy, uz])

                values_at_probes.append(values)
            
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

                    # probe
                    probes=np.array(probes),
                    values_at_probes=np.array(values_at_probes)
                )

            elif mesh.comm.rank == 0:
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

    # ---------------
    # plot everything
    # ---------------

    if is_mixed:
        plot_nse()
    else:
        plot_heat()

    # ----------------------------------
    # Report done; find and return error
    # ----------------------------------

    end = time.perf_counter()
    cpu_time = (end - start) / 60

    # synchronize for finalization process
    comm = mesh.comm
    comm.Barrier()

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

            # probe
            probes=np.array(probes),
            values_at_probes=np.array(values_at_probes),

            # rest of stats
            velocity_x=np.array(velocity_x_vals),
            velocity_y=np.array(velocity_y_vals),
            omega=np.array(omega_vals),
            r_vals=np.array(r_vals),
            S2=np.array(S2),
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


# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========


def timestepper_BDF2(get_data, Z, dx , ds, t0, T, dt, make_weak_form_BDF2, make_weak_form_CN, sample_xmax, sample_ymax, sample_zmax=None, gamma=None, Re=None,
                alpha=None, bcs=None, nullspace=None, solver_parameters=None, appctx=None, vtkfile_name="Soln", Umax=1, char_length=1, 
                probes=[[6.2, 4, 0]], stats_start=None, sample_every=25, checkpoint=False):
    """
    BDF2 timestepper for velocity or velocity x pressure function spaces
    """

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

    data_old = get_data(t0)
    data_older = get_data(t0 - dt)
    if is_mixed:
        u_old.sub(0).interpolate(data_old["ufl_v0"])  # velocity
        u_old.sub(1).interpolate(data_old["ufl_p0"])  # pressure

        u_older.sub(0).interpolate(data_older["ufl_v0"])  # velocity
        u_older.sub(1).interpolate(data_older["ufl_p0"])  # pressure

        # for L2 error
        v_error = 0
        p_error = 0

    else:
        u_old.interpolate(data_old["ufl_u0"])  # just velocity
        u_older.assign(u_old)

        # for L2 error
        u_error = 0

    # create timestep solvers
    solver_CN = create_timestep_solver_CN(get_data, Z, dx , ds, u_old, u,
                                    make_weak_form_CN, is_mixed, 0, gamma, Re, alpha, 
                                    bcs=bcs, nullspace=nullspace,
                                    solver_parameters=solver_parameters, appctx=appctx,
                                    Umax=Umax, char_length=char_length)
    solver = create_timestep_solver_BDF2(get_data, Z, dx , ds, u_older, u_old, u,
                                    make_weak_form_BDF2, is_mixed, gamma, Re, alpha, 
                                    bcs=bcs, nullspace=nullspace,
                                    solver_parameters=solver_parameters, appctx=appctx,
                                    Umax=Umax, char_length=char_length)
    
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
            fields={"u": u, "u_old": u_old, "u_older": u_older},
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
        if step == 0:
            solver_CN(t, dt)
        else:
            solver(t,dt)
        t += dt

        # BDF2 time derivative, needed for the forces
        if is_mixed and (step + 1) % compute_every == 0:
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

        if (step % compute_every == 0) and (step >= start_sampling):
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
        

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========


def timestepper_BDF2_compare(get_data, Z, dx , ds, t0, T, dt, make_weak_form_NSE_BDF2, make_weak_form_NSV_BDF2, 
                make_weak_form_NSE_CN, make_weak_form_NSV_CN, sample_xmax, sample_ymax, sample_zmax=None, gamma=None, Re=None,
                alpha=None, bcs=None, nullspace=None, solver_parameters=None, appctx=None, vtkfile_name="Soln", Umax=1, char_length=1, probes=[[6.2, 4, 0]]):
    """
    BDF2 timestepper for velocity or velocity x pressure function spaces
    """

    num_steps = int(np.rint((T-t0)/dt))
    is_mixed = isinstance(Z.ufl_element(), MixedElement)
    compute_every = 5
    probe_every = 1
    start_sampling = 10
    write_every = compute_every*20
    plot_data = {}

    if num_steps <= start_sampling:
        start_sampling = 0

    # --------
    # Tracking
    # --------

    energy_diff_list = []
    palinstrophy_diff_list = []
    stream_func_diff_list = []
    enstrophy_diff_list = []
    lift_diff_list = []
    drag_diff_list = []
    every_time_list = []
    all_time_list = []
    values_at_probes = []
    cpu_time = 0

    v_diff_list = []
    omega_diff_list = []
    
    output_file1 = Path("plot_data.npz")
    output_file2 = Path("plot_final_data.npz")

    # -------------
    # Setup problem
    # -------------

    # old and new solutions
    u_older_NSE = Function(Z)
    u_old_NSE = Function(Z)
    u_NSE = Function(Z)
    u_exact_NSE = Function(Z)

    u_older_NSV = Function(Z)
    u_old_NSV = Function(Z)
    u_NSV = Function(Z)
    u_exact_NSV = Function(Z)

    mesh = Z.mesh().meshes[-1] if hasattr(Z.mesh(), "meshes") else Z.mesh()
    
    base_mesh = mesh.meshes[0]
    markers = getattr(base_mesh.exterior_facets, "unique_markers", [])
    have_interior_body = 6 in markers

    data_old = get_data(t0)
    data_older = get_data(t0 - dt)

    # FIRST NSE
    u_old_NSE.sub(0).interpolate(data_old["ufl_v0"])  # velocity
    u_old_NSE.sub(1).interpolate(data_old["ufl_p0"])  # pressure
    u_older_NSE.sub(0).interpolate(data_older["ufl_v0"])  # velocity
    u_older_NSE.sub(1).interpolate(data_older["ufl_p0"])  # pressure

    # NEXT NSV
    u_old_NSV.sub(0).interpolate(data_old["ufl_v0"])  # velocity
    u_old_NSV.sub(1).interpolate(data_old["ufl_p0"])  # pressure
    u_older_NSV.sub(0).interpolate(data_older["ufl_v0"])  # velocity
    u_older_NSV.sub(1).interpolate(data_older["ufl_p0"])  # pressure

    # create timestep solvers
    solver_NSE_CN = create_timestep_solver_CN(get_data, Z, dx , ds, u_old_NSE, u_NSE,
                                    make_weak_form_NSE_CN, is_mixed, 1.0, gamma, Re, alpha, 
                                    bcs=bcs, nullspace=nullspace,
                                    solver_parameters=solver_parameters, appctx=appctx,
                                    Umax=Umax, char_length=char_length)
    solver_NSE = create_timestep_solver_BDF2(get_data, Z, dx , ds, u_older_NSE, u_old_NSE, u_NSE,
                                    make_weak_form_NSE_BDF2, is_mixed, gamma, Re, alpha, 
                                    bcs=bcs, nullspace=nullspace,
                                    solver_parameters=solver_parameters, appctx=appctx,
                                    Umax=Umax, char_length=char_length)
    solver_NSV_CN = create_timestep_solver_CN(get_data, Z, dx , ds, u_old_NSV, u_NSV,
                                    make_weak_form_NSV_CN, is_mixed, 1.0, gamma, Re, alpha, 
                                    bcs=bcs, nullspace=nullspace,
                                    solver_parameters=solver_parameters, appctx=appctx,
                                    Umax=Umax, char_length=char_length)
    solver_NSV = create_timestep_solver_BDF2(get_data, Z, dx , ds, u_older_NSV, u_old_NSV, u_NSV,
                                    make_weak_form_NSV_BDF2, is_mixed, gamma, Re, alpha, 
                                    bcs=bcs, nullspace=nullspace,
                                    solver_parameters=solver_parameters, appctx=appctx,
                                    Umax=Umax, char_length=char_length)

    # get energy + report run starting
    energy_diff = abs(sqrt(assemble(inner(u_old_NSE.sub(0) - u_old_NSV.sub(0), u_old_NSE.sub(0) - u_old_NSV.sub(0)) * dx)))
    
    # ------------------------------
    # Probe DOF selection (MPI safe)
    # ------------------------------

    # velocity function
    u_vel = u.sub(0)
    comm = mesh.comm

    # mesh coordinates (nodal positions)
    if hasattr(mesh, 'coordinates'):
        coords = mesh.coordinates.dat.data_ro
    elif hasattr(mesh, 'meshes'):
        coords = mesh.meshes[0].coordinates.dat.data_ro
    else:
        raise AttributeError(f"Cannot extract coordinates from mesh of type {type(mesh)}").copy()  # shape (num_local_nodes, 2)

    probe_dofs = []
    for probe in probes:

        target = np.asarray(probe[:dim])
        local_distances = np.linalg.norm(coords - target, axis=1)

        local_min_index = np.argmin(local_distances)
        local_min_dist = local_distances[local_min_index]

        global_min_dist = comm.allreduce(local_min_dist, op=MPI.MIN)

        if np.isclose(local_min_dist, global_min_dist):
            probe_dof = local_min_index
        else:
            probe_dof = -1

        probe_dofs.append(probe_dof)

    # ---------------------
    # setup stream function
    # ---------------------

    # FIRST NSE
    Vpsi_NSE = FunctionSpace(mesh, "CG", 1)
    psi_NSE = Function(Vpsi_NSE)
    phi_NSE = TestFunction(Vpsi_NSE)
    psi_trial_NSE = TrialFunction(Vpsi_NSE)

    omega_f_NSE = Function(Vpsi_NSE, name="vorticity")

    a_psi_NSE = inner(grad(psi_trial_NSE), grad(phi_NSE)) * dx
    L_psi_NSE = omega_f_NSE * phi_NSE * dx

    bcs_psi_NSE = DirichletBC(Vpsi_NSE, 0.0, "on_boundary")

    problem_psi_NSE = LinearVariationalProblem(a_psi_NSE, L_psi_NSE, psi_NSE, bcs=bcs_psi_NSE)

    solver_psi_NSE = LinearVariationalSolver(
        problem_psi_NSE,
        solver_parameters={
            "ksp_type": "cg",
            "pc_type": "hypre",
            "ksp_rtol": 1e-8,
            "ksp_max_it": 50,
        },
    )

    # NEXT NSV
    Vpsi_NSV = FunctionSpace(mesh, "CG", 1)
    psi_NSV = Function(Vpsi_NSV)
    phi_NSV = TestFunction(Vpsi_NSV)
    psi_trial_NSV = TrialFunction(Vpsi_NSV)

    omega_f_NSV = Function(Vpsi_NSV, name="vorticity")

    a_psi_NSV = inner(grad(psi_trial_NSV), grad(phi_NSV)) * dx
    L_psi_NSV = omega_f_NSV * phi_NSV * dx

    bcs_psi_NSV = DirichletBC(Vpsi_NSV, 0.0, "on_boundary")

    problem_psi_NSV = LinearVariationalProblem(a_psi_NSV, L_psi_NSV, psi_NSV, bcs=bcs_psi_NSV)

    solver_psi_NSV = LinearVariationalSolver(
        problem_psi_NSV,
        solver_parameters={
            "ksp_type": "cg",
            "pc_type": "hypre",
            "ksp_rtol": 1e-8,
            "ksp_max_it": 50,
        },
    )

    # ------------------
    # Setup timestepping
    # ------------------

    # initialize
    t = t0
    step = 0

    all_time_list.append(t0)
    energy_diff_list.append(energy_diff)

    # initialize VTK
    visfile = VTKFile(f"vis/{vtkfile_name}.pvd", comm=Z.mesh().comm)

    # rename FIRST NSE
    u_NSE.sub(0).rename("velocity_NSE")
    u_NSE.sub(1).rename("pressure_NSE")

    u_NSE.sub(0).assign(u_old_NSE.sub(0))
    u_NSE.sub(1).assign(u_old_NSE.sub(1))

    # rename NEXT NSV
    u_NSV.sub(0).rename("velocity_NSV")
    u_NSV.sub(1).rename("pressure_NSV")

    u_NSV.sub(0).assign(u_old_NSV.sub(0))
    u_NSV.sub(1).assign(u_old_NSV.sub(1))

    visfile.write(u_NSE.sub(0), u_NSE.sub(1), u_NSV.sub(0), u_NSV.sub(1), time=t)

    iter_info_verbose("INITIAL CONDITIONS", f"energy diff = {energy_diff}", i=0, spaced=True)
    text(f"*** Beginning solve with step size {dt:.6f} ***", spaced=True)
    
    # Use perf_counter instead of process_time for MPI agreement
    start = time.perf_counter()

    # --------------------
    # Perform timestepping
    # --------------------

    while step < num_steps:

        # Perform time-step
        if step == 0:
            solver_NSE_CN(t, dt)
            solver_NSV_CN(t, dt)
        else:
            solver_NSE(t,dt)
            solver_NSV(t,dt)
        t += dt
        u_older_NSE.assign(u_old_NSE)
        u_old_NSE.assign(u_NSE)
        u_older_NSV.assign(u_old_NSV)
        u_old_NSV.assign(u_NSV)

        # count steps to print
        step += 1

        # -------
        # logging
        # -------

        # -------- energy --------
        energy_diff = abs(sqrt(assemble(inner(u_old_NSE.sub(0) - u_old_NSV.sub(0), u_old_NSE.sub(0) - u_old_NSV.sub(0)) * dx)))
        energy_diff_list.append(energy_diff)
        all_time_list.append(t)

        iter_info_verbose("TIME STEP COMPLETED", f"energy diff = {energy_diff}", i=step, n=(num_steps))

        if (step % compute_every == 0) and (step >= start_sampling):
            every_time_list.append(t)
            
            if is_mixed:

                # -------- vorticity = curl(v) --------
                omega_NSE = curl(u_old_NSE.sub(0))
                omega_f_NSE.interpolate(omega_NSE)
                omega_NSV = curl(u_old_NSV.sub(0))
                omega_f_NSV.interpolate(omega_NSV)
                omega_diff_list.append(sqrt(assemble((omega_NSE - omega_NSV)**2 * dx)))

                # -------- stream --------
                solver_psi_NSE.solve()
                solver_psi_NSV.solve()
                stream_func_diff_list.append(sqrt(assemble(inner(psi_NSE - psi_NSV, psi_NSE - psi_NSV) * dx)))

                # -------- palinstrophy --------
                palinstrophy_diff_list.append(sqrt(assemble(inner(grad(omega_f_NSE) - grad(omega_f_NSV), grad(omega_f_NSE) - grad(omega_f_NSV)) * dx)))

                # -------- enstrophy --------
                enstrophy_diff_list.append(sqrt(assemble(inner(omega_f_NSE - omega_f_NSV, omega_f_NSE - omega_f_NSV) * dx)))

                # -------- force coefficients --------
                if have_interior_body:
                    n = FacetNormal(mesh)
                    tan_n = as_vector((-n[1], n[0]))

                    v_NSE = u_old_NSE.sub(0)
                    p_NSE = u_old_NSE.sub(1)
                    v_NSV = u_old_NSV.sub(0)
                    p_NSV = u_old_NSV.sub(1)

                    v_dt_tangent_NSE = dot(grad(dot(v_NSE, tan_n)), n) # velocity derivative in tangent direction
                    v_dt_tangent_NSV = dot(grad(dot(v_NSV, tan_n)), n) # velocity derivative in tangent direction

                    nu = Umax*char_length/Re

                    Cd_NSE = (2.0/(char_length*Umax**2) * assemble((nu*v_dt_tangent_NSE*n[1] - p_NSE*n[0]) * ds(6)))
                    Cl_NSE = (-2.0/(char_length*Umax**2) * assemble((nu*v_dt_tangent_NSE*n[0] + p_NSE*n[1]) * ds(6)))
                    Cd_NSV = (2.0/(char_length*Umax**2) * assemble((nu*v_dt_tangent_NSV*n[1] - p_NSV*n[0]) * ds(6)))
                    Cl_NSV = (-2.0/(char_length*Umax**2) * assemble((nu*v_dt_tangent_NSV*n[0] + p_NSV*n[1]) * ds(6)))

                    drag_diff_list.append(Cd_NSE - Cd_NSE)
                    lift_diff_list.append(Cl_NSE - Cd_NSV)
                else:
                    drag_diff_list.append(np.nan)
                    lift_diff_list.append(np.nan)
                
            # -------- solution difference --------
            # get data at current time
            data_new = get_data(t)

            v_diff_list.append(sqrt(assemble(inner(u_NSE.sub(0) - u_NSV.sub(0), u_NSE.sub(0) - u_NSV.sub(0))*dx)))

        if (step % probe_every == 1) and is_mixed:

                # -------- energy spec probe --------
                comm = u.sub(0).function_space().mesh().comm
                local_val = np.zeros(2)

                values = []
                for probe_dof in probe_dofs:

                    if probe_dof != -1:
                        local_val[:] = u.sub(0).dat.data_ro[probe_dof]

                    global_val = comm.allreduce(local_val, op=MPI.SUM)

                    if dim == 2:
                        ux, uy = global_val
                        values.append([ux, uy])
                    elif dim == 3:
                        ux, uy, uz = global_val
                        values.append([ux, uy, uz])

                values_at_probes.append(values)
                
        if (step % write_every == 0) and step > 0:
            pdfs.sync()
            
            np.savez(
                output_file1,

                # time series
                all_time=np.array(all_time_list),
                energy=np.array(energy_diff_list),

                every_time=np.array(every_time_list),
                palinstrophy=np.array(palinstrophy_diff_list),
                stream_func=np.array(stream_func_diff_list),
                enstrophy=np.array(enstrophy_diff_list),
                drag=np.array(drag_diff_list),
                lift=np.array(lift_diff_list),

                # probe
                probes=np.array(probes),
                values_at_probes=np.array(values_at_probes_diff)
            )

            # -------- solution --------
            visfile.write(u_NSE.sub(0), u_NSE.sub(1), u_NSV.sub(0), u_NSV.sub(1), time=t)

    # ----------------------------------
    # Report done; find and return error
    # ----------------------------------
    end = time.perf_counter()
    cpu_time = (end - start) / 60

    # synchronize for finalization process
    comm = mesh.comm
    comm.Barrier()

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
            energy=np.array(energy_diff_list),

            every_time=np.array(every_time_list),
            palinstrophy=np.array(palinstrophy_diff_list),
            stream_func=np.array(stream_func_diff_list),
            enstrophy=np.array(enstrophy_diff_list),
            drag=np.array(drag_diff_list),
            lift=np.array(lift_diff_list),

            # probe
            probes=np.array(probes),
            values_at_probes=np.array(values_at_probes_diff),

            # rest of stats
            omega=np.array(omega_diff_list),
        )

    # report completed
    green(f"\nCompleted after {cpu_time} minutes", spaced=True)

    if is_mixed:
        return v_error_list, p_error_list
    else:
        return u_error_list