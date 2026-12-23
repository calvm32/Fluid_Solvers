from firedrake import *

def create_timestep_solver_CN(get_data, Z, dx , ds, u_old, u, make_weak_form, is_mixed, theta, gamma, Re,
                           alpha, bcs=None, nullspace=None, solver_parameters=None, appctx=None, 
                           Umax=1, char_length=1, nudge=None, mu_cda=0.0):
    """
    Prepare Crank-Nicolson theta-scheme for 
        - given solution u_old at time t 
        - unknown u at time t+dt

    Return a solve function taking (t, dt)
    """

    # data assimilation arguments, only passed on when they are used
    cda = {} if nudge is None else {"nudge": nudge, "mu_cda": mu_cda}

    # Initialize coefficients
    idt = Constant(0.0)
    u_trial = TrialFunction(Z)
    v = TestFunction(Z)

    # Initial weak form placeholders
    f = Function(Z)
    g = Function(Z)

    f_old = Function(Z)
    g_old = Function(Z)

    # Create the problem + solver once
    if is_mixed:
        nu = Umax*char_length/Re
        if alpha == None:
            a, L = make_weak_form(
                idt, f, f_old, g, g_old, u_old, dx, ds, theta, gamma, nu, **cda
            )(u, TestFunction(Z))
        else: 
            a, L = make_weak_form(
                idt, f, f_old, g, g_old, u_old, dx, ds, theta, gamma, nu, alpha, **cda
            )(u, TestFunction(Z))
        F = a - L
        problem_var = NonlinearVariationalProblem(F, u, bcs=bcs)
        solver = NonlinearVariationalSolver(
            problem_var,
            solver_parameters=solver_parameters,
            nullspace=nullspace,
            appctx=appctx
        )
    else:
        a, L = make_weak_form(
            idt, f, f_old, g, g_old, u_old, dx, ds, theta, gamma
        )(u_trial, TestFunction(Z))
        problem_var = LinearVariationalProblem(a, L, u, bcs)
        solver = LinearVariationalSolver(
            problem_var,
            solver_parameters=solver_parameters,
            nullspace=nullspace,
            appctx=appctx
        )

    # ------
    # Update
    # ------

    def solve_one_step(t, dt):
        """
        Update problem data to interval (t, t+dt) and run solver
        """
        idt.assign(1.0/dt)
        data_old = get_data(t)
        data_new = get_data(t+dt)

        if is_mixed:
            f.sub(0).interpolate(data_new["ufl_f"])
            g.sub(0).interpolate(data_new["ufl_g"])
            f_old.sub(0).interpolate(data_old["ufl_f"])
            g_old.sub(0).interpolate(data_old["ufl_g"])
        else:
            f.interpolate(data_new["ufl_f"])
            g.interpolate(data_new["ufl_g"])
            f_old.interpolate(data_old["ufl_f"])
            g_old.interpolate(data_old["ufl_g"])

        # Run the solver
        solver.solve()

    return solve_one_step


# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========

# ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ======== ========


def create_timestep_solver_BDF2(get_data, Z, dx , ds, u_older, u_old, u, make_weak_form, is_mixed, gamma, Re,
                           alpha, bcs=None, nullspace=None, solver_parameters=None, appctx=None, 
                           Umax=1, char_length=1, nudge=None, mu_cda=0.0):
    """
    Prepare BDF2 scheme for 
        - given solution u_old at time t 
        - unknown u at time t+dt

    Return a solve function taking (t, dt)
    """

    # data assimilation arguments, only passed on when they are used
    cda = {} if nudge is None else {"nudge": nudge, "mu_cda": mu_cda}

    # Initialize coefficients
    idt = Constant(0.0)
    u_trial = TrialFunction(Z)
    v = TestFunction(Z)

    # Initial weak form placeholders
    f = Function(Z)
    g = Function(Z)

    f_old = Function(Z)
    g_old = Function(Z)

    # Create the problem + solver once
    if is_mixed:
        nu = Umax*char_length/Re
        if alpha == None:
            a, L = make_weak_form(
                idt, f, f_old, g, g_old, u_older, u_old, dx, ds, gamma, nu, **cda
            )(u, TestFunction(Z))
        else: 
            a, L = make_weak_form(
                idt, f, f_old, g, g_old, u_older, u_old, dx, ds, gamma, nu, alpha, **cda
            )(u, TestFunction(Z))
        F = a - L
        problem_var = NonlinearVariationalProblem(F, u, bcs=bcs)
        solver = NonlinearVariationalSolver(
            problem_var,
            solver_parameters=solver_parameters,
            nullspace=nullspace,
            appctx=appctx
        )
    else:
        a, L = make_weak_form(
            idt, f, f_old, g, g_old, u_older, u_old, dx, ds, gamma
        )(u_trial, TestFunction(Z))
        problem_var = LinearVariationalProblem(a, L, u, bcs)
        solver = LinearVariationalSolver(
            problem_var,
            solver_parameters=solver_parameters,
            nullspace=nullspace,
            appctx=appctx
        )

    # ------
    # Update
    # ------

    def solve_one_step(t, dt):
        """
        Update problem data to interval (t, t+dt) and run solver
        """
        idt.assign(1.0/dt)
        data_old = get_data(t)
        data_new = get_data(t+dt)

        if is_mixed:
            f.sub(0).interpolate(data_new["ufl_f"])
            g.sub(0).interpolate(data_new["ufl_g"])
            f_old.sub(0).interpolate(data_old["ufl_f"])
            g_old.sub(0).interpolate(data_old["ufl_g"])
        else:
            f.interpolate(data_new["ufl_f"])
            g.interpolate(data_new["ufl_g"])
            f_old.interpolate(data_old["ufl_f"])
            g_old.interpolate(data_old["ufl_g"])

        # Run the solver
        solver.solve()

    return solve_one_step