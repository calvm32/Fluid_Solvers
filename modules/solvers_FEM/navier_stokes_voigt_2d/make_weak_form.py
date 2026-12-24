from firedrake import *

def voigt_inner(u, v, alpha):
    return inner(u, v) + alpha**2 * inner(grad(u), grad(v))

# --------------
# BDF2 weak form
# --------------

def make_weak_form_BDF2(idt, f, f_old, g, g_old, U_older, U_old, dx, ds, gamma, nu, alpha, nudge=None, mu_cda=0.0):
    """
    BDF2 Navier-Stokes
    - Oseen linearization
    - skew-symmetric convection
    - implicit viscosity
    - implicit grad-div
    """

    # BDF2 is fully implicit: data are evaluated at t_{n+1}
    f_bdf2 = f.sub(0)
    g_bdf2 = g.sub(0)

    # Old velocities
    u_old, _ = split(U_old)
    u_older, _ = split(U_older)

    # second-order extrapolation of the advecting velocity to t_{n+1}
    u_adv = 2.0*u_old - u_older

    def forms(U, V):
        u, p = split(U)
        v, q = split(V)

        # ------
        # LHS
        # ------
        a = (
            # time derivative
            idt * voigt_inner((3/2)*u, v, alpha) * dx

            # Viscosity
            + nu * inner(grad(u), grad(v)) * dx

            # Skew-symmetric Oseen advection
            + 0.5 * (
                inner(dot(u_adv, nabla_grad(u)), v)
                - inner(dot(u_adv, nabla_grad(v)), u)
            ) * dx

            # Pressure coupling
            - p * div(v) * dx
            + q * div(u) * dx
        )

        # Grad-div stabilization
        if gamma != 0.0:
            a += gamma * inner(div(u), div(v)) * dx

        # ------
        # RHS
        # ------
        L = (
            # BDF2 history
            idt * voigt_inner(2*u_old - (1/2)*u_older, v, alpha) * dx

            # Forcing
            + inner(f_bdf2, v) * dx

            # Neumann BC
            - nu * inner(g_bdf2, v) * ds
        )

        # CDA (AOT) nudging: nudge = I_H(u_ref) - I_H(w), see solvers_FEM/cda.py
        if nudge is not None and mu_cda > 0.0:
            L += mu_cda * inner(nudge, v) * dx

        return a, L

    return forms


# ------------
# CN weak form
# ------------

def make_weak_form_CN(idt, f, f_old, g, g_old, U_old, dx, ds, theta, alpha, gamma, nu, nudge=None, mu_cda=0.0, U_older=None):
    """
    Crank-Nicolson Navier-Stokes-Voigt
      -> Oseen linearization
      -> grad-div stabilization
      -> bilinear, linear
    """

    # Midpoints
    f_mid = theta*f.sub(0) + (1.0 - theta)*f_old.sub(0)
    g_mid = theta*g.sub(0) + (1.0 - theta)*g_old.sub(0)

    u_old = U_old.sub(0)
    # advecting velocity at t_n + theta*dt, to second order when U_older is given
    u_adv = u_old
    if U_older is not None:
        u_adv = (1.0 + theta)*u_old - theta*U_older.sub(0)

    def forms(U, V):
        u, p = split(U)
        v, q = split(V)

        # Bilinear form a(U,V)
        a = (
            # Time derivative
            idt * voigt_inner(u, v, alpha) * dx

            # Skew-symmetric Oseen advection
            + 0.5 * theta * (
                inner(dot(u_adv, nabla_grad(u)), v)
              - inner(dot(u_adv, nabla_grad(v)), u)
            ) * dx

            # Viscosity
            + theta*nu * inner(grad(u), grad(v)) * dx

            # Pressure / continuity
            - p * div(v) * dx
            + q * div(u) * dx
        )

        # Grad–div stabilization
        if gamma != 0:
            a += theta * gamma * inner(div(u), div(v)) * dx

        # Linear form L(V)
        L = (
            # Time derivative
            idt * voigt_inner(u_old, v, alpha) * dx

            # Explicit part of the advection
            - 0.5 * (1 - theta) * (
                inner(dot(u_adv, nabla_grad(u_old)), v)
              - inner(dot(u_adv, nabla_grad(v)), u_old)
            ) * dx

            # Explicit viscosity
            - (1 - theta)*nu * inner(grad(u_old), grad(v)) * dx

            # Forcing
            + inner(f_mid, v) * dx

            # Neumann boundary
            - nu * inner(g_mid, v) * ds 
        )

        # Grad–div stabilization
        if gamma != 0:
            L -= (1 - theta) * gamma * inner(div(u_old), div(v)) * dx

        # CDA (AOT) nudging: nudge = I_H(u_ref) - I_H(w), see solvers_FEM/cda.py
        if nudge is not None and mu_cda > 0.0:
            L += mu_cda * inner(nudge, v) * dx

        return a, L

    return forms
