"""One solution with its own time stepping, for runs that advance several solutions side by side."""
from firedrake import Function, MixedElement

from .create_timestep_solvers import create_timestep_solver_BDF2, create_timestep_solver_CN


class Flow:
    """
    One solution (u_older, u_old, u), advanced with BDF2 (theta=None) or Crank-Nicolson (theta given).
    Starts like the main time loop: one backward Euler step for BDF2, two for Crank-Nicolson.
    """

    def __init__(self, Z, dx, ds, get_data, forms, args, theta=None, nudge=None, mu=0.0):
        make_weak_form_BDF2, make_weak_form_CN = forms
        gamma, Re, alpha, kwargs = args
        kwargs = dict(kwargs, nudge=nudge, mu_cda=mu)

        self.is_mixed = isinstance(Z.ufl_element(), MixedElement)
        self.u_older, self.u_old, self.u = Function(Z), Function(Z), Function(Z)
        older = self.u_older if self.is_mixed else None

        def theta_scheme(value):
            return create_timestep_solver_CN(
                get_data, Z, dx, ds, self.u_old, self.u, make_weak_form_CN, self.is_mixed, value,
                gamma, Re, alpha, u_older=older, **kwargs)

        self.steps = 0
        self.start_steps = 1 if theta is None else 2
        self.solve_start = theta_scheme(1.0)
        if theta is None:
            self.solve = create_timestep_solver_BDF2(
                get_data, Z, dx, ds, self.u_older, self.u_old, self.u, make_weak_form_BDF2, self.is_mixed,
                gamma, Re, alpha, **kwargs)
        else:
            self.solve = theta_scheme(theta)

    @property
    def velocity(self):
        """Latest velocity, or the temperature for the heat equation."""
        return self.u_old.sub(0) if self.is_mixed else self.u_old

    def set_initial(self, data):
        if self.is_mixed:
            self.u_old.sub(0).interpolate(data["ufl_v0"])
            self.u_old.sub(1).interpolate(data["ufl_p0"])
        else:
            self.u_old.interpolate(data["ufl_u0"])
        self.u_older.assign(self.u_old)

    def predicted_velocity(self, ahead=1.0):
        """Second-order prediction of the velocity at t + ahead*dt from the last two steps."""
        older = self.u_older.sub(0) if self.is_mixed else self.u_older
        return (1.0 + ahead)*self.velocity - ahead*older

    def step(self, t, dt):
        (self.solve_start if self.steps < self.start_steps else self.solve)(t, dt)
        self.steps += 1
        self.u_older.assign(self.u_old)
        self.u_old.assign(self.u)