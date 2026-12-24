"""One flow with its own BDF2 solvers, for runs that advance several flows side by side."""
from firedrake import Function

from .create_timestep_solvers import create_timestep_solver_BDF2, create_timestep_solver_CN


class Flow:
    """One BDF2 solution (u_older, u_old, u) with its own solvers."""

    def __init__(self, Z, dx, ds, get_data, forms, args, nudge=None, mu=0.0):
        make_weak_form_BDF2, make_weak_form_CN = forms
        gamma, Re, alpha, kwargs = args
        self.u_older, self.u_old, self.u = Function(Z), Function(Z), Function(Z)
        self.first = True
        self.solve_CN = create_timestep_solver_CN(
            get_data, Z, dx, ds, self.u_old, self.u, make_weak_form_CN, True, 1.0,
            gamma, Re, alpha, nudge=nudge, mu_cda=mu, **kwargs)
        self.solve_BDF2 = create_timestep_solver_BDF2(
            get_data, Z, dx, ds, self.u_older, self.u_old, self.u, make_weak_form_BDF2, True,
            gamma, Re, alpha, nudge=nudge, mu_cda=mu, **kwargs)

    def predicted_velocity(self):
        """Second-order prediction of u(t_{n+1}) from the last two steps."""
        if self.first:
            return self.u_old.sub(0)
        return 2.0*self.u_old.sub(0) - self.u_older.sub(0)

    def step(self, t, dt):
        (self.solve_CN if self.first else self.solve_BDF2)(t, dt)
        self.first = False
        self.u_older.assign(self.u_old)
        self.u_old.assign(self.u)