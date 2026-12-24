"""One solution of an equation, with its own time stepping."""
import numpy as np

SOLVERS = ("RK4", "BDF2", "CN")


class Flow:
    """
    Advances    mass * u_t = -decay * u + explicit(u) + f(t)    in Fourier space.

    equation   (mass, decay, explicit) from a make_rhs.py file
    forcing    function t -> transform of f
    nudge      optional constant forcing for one step, set by data assimilation

    The linear term is always implicit or exact, so viscosity never limits dt:
        RK4    Runge-Kutta 4 with integrating factor
        BDF2   implicit decay, explicit terms extrapolated to t + dt
        CN     theta scheme, explicit terms extrapolated to t + theta*dt
    BDF2 and CN start with backward Euler: one step for BDF2 and two for CN, as in the FEM solvers.
    """

    def __init__(self, equation, forcing, u0_hat, solver="RK4", theta=0.5):
        if solver not in SOLVERS:
            raise ValueError(f"solver = {solver}, but it must be one of {', '.join(SOLVERS)}")
        if solver == "CN" and not 0.5 <= theta <= 1.0:
            raise ValueError(f"theta = {theta}, but it must be between 0.5 (Crank-Nicolson) and 1 (backward Euler)")

        self.mass, decay, self.explicit = equation
        self.rate = decay/self.mass
        self.forcing = forcing
        self.nudge = 0.0
        self.solver, self.theta = solver, theta
        self.start_steps = {"RK4": 0, "BDF2": 1, "CN": 2}[solver]
        self.ahead = {"RK4": 0.5, "BDF2": 1.0, "CN": theta}[solver]   # where the step evaluates its terms

        self.steps = 0
        self.u = np.array(u0_hat)
        self.u_older = self.u.copy()
        self.n_older = None         # explicit terms of the previous step

    def predicted(self):
        """Second-order prediction of the solution at t + ahead*dt."""
        return (1.0 + self.ahead)*self.u - self.ahead*self.u_older

    def step(self, t, dt):
        if self.solver == "RK4":
            new = self._rk4(t, dt)
        else:
            n = self.explicit(self.u)/self.mass
            if self.steps < self.start_steps:
                new = self._theta(t, dt, 1.0, n)
            elif self.solver == "BDF2":
                f = 2.0*n - self.n_older + self._forcing(t + dt)
                new = (2.0*self.u - 0.5*self.u_older + dt*f)/(1.5 + dt*self.rate)
            else:
                new = self._theta(t, dt, self.theta, (1.0 + self.theta)*n - self.theta*self.n_older)
            self.n_older = n
        self.u_older, self.u = self.u, new
        self.steps += 1

    def _forcing(self, t):
        return (self.forcing(t) + self.nudge)/self.mass

    def _theta(self, t, dt, theta, n):
        f = theta*self._forcing(t + dt)
        if theta < 1.0:
            f = f + (1.0 - theta)*self._forcing(t)
        return ((1.0 - (1.0 - theta)*dt*self.rate)*self.u + dt*(n + f))/(1.0 + theta*dt*self.rate)

    def _rk4(self, t, dt):
        half = np.exp(-0.5*dt*self.rate)
        full = half**2
        f0, f1, f2 = (self._forcing(s) for s in (t, t + 0.5*dt, t + dt))
        u = self.u

        k1 = self.explicit(u)/self.mass + f0
        k2 = self.explicit(half*(u + 0.5*dt*k1))/self.mass + f1
        k3 = self.explicit(half*u + 0.5*dt*k2)/self.mass + f1
        k4 = self.explicit(full*u + dt*half*k3)/self.mass + f2
        return full*u + dt/6.0*(full*k1 + 2.0*half*(k2 + k3) + k4)

    # ---------- checkpoints ----------

    def state(self):
        return dict(steps=self.steps, u=self.u, u_older=self.u_older, n_older=self.n_older)

    def restore(self, state):
        for name, value in state.items():
            setattr(self, name, value)
