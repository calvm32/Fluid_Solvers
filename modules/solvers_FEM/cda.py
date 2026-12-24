"""
AOT continuous data assimilation (Azouani, Olson & Titi) for the NSE, NSV and heat solvers,
with BDF2 or Crank-Nicolson.

Twin experiment: a reference flow plays the role of reality. A second flow w starts from
rest and only sees coarse observations of the reference, through the nudging term

    mu * ( I_H(u_ref) - I_H(w) ),        I_H = average over boxes of side H.

If the method works, ||u_ref - w|| decays exponentially even though w never sees
the reference initial condition or any scale finer than H.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from firedrake import *
from mpi4py import MPI

from .flow import Flow
from modules.processing.printoff import green, iter_info_verbose, text


class CoarseObservation:
    """I_H: replace a velocity (or temperature) by its average over each box of side about H."""

    def __init__(self, mesh, H_obs, vector=True):
        self.comm = mesh.comm
        self.W = VectorFunctionSpace(mesh, "DG", 0) if vector else FunctionSpace(mesh, "DG", 0)
        self.test = TestFunction(self.W)
        self.dx = Measure("dx", domain=mesh)

        # each cell belongs to the box that contains its centroid
        centers = Function(VectorFunctionSpace(mesh, "DG", 0)).interpolate(SpatialCoordinate(mesh)).dat.data_ro
        lo = np.array([self.comm.allreduce(x, op=MPI.MIN) for x in mesh.coordinates.dat.data_ro.min(axis=0)])
        hi = np.array([self.comm.allreduce(x, op=MPI.MAX) for x in mesh.coordinates.dat.data_ro.max(axis=0)])
        shape = np.maximum(np.rint((hi - lo)/H_obs).astype(int), 1)
        ij = np.minimum(((centers - lo)/(hi - lo)*shape).astype(int), shape - 1)
        self.box = ij[:, 0]*shape[1] + ij[:, 1]
        self.nbox = int(shape[0]*shape[1])

        cell_area = assemble(TestFunction(FunctionSpace(mesh, "DG", 0))*self.dx).dat.data_ro
        self.area = self._sum_boxes(cell_area)

    def _sum_boxes(self, cell_values):
        local = np.bincount(self.box, weights=cell_values, minlength=self.nbox)
        return self.comm.allreduce(local, op=MPI.SUM)

    def apply(self, expr, out):
        """out = I_H(expr), a piecewise constant field."""
        integrals = assemble(inner(expr, self.test)*self.dx).dat.data_ro
        columns = integrals.reshape(len(self.box), -1).T   # one per velocity component
        means = [self._sum_boxes(c)/np.maximum(self.area, 1e-300) for c in columns]
        out.dat.data_wo[...] = np.stack([m[self.box] for m in means], axis=1).reshape(integrals.shape)
        return out


def timestepper_CDA(get_data, Z, dx, ds, t0, T, dt, make_weak_form_BDF2, make_weak_form_CN,
                    mu, H_obs, spinup=0.0, theta=None, gamma=None, Re=None, alpha=None, bcs=None,
                    nullspace=None, solver_parameters=None, appctx=None, Umax=1, char_length=1,
                    out_dir="."):
    """Twin experiment with BDF2 (theta=None) or Crank-Nicolson (theta given)."""

    if mu*dt > 0.5:
        raise ValueError(f"mu*dt = {mu*dt:.3g}. The nudging term is explicit: keep mu*dt below 0.5.")

    out_dir = Path(out_dir)
    mesh = Z.mesh().meshes[-1] if hasattr(Z.mesh(), "meshes") else Z.mesh()
    observe = CoarseObservation(mesh, H_obs, vector=isinstance(Z.ufl_element(), MixedElement))
    obs_ref, obs_w, nudge = Function(observe.W), Function(observe.W), Function(observe.W)

    forms = (make_weak_form_BDF2, make_weak_form_CN)
    args = (gamma, Re, alpha, dict(bcs=bcs, nullspace=nullspace, solver_parameters=solver_parameters,
                                   appctx=appctx, Umax=Umax, char_length=char_length))
    ref = Flow(Z, dx, ds, get_data, forms, args, theta=theta)
    w = Flow(Z, dx, ds, get_data, forms, args, theta=theta, nudge=nudge, mu=mu)
    ahead = 1.0 if theta is None else theta   # the forms are evaluated at t + ahead*dt

    # the reference starts from the usual initial condition; w starts from rest
    ref.set_initial(get_data(t0))

    times, errors, rel_errors = [], [], []

    def record(t):
        diff = ref.velocity - w.velocity
        err = float(sqrt(assemble(inner(diff, diff)*dx)))
        size = float(sqrt(assemble(inner(ref.velocity, ref.velocity)*dx)))
        times.append(t); errors.append(err); rel_errors.append(err/size)

    def save():
        if mesh.comm.rank == 0:
            np.savez(out_dir / "cda_data.npz", time=times, error=errors, rel_error=rel_errors,
                     mu=mu, H_obs=H_obs, spinup=spinup)

    num_steps = int(np.rint((T - t0)/dt))
    num_spinup = int(np.rint(spinup/dt))
    text(f"*** CDA: mu = {mu}, H = {H_obs}, nudging starts after {num_spinup} steps ***", spaced=True)
    start = time.perf_counter()

    t = t0
    for step in range(1, num_steps + 1):

        if step == num_spinup + 1:
            record(t)

        if step > num_spinup:
            # Both flows are predicted at the same time and in the same way, so the nudging
            # vanishes exactly once w has reached the reference.
            observe.apply(ref.predicted_velocity(ahead), obs_ref)
            observe.apply(w.predicted_velocity(ahead), obs_w)

        ref.step(t, dt)

        if step > num_spinup:
            nudge.assign(obs_ref - obs_w)
            w.step(t, dt)
            record(t + dt)

        t += dt
        msg = f"relative error = {rel_errors[-1]:.3e}" if rel_errors else "reference spin-up"
        iter_info_verbose("TIME STEP COMPLETED", msg, i=step, n=num_steps)
        if step % 500 == 0:
            save()

    save()
    if mesh.comm.rank == 0:
        (out_dir / "plots").mkdir(exist_ok=True)
        plt.semilogy(times, rel_errors)
        plt.xlabel("time")
        plt.ylabel(r"$\|u_{ref}-w\|_{L^2} / \|u_{ref}\|_{L^2}$")
        plt.title(f"Data assimilation error, mu = {mu:g}, H = {H_obs:g}")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_dir / "plots" / "cda_error.png", dpi=200)
        plt.close()

    green(f"\nCompleted after {(time.perf_counter() - start)/60} minutes", spaced=True)
    return times, rel_errors