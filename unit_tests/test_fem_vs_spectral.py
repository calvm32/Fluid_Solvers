import numpy as np
import pytest
from firedrake import *

import modules.solvers_FEM.navier_stokes_2d.make_weak_form as nse
import modules.solvers_FEM.navier_stokes_voigt_2d.make_weak_form as nsv
from modules.solvers_FEM.flow import Flow as FlowFEM
from modules.solvers_spectral.flow import Flow
from modules.solvers_spectral.grid import Grid
from modules.solvers_spectral.navier_stokes_2d.make_rhs import make_rhs


@pytest.mark.parametrize("alpha, theta", [(None, None), (0.3, None), (0.3, 0.5)])
def test_both_methods_give_the_same_flow(alpha, theta):
    """A decaying periodic flow, once with finite elements and once with the spectral method."""
    side, Re, dt, steps = 2*np.pi, 50.0, 0.02, 50

    grid = Grid(side, side, 32, 32)
    psi = np.sin(grid.X)*np.sin(grid.Y) + 0.5*np.cos(2*grid.X + grid.Y)
    spectral = Flow(make_rhs(grid, 1/Re, alpha or 0.0), lambda t: 0.0, grid.to_hat(psi), "RK4")

    mesh = PeriodicRectangleMesh(12, 12, side, side)
    x, y = SpatialCoordinate(mesh)
    Z = VectorFunctionSpace(mesh, "CG", 3)*FunctionSpace(mesh, "CG", 2)
    u0 = as_vector((-sin(x)*cos(y) + 0.5*sin(2*x + y), cos(x)*sin(y) - sin(2*x + y)))
    zero = as_vector((0.0, 0.0))
    data = {"ufl_v0": u0, "ufl_p0": Constant(0.0), "ufl_f": zero, "ufl_g": zero}
    options = dict(
        nullspace=MixedVectorSpaceBasis(Z, [Z.sub(0), VectorSpaceBasis(constant=True, comm=mesh.comm)]),
        solver_parameters={"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu",
                           "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_24": 1})
    forms = nsv if alpha else nse
    fem = FlowFEM(Z, Measure("dx", domain=mesh), Measure("ds", domain=mesh), lambda t: data,
                  (forms.make_weak_form_BDF2, forms.make_weak_form_CN), (0.0, Re, alpha, options), theta=theta)
    fem.set_initial(data)

    for n in range(steps):
        fem.step(n*dt, dt)
        spectral.step(n*dt, dt)

    u = fem.velocity
    assert sqrt(assemble(inner(u, u)*dx)) == pytest.approx(grid.norm(grid.velocity_hat(spectral.u)), rel=2e-3)
    assert sqrt(assemble(curl(u)**2*dx)) == pytest.approx(grid.norm(grid.ksq*spectral.u), rel=2e-3)
    a = PointEvaluator(mesh, [[1.0, 2.0], [4.0, 0.7]]).evaluate(u)
    b = grid.probe_sampler([[1.0, 2.0], [4.0, 0.7]])(grid.velocity_hat(spectral.u)).T
    assert np.allclose(a, b, atol=0.05*np.abs(b).max())
