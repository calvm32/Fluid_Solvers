import numpy as np
import pytest
from firedrake import *

import modules.solvers_FEM.navier_stokes_2d.make_weak_form as nse
import modules.solvers_FEM.navier_stokes_voigt_2d.make_weak_form as nsv
from modules.solvers_FEM.timesteppers import timestepper_BDF2, timestepper_CN


def final_errors(scheme, alpha, dt):
    """Errors at t = 0.5 for a flow that the elements represent exactly, so only the time error is left."""
    mesh = UnitSquareMesh(2, 2)
    x, y = SpatialCoordinate(mesh)
    Z = VectorFunctionSpace(mesh, "CG", 2)*FunctionSpace(mesh, "CG", 1)
    dx, ds = Measure("dx", domain=mesh), Measure("ds", domain=mesh)

    t = Constant(0.0)
    shape = as_vector((x + 2*y, -3*x - y))
    u = (1 + 0.5*sin(3*t))*shape
    p = cos(t)*(x - 0.5)
    f = 1.5*cos(3*t)*shape + dot(u, nabla_grad(u)) + grad(p)   # the Laplacian of u is zero

    def get_data(time):
        t.assign(time)
        return {"ufl_v0": u, "ufl_p0": p, "ufl_f": f, "ufl_g": as_vector((0.0, 0.0))}

    forms = nsv if alpha else nse
    options = dict(
        sample_xmax=1, sample_ymax=1, gamma=0.0, Re=20.0, alpha=alpha, probes=[[0.5, 0.5]],
        bcs=[DirichletBC(Z.sub(0), u, "on_boundary")],
        nullspace=MixedVectorSpaceBasis(Z, [Z.sub(0), VectorSpaceBasis(constant=True, comm=mesh.comm)]),
        solver_parameters={"mat_type": "aij", "snes_rtol": 1e-10, "ksp_type": "preonly", "pc_type": "lu",
                           "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_24": 1})
    if scheme == "CN":
        v, q = timestepper_CN(get_data, Z, dx, ds, 0.0, 0.5, dt, forms.make_weak_form_CN, 0.5, **options)
    else:
        v, q = timestepper_BDF2(get_data, Z, dx, ds, 0.0, 0.5, dt, forms.make_weak_form_BDF2,
                                forms.make_weak_form_CN, **options)
    return np.array([v[-1], q[-1]])


@pytest.mark.parametrize("alpha", [None, 0.1])
@pytest.mark.parametrize("scheme", ["BDF2", "CN"])
def test_second_order_in_time(scheme, alpha, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # the time loop writes its output here
    order = np.log2(final_errors(scheme, alpha, 0.05)/final_errors(scheme, alpha, 0.025))
    assert order[0] > 1.75, f"velocity order {order[0]:.2f}"
    assert order[1] > 1.75, f"pressure order {order[1]:.2f}"
