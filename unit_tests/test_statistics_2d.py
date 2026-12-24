import numpy as np
from firedrake import *

from modules.processing.statistics.pdf_sampler_2d import pdf_sampler_2d
from modules.processing.statistics.probe_sampler import ProbeSampler
from modules.processing.statistics.structure_funcs_2d import structure_funcs_2d
from modules.solvers_FEM.cda import CoarseObservation


def graded_mesh():
    """Unit square with cells clustered in one corner, to expose sampling bias."""
    mesh = UnitSquareMesh(30, 30)
    x = mesh.coordinates.copy(deepcopy=True)
    x.dat.data[:] = x.dat.data_ro**2
    return Mesh(x)


def test_structure_function_of_linear_field():
    """For u = (x, y) the longitudinal S2(r) is exactly r^2."""
    mesh = graded_mesh()
    u = Function(VectorFunctionSpace(mesh, "CG", 3)).interpolate(SpatialCoordinate(mesh))
    s = structure_funcs_2d(u, mesh, r_max=0.25)
    for _ in range(5):
        s.sample()
    r, S2 = s.compute()
    ok = s.counts > 200
    assert ok.sum() > 5
    assert np.allclose(S2[ok]/r[ok]**2, 1.0, atol=0.15)


def test_pdf_is_area_weighted():
    """For u = (x, y) on the unit square both components are uniform on (0, 1)."""
    mesh = graded_mesh()
    V = VectorFunctionSpace(mesh, "CG", 3)
    u = Function(V).interpolate(SpatialCoordinate(mesh))
    p = pdf_sampler_2d(mesh, V, nbins=20, vel_range=2.0)
    p.sample_velocity(u)
    p.sync()
    pdf_x = p.finalize()[0]
    centers = 0.5*(p.vel_edges[1:] + p.vel_edges[:-1])
    width = p.vel_edges[1] - p.vel_edges[0]
    assert np.isclose(np.sum(pdf_x)*width, 1.0)
    assert np.isclose(np.sum(pdf_x*centers)*width, 0.5, atol=0.03)


def test_coarse_observation_averages_boxes():
    """I_H keeps constants and replaces x by the mean of x in each box."""
    mesh = UnitSquareMesh(20, 20)
    observe = CoarseObservation(mesh, 0.5)
    out = Function(observe.W)
    observe.apply(as_vector((Constant(2.0), SpatialCoordinate(mesh)[0])), out)
    assert np.allclose(out.dat.data_ro[:, 0], 2.0)
    assert np.allclose(np.unique(out.dat.data_ro[:, 1].round(6)), [0.25, 0.75], atol=0.02)


def test_probes_read_the_exact_value():
    """A cubic field is exact in CG3, also at a vertex and on a wall. Outside the mesh gives NaN."""
    mesh = UnitSquareMesh(4, 4)
    x, y = SpatialCoordinate(mesh)
    u = Function(VectorFunctionSpace(mesh, "CG", 3)).interpolate(as_vector((x**3 - y, x*y**2)))
    points = [[0.31, 0.72, 0], [0.5, 0.5, 0], [1.0, 0.2, 0], [2.0, 0.5, 0]]
    values = ProbeSampler(u.function_space(), points).sample(u)
    exact = np.array([[a**3 - b, a*b**2] for a, b, _ in points[:3]])
    assert np.allclose(values[:3], exact, atol=1e-12)
    assert np.all(np.isnan(values[3]))
