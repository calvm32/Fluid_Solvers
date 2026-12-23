import numpy as np
from mpi4py import MPI
from firedrake import FunctionSpace, TestFunction, assemble, dx


def nodal_weights(V):
    """Area associated with each locally owned node of a (vector) CG space."""
    Q = FunctionSpace(V.mesh(), "CG", V.ufl_element().degree())
    w = assemble(TestFunction(Q)*dx).dat.data_ro.copy()
    return np.maximum(w, 0.0)


class pdf_sampler_2d:
    """
    Area-weighted, time-accumulated PDFs of velocity and vorticity.
    Every node contributes with the area it represents, so locally refined
    regions are not over-represented. Values outside the range are counted in
    the normalisation, so clipped tails lower the total instead of hiding.
    """

    def __init__(self, mesh, V, nbins=200, vel_range=5.0, vort_range=50.0):

        self.comm = mesh.comm
        self.vel_edges = np.linspace(-vel_range, vel_range, nbins + 1)
        self.vort_edges = np.linspace(-vort_range, vort_range, nbins + 1)

        self.weights = {V.ufl_element().degree(): nodal_weights(V)}

        self.local = {k: np.zeros(nbins) for k in ("x", "y", "w")}
        self.local_area = {k: 0.0 for k in ("x", "y", "w")}
        self.total = None

    def _add(self, key, vals, weights, edges):
        self.local[key] += np.histogram(vals, bins=edges, weights=weights)[0]
        self.local_area[key] += weights.sum()

    def _w(self, f):
        deg = f.function_space().ufl_element().degree()
        if deg not in self.weights:
            self.weights[deg] = nodal_weights(f.function_space())
        return self.weights[deg]

    def sample_velocity(self, u):
        w, vals = self._w(u), u.dat.data_ro
        self._add("x", vals[:, 0], w, self.vel_edges)
        self._add("y", vals[:, 1], w, self.vel_edges)

    def sample_vorticity(self, omega):
        self._add("w", omega.dat.data_ro, self._w(omega), self.vort_edges)

    def sync(self):
        """Collective: must be called on every rank before finalize()."""
        self.total = {
            k: (self.comm.allreduce(self.local[k], op=MPI.SUM),
                self.comm.allreduce(self.local_area[k], op=MPI.SUM))
            for k in self.local
        }

    def finalize(self):
        """Densities per bin for velocity-x, velocity-y and vorticity."""
        if self.total is None:
            raise RuntimeError("call sync() on every rank first")

        def norm(key, edges):
            hist, area = self.total[key]
            return hist/(area*np.diff(edges)) if area > 0 else np.zeros_like(hist)

        return (norm("x", self.vel_edges), norm("y", self.vel_edges),
                norm("w", self.vort_edges))