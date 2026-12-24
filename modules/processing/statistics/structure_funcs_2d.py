import numpy as np
from mpi4py import MPI
from firedrake import Function, SpatialCoordinate

from modules.processing.statistics.pdf_sampler_2d import nodal_weights


class structure_funcs_2d:

    def __init__(
        self,
        u,
        mesh,
        r_max,
        nbins=32,
        seed=0,
    ):

        self.comm = mesh.comm

        # coordinates of the velocity nodes themselves, not of the mesh vertices
        V = u.function_space().collapse()
        self.u = u
        self.coords = Function(V).interpolate(SpatialCoordinate(V.mesh())).dat.data_ro.copy()

        # nodal areas, so that refined regions are not over-sampled
        w = nodal_weights(V)
        self.prob = w/w.sum()
        self.area_fraction = w.sum()/self.comm.allreduce(w.sum(), op=MPI.SUM)

        self.ndofs = self.coords.shape[0]

        self.r_max = r_max

        self.r_edges = np.geomspace(
            r_max / 500.0,
            r_max,
            nbins + 1
        )

        self.r_centers = np.sqrt(
            self.r_edges[:-1]
            * self.r_edges[1:]
        )

        # GLOBAL synchronized accumulators
        self.S2 = np.zeros(nbins)
        self.counts = np.zeros(nbins)

        self.rng = np.random.default_rng(
            seed + self.comm.rank
        )
        self.pair_rng = np.random.default_rng(seed + 10**6)

    def sample(self, nsamples=20000, nshifts=20):
        """
        Draw about nsamples area-weighted points from the whole domain and
        accumulate (du . rhat)^2 over nshifts*nsamples random pairs. Points are
        gathered first, so pairs also span partition boundaries.
        """

        n = int(round(nsamples*self.area_fraction))
        idx = self.rng.choice(self.ndofs, size=n, p=self.prob)
        local = np.hstack([self.coords[idx], self.u.dat.data_ro[idx]])
        pts = np.vstack(self.comm.allgather(local))

        # same generator on every rank, so S2 and counts stay synchronized
        pts = pts[self.pair_rng.permutation(len(pts))]
        for shift in self.pair_rng.integers(1, len(pts), size=nshifts):
            d = np.roll(pts, shift, axis=0) - pts
            r = np.linalg.norm(d[:, :2], axis=1)
            keep = (r >= self.r_edges[0]) & (r < self.r_edges[-1])
            d, r = d[keep], r[keep]
            du_long = np.sum(d[:, 2:]*d[:, :2], axis=1)/r
            bins = np.searchsorted(self.r_edges, r, side="right") - 1
            np.add.at(self.S2, bins, du_long**2)
            np.add.at(self.counts, bins, 1)

    def compute(self):

        out = np.zeros_like(self.S2)

        mask = self.counts > 0

        out[mask] = (
            self.S2[mask]
            / self.counts[mask]
        )

        return self.r_centers, out