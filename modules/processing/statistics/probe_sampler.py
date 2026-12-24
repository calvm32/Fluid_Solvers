import numpy as np
from mpi4py import MPI
from firedrake import (TrialFunction, VectorFunctionSpace,
                       VertexOnlyMesh, assemble, interpolate)

from modules.processing.printoff import text


class ProbeSampler:
    """
    Velocity at fixed points, cheap enough to call on every time step.

    The search for the cells that contain the probes, and the evaluation of the
    basis functions there, happen once in __init__. The result is a small sparse
    matrix, so a sample is one matrix-vector product and one MPI reduction.

    A probe outside the mesh (or inside the body) gives NaN and a warning.
    """

    def __init__(self, V, points, tolerance=1e-6):
        mesh = V.mesh()
        self.comm = mesh.comm
        dim = mesh.geometric_dimension() if callable(mesh.geometric_dimension) else mesh.geometric_dimension
        self.points = np.array([p[:dim] for p in points], dtype=float).reshape(-1, dim)

        # Every probe is given to exactly one rank, also on the border between two ranks
        vom = VertexOnlyMesh(mesh, self.points, missing_points_behaviour="ignore",
                             redundant=True, tolerance=tolerance)
        self.matrix = assemble(interpolate(TrialFunction(V), VectorFunctionSpace(vom, "DG", 0))).petscmat
        self.result = self.matrix.createVecLeft()

        # which local row holds which probe
        rows = vom.coordinates.dat.data_ro.reshape(-1, dim)
        self.owned = []
        for i, p in enumerate(self.points):
            match = np.flatnonzero(np.all(np.abs(rows - p) < 1e-10*(1.0 + np.abs(p)), axis=1))
            if len(match) > 0:
                self.owned.append((i, match[0]))

        found = np.zeros(len(self.points), dtype=int)
        found[[i for i, _ in self.owned]] = 1
        self.count = self.comm.allreduce(found, op=MPI.SUM)
        for i in np.flatnonzero(self.count == 0):
            text(f"WARNING: probe {i} at {self.points[i].tolist()} is outside the mesh; it will record NaN")

    def sample(self, u):
        """Array (number of probes, dim), identical on every rank. Collective."""
        with u.dat.vec_ro as x:
            self.matrix.mult(x, self.result)
        local = self.result.getArray(readonly=True).reshape(-1, u.dat.cdim)

        values = np.zeros((len(self.points), u.dat.cdim))
        for i, row in self.owned:
            values[i] = local[row]
        self.comm.Allreduce(MPI.IN_PLACE, values, op=MPI.SUM)

        with np.errstate(invalid="ignore", divide="ignore"):
            return values/self.count[:, None]