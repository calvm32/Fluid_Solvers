"""
Statistics of a flow on a periodic grid. The definitions match processing/statistics, but every
grid point has the same area, so no weights are needed, and the structure function is exact.
"""
import numpy as np


class Pdf:
    """Densities of a few fields that share their bins. The range doubles when a value falls outside."""

    def __init__(self, fields, nbins=200):      # nbins must be a multiple of 4
        self.nbins, self.size, self.samples = nbins, 0.0, 0
        self.prob = np.zeros((fields, nbins))

    @property
    def edges(self):
        size = self.size or 1.0
        return np.linspace(-size, size, self.nbins + 1)

    def add(self, *fields):
        largest = max(float(np.abs(f).max()) for f in fields)
        if self.size == 0.0:
            self.size = 1.2*largest
        while largest > self.size:
            merged = self.prob.reshape(len(fields), -1, 2).sum(axis=2)   # two old bins form one new bin
            self.prob = np.pad(merged, ((0, 0), (self.nbins//4, self.nbins//4)))
            self.size *= 2.0
        for row, f in zip(self.prob, fields):
            row += np.histogram(f, bins=self.edges)[0]/f.size
        self.samples += 1

    def density(self):
        return self.prob/(max(self.samples, 1)*np.diff(self.edges))


class FlowStatistics:

    def __init__(self, grid, r_bins=30):
        self.grid = grid
        self.samples = 0
        self.velocity, self.vorticity = Pdf(2), Pdf(1)

        # structure function: all separations of the grid, sorted into bins of r
        self.r_edges = np.geomspace(0.99*min(grid.dx, grid.dy), 0.25*min(grid.L, grid.H), r_bins + 1)
        rx = grid.L*np.fft.fftfreq(grid.Nx)[:, None]
        ry = grid.H*np.fft.fftfreq(grid.Ny)[None, :]
        self.r = np.sqrt(rx**2 + ry**2)
        safe = np.where(self.r > 0, self.r, 1.0)
        self.rx, self.ry = rx/safe, ry/safe
        self.pairs = np.histogram(self.r, bins=self.r_edges)[0]
        self.s2 = np.zeros(r_bins)

        # energy spectrum: rings of width dk
        self.dk = 2.0*np.pi/max(grid.L, grid.H)
        self.ring = np.rint(np.sqrt(grid.ksq)/self.dk).astype(int)
        self.E = np.zeros(self.ring.max() + 1)

    def sample(self, psi_hat):
        g = self.grid
        u_hat = g.velocity_hat(psi_hat)
        self.velocity.add(*g.to_grid(u_hat))
        self.vorticity.add(g.to_grid(-g.ksq*psi_hat))

        # mean of ((u(x + r) - u(x)) . r/|r|)^2 over all x, from the correlations of the velocity
        def correlation(a, b):
            return np.fft.irfft2(np.conj(a)*b, s=(g.Nx, g.Ny))/(g.Nx*g.Ny)

        uu, vv = (correlation(a, a) for a in u_hat)
        uv = correlation(u_hat[0], u_hat[1]) + correlation(u_hat[1], u_hat[0])
        s2 = 2.0*(self.rx**2*(uu[0, 0] - uu) + self.ry**2*(vv[0, 0] - vv) + self.rx*self.ry*(uv[0, 0] - uv))
        self.s2 += np.histogram(self.r, bins=self.r_edges, weights=s2)[0]

        energy = 0.5*g.mode_energy(u_hat).sum(axis=0)/(g.L*g.H)
        self.E += np.bincount(self.ring.ravel(), weights=energy.ravel(), minlength=len(self.E))/self.dk
        self.samples += 1

    def results(self):
        """Time averages, under the names that plot_nse reads. Bins without any pair or mode are left out."""
        n = max(self.samples, 1)
        r = np.sqrt(self.r_edges[:-1]*self.r_edges[1:])
        some = self.pairs > 0
        rings = np.unique(self.ring[self.grid.keep & (self.grid.ksq > 0)])
        u, v = self.velocity.density()
        return dict(velocity_x=u, velocity_y=v, velocity_edges=self.velocity.edges,
                    omega=self.vorticity.density()[0], omega_edges=self.vorticity.edges,
                    r_vals=r[some], S2=self.s2[some]/self.pairs[some]/n,
                    k_vals=self.dk*rings, E_k=self.E[rings]/n)

    # ---------- checkpoints ----------

    def state(self):
        return dict(samples=self.samples, velocity=self.velocity, vorticity=self.vorticity, s2=self.s2, E=self.E)

    def restore(self, state):
        for name, value in state.items():
            setattr(self, name, value)
