"""The periodic box [0, L] x [0, H]: transforms, derivatives, norms, box averages and probes."""
import numpy as np


class Grid:
    """
    Nx by Ny points, first index x. Fields have shape (Nx, Ny). Their transforms (from rfft2)
    have shape (Nx, Ny//2 + 1) and always leave out the upper third of the modes, so that
    products of two fields are free of aliasing errors (2/3 rule).
    """

    def __init__(self, L, H, Nx, Ny):
        self.L, self.H, self.Nx, self.Ny = float(L), float(H), int(Nx), int(Ny)
        self.dx, self.dy = self.L/self.Nx, self.H/self.Ny
        self.x, self.y = self.dx*np.arange(self.Nx), self.dy*np.arange(self.Ny)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

        mx, my = np.fft.fftfreq(self.Nx, 1.0/self.Nx), np.arange(self.Ny//2 + 1)
        self.keep = (np.abs(mx) < self.Nx/3)[:, None] & (my < self.Ny/3)[None, :]
        self.kx = 2.0*np.pi/self.L*mx[:, None]
        self.ky = 2.0*np.pi/self.H*my[None, :]
        self.ksq = self.kx**2 + self.ky**2
        self.inv_ksq = np.divide(1.0, self.ksq, out=np.zeros_like(self.ksq), where=self.ksq > 0)

        # rfft2 stores only half of the modes. The other half counts through this factor.
        self.half = np.where(my == 0, 1.0, 2.0)[None, :]

    # ---------- transforms ----------

    def to_hat(self, values):
        values = np.broadcast_to(np.asarray(values, dtype=float), (self.Nx, self.Ny))
        return np.fft.rfft2(values)*self.keep

    def to_grid(self, u_hat):
        return np.fft.irfft2(u_hat, s=(self.Nx, self.Ny))

    # ---------- streamfunction: u = -psi_y, v = psi_x, vorticity = lap(psi) ----------

    def velocity_hat(self, psi_hat):
        return np.stack([-1j*self.ky*psi_hat, 1j*self.kx*psi_hat])

    def velocity(self, psi_hat):
        return self.to_grid(self.velocity_hat(psi_hat))

    # ---------- integrals ----------

    def mode_energy(self, u_hat):
        """|u_hat|^2 per mode, scaled so that the sum is the integral of u^2 over the box."""
        return self.half*np.abs(u_hat)**2*self.L*self.H/(self.Nx*self.Ny)**2

    def norm(self, u_hat):
        """L2 norm of a scalar, or of a vector with its components on the first axis."""
        return float(np.sqrt(self.mode_energy(u_hat).sum()))

    # ---------- observations and probes ----------

    def box_average(self, values, H_obs):
        """I_H for data assimilation: the average over boxes of side about H_obs, on the grid."""
        boxes = [max(int(np.rint(side/H_obs)), 1) for side in (self.L, self.H)]
        ix = np.minimum((self.x/self.L*boxes[0] + 1e-9).astype(int), boxes[0] - 1)
        iy = np.minimum((self.y/self.H*boxes[1] + 1e-9).astype(int), boxes[1] - 1)
        box = (ix[:, None]*boxes[1] + iy[None, :]).ravel()
        n = boxes[0]*boxes[1]
        count = np.maximum(np.bincount(box, minlength=n), 1)
        return (np.bincount(box, weights=values.ravel(), minlength=n)/count)[box].reshape(values.shape)

    def probe_sampler(self, points):
        """Function that evaluates a transform exactly at the points, also between grid points."""
        points = np.array([p[:2] for p in points], dtype=float).reshape(-1, 2)
        ex = np.exp(1j*points[:, :1]*self.kx.T)
        ey = self.half*np.exp(1j*points[:, 1:]*self.ky)

        def sample(u_hat):
            return np.sum((ex @ u_hat)*ey, axis=-1).real/(self.Nx*self.Ny)

        return sample
