import numpy as np


def make_rhs(grid, nu, alpha=0.0):
    """
    2D Navier-Stokes for the streamfunction psi, with u = (-psi_y, psi_x) and w = lap(psi):

        psi_t = -lap^{-1}(u . grad(w)) + nu*lap(psi) + f

    alpha > 0 gives Navier-Stokes-Voigt, where psi_t becomes (1 - alpha^2 lap) psi_t.
    Returns (mass, decay, explicit) for solvers_spectral/flow.py.
    """
    mass = 1.0 + alpha**2*grid.ksq
    decay = nu*grid.ksq

    def explicit(psi_hat):
        w_hat = -grid.ksq*psi_hat
        u, v = grid.velocity(psi_hat)
        w_x, w_y = grid.to_grid(np.stack([1j*grid.kx*w_hat, 1j*grid.ky*w_hat]))
        return grid.inv_ksq*grid.to_hat(u*w_x + v*w_y)

    return mass, decay, explicit
