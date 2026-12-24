from modules.solvers_spectral.navier_stokes_2d.make_rhs import make_rhs as make_rhs_nse


def make_rhs(grid, nu, alpha):
    """2D Navier-Stokes-Voigt: the Navier-Stokes terms, with alpha^2 lap(u_t) in the mass."""
    return make_rhs_nse(grid, nu, alpha)
