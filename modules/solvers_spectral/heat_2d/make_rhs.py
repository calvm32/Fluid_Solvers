def make_rhs(grid):
    """Heat equation u_t = lap(u) + f. Returns (mass, decay, explicit) for solvers_spectral/flow.py."""
    return 1.0, grid.ksq, lambda u_hat: 0.0
