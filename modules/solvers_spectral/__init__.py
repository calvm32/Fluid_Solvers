"""
Fourier spectral solvers on a periodic box. They take the same options and write the same files
as the FEM solvers, need only NumPy and Matplotlib, and run on one process.

    grid.py          transforms, derivatives, norms
    flow.py          one time step with RK4, BDF2 or CN
    timesteppers.py  the time loop: statistics, output, checkpoints
    cda.py           data assimilation
    */make_rhs.py    the equations; a new equation only needs one of these
"""
