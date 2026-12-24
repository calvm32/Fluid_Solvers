"""Tests of the spectral solvers. They do not need Firedrake."""
import numpy as np
import pytest

from modules.solvers_spectral.flow import Flow
from modules.solvers_spectral.grid import Grid
from modules.solvers_spectral.heat_2d.make_rhs import make_rhs as heat
from modules.solvers_spectral.navier_stokes_2d.make_rhs import make_rhs as nse
from modules.solvers_spectral.navier_stokes_voigt_2d.make_rhs import make_rhs as nsv
from modules.solvers_spectral.statistics import FlowStatistics, Pdf

BOX = Grid(2*np.pi, 2*np.pi, 32, 24)


def random_flow(grid, seed=0, modes=4):
    rng = np.random.default_rng(seed)
    psi = np.zeros((grid.Nx, grid.Ny))
    for _ in range(8):
        m, n = rng.integers(0, modes, 2)
        psi += rng.normal()*np.cos(2*np.pi*(m*grid.X/grid.L + n*grid.Y/grid.H) + rng.uniform(0, 6))
    return grid.to_hat(psi)


def advance(flow, T, steps):
    for n in range(steps):
        flow.step(n*T/steps, T/steps)
    return flow.u


@pytest.mark.parametrize("solver, order", [("RK4", 4), ("BDF2", 2), ("CN", 2)])
@pytest.mark.parametrize("equation", [heat(BOX), nse(BOX, 0.05), nsv(BOX, 0.05, 0.3)], ids=["heat", "nse", "nsv"])
def test_order_in_time(equation, solver, order):
    """psi = sin(x)sin(y)cos(t) + sin(x)sin(t), with the forcing that makes it exact."""
    a, b = BOX.to_hat(np.sin(BOX.X)*np.sin(BOX.Y)), BOX.to_hat(np.sin(BOX.X))
    mass, decay, explicit = equation

    def exact(t):
        return a*np.cos(t) + b*np.sin(t)

    def forcing(t):
        return mass*(b*np.cos(t) - a*np.sin(t)) + decay*exact(t) - explicit(exact(t))

    errors = [BOX.norm(advance(Flow(equation, forcing, exact(0.0), solver), 1.0, n) - exact(1.0)) for n in (20, 40)]
    assert np.log2(errors[0]/errors[1]) > order - 0.25


@pytest.mark.parametrize("alpha", [0.0, 0.2])
def test_energy_is_conserved_without_viscosity(alpha):
    def energy(psi):
        u = BOX.velocity_hat(psi)
        return BOX.norm(u)**2 + alpha**2*BOX.norm(BOX.ksq*psi)**2

    start = random_flow(BOX)
    end = advance(Flow(nse(BOX, 0.0, alpha), lambda t: 0.0, start, "RK4"), 0.5, 500)
    assert BOX.norm(end - start) > 0.1*BOX.norm(start)      # the flow did change
    assert energy(end) == pytest.approx(energy(start), rel=1e-8)


def test_velocity_and_probes():
    grid = Grid(4.0, 1.0, 40, 20)
    k = 2*np.pi/4.0
    psi = grid.to_hat(np.sin(k*grid.X)*np.cos(2*np.pi*grid.Y))
    x, y = 1.234, 0.567      # not a grid point
    exact = [2*np.pi*np.sin(k*x)*np.sin(2*np.pi*y), k*np.cos(k*x)*np.cos(2*np.pi*y)]
    assert grid.probe_sampler([[x, y, 0]])(grid.velocity_hat(psi))[:, 0] == pytest.approx(exact)


def test_structure_function_and_spectrum():
    psi = random_flow(BOX)
    stats = FlowStatistics(BOX)
    stats.sample(psi)
    result = stats.results()

    # one bin of the structure function, with a loop over all shifts
    u, v = BOX.velocity(psi)
    b = 25
    total, count = 0.0, 0
    for i in range(-BOX.Nx//2, BOX.Nx//2):
        for j in range(-BOX.Ny//2, BOX.Ny//2):
            r = np.hypot(i*BOX.dx, j*BOX.dy)
            if stats.r_edges[b] <= r < stats.r_edges[b + 1]:
                du, dv = (np.roll(w, (-i, -j), (0, 1)) - w for w in (u, v))
                total += np.mean((du*i*BOX.dx/r + dv*j*BOX.dy/r)**2)
                count += 1
    centre = np.sqrt(stats.r_edges[b]*stats.r_edges[b + 1])
    assert result["S2"][np.isclose(result["r_vals"], centre)][0] == pytest.approx(total/count)

    # the integral of E(k) is the mean kinetic energy
    assert result["E_k"].sum()*stats.dk == pytest.approx(0.5*np.mean(u**2 + v**2))


def test_pdf_grows_with_the_data():
    pdf = Pdf(1)
    values = np.random.default_rng(0).normal(size=(200, 200))
    for scale in (0.1, 1.0):
        pdf.add(scale*values)
    assert np.sum(pdf.density()*np.diff(pdf.edges)) == pytest.approx(1.0)
    centres = 0.5*(pdf.edges[1:] + pdf.edges[:-1])
    assert np.sum(pdf.density()*np.diff(pdf.edges)*centres**2) == pytest.approx(0.505, rel=0.02)


def test_box_average_keeps_the_mean():
    values = np.random.default_rng(0).normal(size=(BOX.Nx, BOX.Ny))
    average = BOX.box_average(values, BOX.L/4)
    assert len(np.unique(average.round(12))) == 16
    assert average.mean() == pytest.approx(values.mean())
