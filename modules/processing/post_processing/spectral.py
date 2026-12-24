from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_flow_balance(data_path):
    """Two plots that only the spectral solvers can make: the enstrophy balance and E(k)."""
    out_dir = Path("plots")
    out_dir.mkdir(exist_ok=True)
    data = np.load(data_path)

    # Without forcing: d/dt (|w|^2 + alpha^2 |grad w|^2)/2 = -nu |grad w|^2
    time, w, grad_w = data["every_time"], data["enstrophy"], data["palinstrophy"]
    if len(time) > 2:
        change = np.gradient(0.5*(w**2 + float(data["alpha"])**2*grad_w**2), time)
        plt.plot(time, change, "--", label="rate of change")
        plt.plot(time, -float(data["nu"])*grad_w**2, linewidth=2.5, alpha=0.6, label="viscous dissipation")
        plt.xlabel("time")
        plt.title("Enstrophy balance (the lines agree without forcing)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_dir / "enstrophy_balance.png", dpi=200)
        plt.close()

    k, E = data["k_vals"], data["E_k"]
    keep = E > 1e-20*E.max()
    k, E = k[keep], E[keep]
    if len(k) > 3:
        plt.loglog(k, E, "-o", markersize=3, label="E(k)")
        peak = np.argmax(E[1:]) + 1
        plt.loglog(k[peak:], E[peak]*(k[peak:]/k[peak])**-3.0, ":", label="k^-3")
        plt.xlabel("k")
        plt.ylabel("E(k)")
        plt.title("Energy spectrum")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_dir / "energy_spectrum.png", dpi=200)
        plt.close()
