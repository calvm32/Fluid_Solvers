from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_heat(data_path):
    """Plot the L2 norm of the temperature from the solver's .npz file."""
    out_dir = Path("plots")
    out_dir.mkdir(exist_ok=True)
    data = np.load(data_path)

    plt.semilogy(data["all_time"], data["energy"], "-o")
    plt.xlabel("time")
    plt.ylabel(r"$\|u\|_{L^2}$")
    plt.title("Temperature norm vs. Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "energy.png", dpi=200)
    plt.close()