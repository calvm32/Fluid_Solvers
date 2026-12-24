import matplotlib.pyplot as plt
import numpy as np


def plot_comparison(times, alphas, velocity, vorticity, plot_dir):
    plot_dir.mkdir(exist_ok=True)

    for i, a in enumerate(alphas):
        plt.semilogy(times, velocity[:, i], label=rf"$\alpha$ = {a:g}")
    plt.xlabel("time")
    plt.ylabel(r"$\|u_\alpha - u\|_{L^2} / \|u\|_{L^2}$")
    plt.title("Difference between NSV and NSE over time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_dir / "compare_time.png", dpi=200)
    plt.close()

    for values, name in ((velocity[-1], "velocity"), (vorticity[-1], "vorticity")):
        slope = np.polyfit(np.log(alphas), np.log(values), 1)[0]
        plt.loglog(alphas, values, "-o", label=f"{name}, slope {slope:.2f}")
    plt.xlabel(r"$\alpha$")
    plt.ylabel(r"relative $L^2$ difference from NSE")
    plt.title(f"Difference between NSV and NSE at t = {times[-1]:g}")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig(plot_dir / "compare_alpha.png", dpi=200)
    plt.close()
