import matplotlib.pyplot as plt


def plot_cda(times, rel_errors, mu, H_obs, plot_dir):
    plot_dir.mkdir(exist_ok=True)
    plt.semilogy(times, rel_errors)
    plt.xlabel("time")
    plt.ylabel(r"$\|u_{ref}-w\|_{L^2} / \|u_{ref}\|_{L^2}$")
    plt.title(f"Data assimilation error, mu = {mu:g}, H = {H_obs:g}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_dir / "cda_error.png", dpi=200)
    plt.close()
