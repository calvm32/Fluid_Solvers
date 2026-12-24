import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_nse(data_path):

    # ---------
    # Load data
    # ---------

    out_dir = Path("plots")
    out_dir.mkdir(exist_ok=True)

    data = np.load(data_path)

    # unpack
    all_time = data["all_time"]
    energy = data["energy"]
    div = data["divergence"]

    every_time = data["every_time"]
    palinstrophy = data["palinstrophy"]
    stream_func = data["stream_func"]
    enstrophy = data["enstrophy"]
    lift = data["lift"]
    drag = data["drag"]

    velocity_x = data["velocity_x"]
    velocity_y = data["velocity_y"]
    omega = data["omega"]

    r_vals = data["r_vals"]
    S2 = data["S2"]

    probes = data["probes"]
    values_at_probes = data["values_at_probes"]

    # ----------
    # Divergence
    # ----------

    plt.semilogy(all_time, div, "-o")
    plt.xlabel("time")
    plt.ylabel(r"$\|\nabla\cdot u\|_{L^2}$")
    plt.title("Divergence vs. Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "divergence.png", dpi=200)
    plt.close()

    # ------
    # Energy
    # ------

    plt.semilogy(all_time[10:], energy[10:], "-o")
    plt.xlabel("time")
    plt.ylabel(r"$\|u\|_{L^2}$  (energy = half its square)")
    plt.title("Velocity norm vs. Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "energy.png", dpi=200)
    plt.close()

    # ------------
    # Palinstrophy
    # ------------

    plt.semilogy(every_time, palinstrophy, "-o")
    plt.xlabel("time")
    plt.ylabel(r"$\|\nabla\omega\|_{L^2}$  (palinstrophy = half its square)")
    plt.title("Vorticity gradient norm vs. Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "palinstrophy.png", dpi=200)
    plt.close()

    # ---------------
    # Stream function
    # ---------------

    plt.semilogy(every_time, stream_func, "-o")
    plt.xlabel("time")
    plt.ylabel(r"$\|\psi\|_{L^2}$")
    plt.title("Stream Function vs. Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "stream_func.png", dpi=200)
    plt.close()

    # ---------
    # Enstrophy
    # ---------

    plt.semilogy(every_time, enstrophy, "-o")
    plt.xlabel("time")
    plt.ylabel(r"$\|\omega\|_{L^2}$  (enstrophy = half its square)")
    plt.title("Vorticity norm vs. Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "enstrophy.png", dpi=200)
    plt.close()

    # ----
    # PDFs
    # ----

    plt.stairs(velocity_x, data["velocity_edges"])
    plt.yscale("log")
    plt.title("Velocity-x Probability Density Function")
    plt.grid(True)
    plt.savefig(out_dir / "velx_pdf.png", dpi=200)
    plt.close()

    plt.stairs(velocity_y, data["velocity_edges"])
    plt.yscale("log")
    plt.title("Velocity-y Probability Density Function")
    plt.grid(True)
    plt.savefig(out_dir / "vely_pdf.png", dpi=200)
    plt.close()

    plt.stairs(omega, data["omega_edges"])
    plt.yscale("log")
    plt.title("Vorticity Probability Density Function")
    plt.grid(True)
    plt.savefig(out_dir / "omega_pdf.png", dpi=200)
    plt.close()

    # ------------------
    # Structure function
    # ------------------

    plt.plot(r_vals, S2, "-o")
    plt.xlabel("r")
    plt.ylabel("S2")
    plt.title("Structure Function")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "structure.png", dpi=200)
    plt.close()

    # -------------------
    # Lift and drag funcs
    # -------------------

    plt.plot(every_time, lift, "-o")
    plt.xlabel("time")
    plt.ylabel("Lift Coefficient")
    plt.title("Lift Coefficient vs. Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "lift.png", dpi=200)
    plt.close()

    plt.plot(every_time, drag, "-o")
    plt.xlabel("time")
    plt.ylabel("Drag Coefficient")
    plt.title("Drag Coefficient vs. Time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "drag.png", dpi=200)
    plt.close()

    # ---------------
    # Energy spectrum
    # ---------------

    # 1D streamwise spectrum E11(k) from the probe time series, using
    # Taylor's hypothesis (k = 2 pi f / U). Only meaningful where the
    # fluctuations are small compared to the mean velocity U.
    if len(values_at_probes) != 0:
        probe_time = data["probe_time"]
        keep = probe_time >= probe_time[0] + 0.5*(probe_time[-1] - probe_time[0])
        dt = (probe_time[-1] - probe_time[0])/(len(probe_time) - 1)

        for i in range(len(probes)):

            ux = values_at_probes[keep, i, 0]
            U_mean = np.mean(ux)
            N = len(ux)
            if N < 16 or not U_mean > 0:   # also skips probes outside the mesh (NaN)
                print(f"probe {i}: skipped (mean velocity {U_mean:.3g}, {N} samples)")
                continue

            # Hann window, since the record is not periodic
            w = np.hanning(N)
            u_hat = np.fft.rfft(w*(ux - U_mean))[1:]
            f = np.fft.rfftfreq(N, d=dt)[1:]
            E_f = 2*dt*np.abs(u_hat)**2/np.sum(w**2)

            k = 2*np.pi*f/U_mean
            E_k = E_f*U_mean/(2*np.pi)

            plt.loglog(k, E_k, label="E11(k)")
            m = len(k)//20
            for p, style in ((-5/3, "--"), (-3, ":")):
                plt.loglog(k[1:], E_k[m]*(k[1:]/k[m])**p, style, label=f"k^{p:.3g}")
            plt.xlabel("k")
            plt.ylabel("E11(k)")
            plt.title(f"Streamwise spectrum at ({probes[i][0]:g}, {probes[i][1]:g})")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(out_dir / f"spectrum_probe{i}.png", dpi=200)
            plt.close()
