"""
Vortex shedding behind a cylinder at Re = 100, checked against published values.

    python3 examples/cylinder.py            # Navier-Stokes
    python3 examples/cylinder.py --np 2     # the same on 2 processes
    python3 examples/cylinder.py --alpha 0.01   # Navier-Stokes-Voigt

The case is 2D-2 of Schaefer and Turek (1996), "Benchmark computations of laminar
flow around a cylinder". Results go to solutions/cylinder (or cylinder_alpha_...).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# The code scales forces with the peak inflow speed (1.5), the benchmark with the mean (1.0)
TO_BENCHMARK = 1.5**2
DIAMETER, MEAN_SPEED = 0.1, 1.0

SETTINGS = {
    "user_expr.scale": 1.5,             # peak inflow speed
    "user_settings.Re": 150.0,          # with the peak speed; 100 with the mean speed
    "user_settings.char_length": DIAMETER,
    "user_settings.T": 8.0,
    "user_settings.sample_every": 2,
    "user_settings.stats_start": 5.0,
    "user_settings.probes": "[[0.5,0.2,0]]",
}


def run(folder, dt, alpha, np_):
    problem = "nse2-fem" if alpha is None else "nsv2-fem"
    settings = dict(SETTINGS, **{"user_settings.dt": dt})
    if alpha is not None:
        settings["user_settings.alpha"] = alpha

    save = [sys.executable, "-m", "modules.scripts.mysave", str(folder), "--problem", problem,
            "--elements", "sv", "--mesh", "cylinder_bary.msh"]
    for key, value in settings.items():
        save += ["--set", f"{key}={value}"]
    solve = [sys.executable, "-m", "modules.scripts.myrun", str(folder)]
    if np_ > 1:
        solve += ["--np", str(np_)]

    if not (folder / "run_info.yaml").exists():
        subprocess.run(save, check=True, cwd=ROOT)
    subprocess.run(solve, check=True, cwd=ROOT)


def benchmark_values(folder):
    """Time, drag, lift (benchmark scaling), and peak drag, peak lift and Strouhal number."""
    data = np.load(folder / "plot_final_data.npz")
    t = data["every_time"]
    drag, lift = TO_BENCHMARK*data["drag"], TO_BENCHMARK*data["lift"]

    late = t > 6.0   # shedding is periodic by then
    tl, l = t[late], lift[late]
    up = np.flatnonzero((l[:-1] < 0) & (l[1:] >= 0))
    crossings = tl[up] - l[up]*(tl[up + 1] - tl[up])/(l[up + 1] - l[up])
    strouhal = DIAMETER/(MEAN_SPEED*np.diff(crossings).mean()) if len(crossings) > 1 else np.nan
    return t, drag, lift, (drag[late].max(), l.max(), strouhal)


def last_vorticity(folder):
    """Points, triangles and vorticity of the last frame, from the ParaView output."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    frames = sorted((folder/"vis"/"Soln").glob("Soln_*vtu"), key=lambda f: int(f.stem.split("_")[1]))
    reader = vtk.vtkXMLPUnstructuredGridReader() if frames[-1].suffix == ".pvtu" else vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(frames[-1]))
    reader.Update()
    names = reader.GetOutput().GetPointData()
    velocity = next(names.GetArrayName(i) for i in range(names.GetNumberOfArrays())
                    if names.GetArray(i).GetNumberOfComponents() == 3)

    merge = vtk.vtkCleanUnstructuredGrid()   # one point per node, so that the gradient is averaged there
    merge.SetInputConnection(reader.GetOutputPort())
    grad = vtk.vtkGradientFilter()
    grad.SetInputConnection(merge.GetOutputPort())
    grad.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, velocity)
    grad.ComputeVorticityOn()
    grad.SetVorticityArrayName("omega")
    surface = vtk.vtkGeometryFilter()
    surface.SetInputConnection(grad.GetOutputPort())
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(surface.GetOutputPort())
    triangles.Update()
    out = triangles.GetOutput()
    points = vtk_to_numpy(out.GetPoints().GetData())
    cells = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return points, cells, vtk_to_numpy(out.GetPointData().GetArray("omega"))[:, 2]


def draw(folder, t, drag, lift):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 4), height_ratios=[1.6, 1], layout="constrained")

    points, cells, omega = last_vorticity(folder)
    image = top.tripcolor(points[:, 0], points[:, 1], cells, omega, cmap="RdBu_r", vmin=-40, vmax=40,
                          shading="gouraud", rasterized=True)
    top.set_aspect("equal")
    top.set_axis_off()
    top.set_title("Vorticity", loc="left")
    fig.colorbar(image, ax=top, shrink=0.7, pad=0.01, extend="both")

    bottom.plot(t, drag, label="drag")
    bottom.plot(t, lift, label="lift")
    bottom.set(xlabel="time", ylabel="coefficient", xlim=(t[0], t[-1]), ylim=(-1.5, 4))
    bottom.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    bottom.spines[["top", "right"]].set_visible(False)

    fig.savefig(folder/"cylinder.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Cylinder benchmark at Re = 100")
    parser.add_argument("--np", type=int, default=1, help="MPI processes")
    parser.add_argument("--dt", type=float, default=0.005, help="time step")
    parser.add_argument("--alpha", type=float, help="Voigt constant (default: plain Navier-Stokes)")
    args = parser.parse_args()

    name = "cylinder" if args.alpha is None else f"cylinder_alpha_{args.alpha:g}"
    folder = ROOT/"solutions"/(name if args.dt == 0.005 else f"{name}_dt_{args.dt:g}")
    run(folder, args.dt, args.alpha, args.np)

    t, drag, lift, values = benchmark_values(folder)
    draw(folder, t, drag, lift)

    print(f"\n{'':18}{'this run':>10}   published range")
    for label, value, low, high in zip(("peak drag", "peak lift", "Strouhal number"), values,
                                       (3.22, 0.99, 0.295), (3.24, 1.01, 0.305)):
        print(f"{label:18}{value:10.4f}   {low} to {high}")
    if args.alpha is not None:
        print("The published values are for Navier-Stokes, so they only apply as alpha goes to 0.")
    print(f"\nPicture: {folder/'cylinder.png'}")


if __name__ == "__main__":
    main()
