"""Files that the spectral solvers write: ParaView output, checkpoints and an animation."""
import base64
import os
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter


class ParaviewFile:
    """vis/<name>.pvd with one .vti file per output time. Open the .pvd file in ParaView."""

    def __init__(self, grid, name="Soln", directory="vis", entries=None):
        self.grid, self.name, self.dir = grid, name, Path(directory)
        self.dir.mkdir(exist_ok=True)
        self.entries = entries if entries is not None else []

    def write(self, t, **fields):
        g = self.grid
        arrays = []
        for key, values in fields.items():
            if values.ndim == 3:    # ParaView wants three components
                values = np.stack([values[0], values[1], np.zeros_like(values[0])])
                data, components = values.transpose(2, 1, 0), 3
            else:
                data, components = values.T, 1
            raw = np.ascontiguousarray(data, dtype="<f4").tobytes()
            text = base64.b64encode(np.uint32(len(raw)).tobytes() + raw).decode()
            arrays.append(f'<DataArray type="Float32" Name="{key}" NumberOfComponents="{components}" '
                          f'format="binary">{text}</DataArray>')

        file = f"{self.name}_{len(self.entries)}.vti"
        extent = f"0 {g.Nx - 1} 0 {g.Ny - 1} 0 0"
        (self.dir / file).write_text(
            '<?xml version="1.0"?>\n<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n'
            f'<ImageData WholeExtent="{extent}" Origin="0 0 0" Spacing="{g.dx} {g.dy} 1">\n'
            f'<Piece Extent="{extent}"><PointData>\n' + "\n".join(arrays)
            + "\n</PointData></Piece></ImageData></VTKFile>\n")
        self.entries.append((float(t), file))
        (self.dir / f"{self.name}.pvd").write_text(
            '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1"><Collection>\n'
            + "\n".join(f'<DataSet timestep="{s}" file="{f}"/>' for s, f in self.entries)
            + "\n</Collection></VTKFile>\n")


class Checkpointer:
    """
    Saves a run to checkpoint/spectral.pkl and continues from it. Same settings as the FEM solvers:
        NSV_CHECKPOINT_MINUTES   minutes between checkpoints        (default 30)
        NSV_STOP_AFTER_HOURS     save and exit after this many hours (default: never)
    """

    def __init__(self, key, directory="checkpoint"):
        self.key = key      # settings that must not change between two jobs
        self.file = Path(directory) / "spectral.pkl"
        self.start = self.last_save = time.perf_counter()
        self.every = 60.0*float(os.environ.get("NSV_CHECKPOINT_MINUTES", 30))
        self.stop_after = 3600.0*float(os.environ.get("NSV_STOP_AFTER_HOURS", "inf"))

    def load(self):
        """The saved state, or None if there is no checkpoint."""
        if not self.file.exists():
            return None
        with open(self.file, "rb") as f:
            key, state = pickle.load(f)
        if key != self.key:
            raise RuntimeError(f"Cannot resume from {self.file}: it was written with {key}, this run has {self.key}")
        return state

    def after_step(self, get_state):
        """Save if one is due. Returns True if the run should stop now."""
        now = time.perf_counter()
        stop = now - self.start > self.stop_after
        if stop or now - self.last_save > self.every:
            self.file.parent.mkdir(exist_ok=True)
            tmp = self.file.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump((self.key, get_state()), f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(self.file)      # a job killed while writing leaves the old file intact
            self.last_save = time.perf_counter()
        return stop


class Animation:
    """Keeps about max_frames small pictures of a field during the run, and writes them as a GIF."""

    def __init__(self, grid, num_steps, max_frames=100, max_points=256):
        self.grid = grid
        self.every = max(num_steps//max_frames, 1)
        self.stride = max(int(np.ceil(max(grid.Nx, grid.Ny)/max_points)), 1)
        self.frames = []

    def add(self, step, t, values):
        if step % self.every == 0:
            self.frames.append((t, values[::self.stride, ::self.stride].astype("f4")))

    def save(self, path, label):
        size = max(max(abs(f).max() for _, f in self.frames), 1e-12)
        fig, ax = plt.subplots(figsize=(8, max(8*self.grid.H/self.grid.L, 2) + 0.8), constrained_layout=True)
        image = ax.imshow(self.frames[0][1].T, extent=[0, self.grid.L, 0, self.grid.H], origin="lower",
                          cmap="RdBu_r", vmin=-size, vmax=size, interpolation="bicubic")
        fig.colorbar(image, ax=ax, label=label)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        title = ax.set_title("t")
        fig.canvas.draw()
        fig.set_layout_engine("none")   # keep the layout of the first frame, which is much faster

        writer = PillowWriter(fps=20)
        with writer.saving(fig, path, dpi=100):
            for t, frame in self.frames:
                image.set_data(frame.T)
                title.set_text(f"t = {t:.3f}")
                writer.grab_frame()
        plt.close(fig)
