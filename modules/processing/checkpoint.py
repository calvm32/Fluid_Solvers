"""
Checkpoint / restart for the BDF2 timestepper.

Every rank writes its own part of the state, so a run must be resumed with the
SAME number of MPI ranks and the SAME mesh. This is checked on resume.

Two slots are used in turn and "LATEST" is only updated once a slot is complete,
so a job killed in the middle of writing still leaves a good checkpoint behind.

Environment variables (both optional):
    NSV_CHECKPOINT_MINUTES   minutes between checkpoints        (default 30)
    NSV_STOP_AFTER_HOURS     save and exit after this many hours (default: never)
"""

import copy
import os
import pickle
import time
from pathlib import Path

import numpy as np
from firedrake import CheckpointFile, Mesh

# large per-field views that are rebuilt on startup rather than saved
SKIP_ATTRS = ("coords", "values", "prob", "weights")


def load_mesh(msh_path, directory="checkpoint"):
    """
    Read a .msh file so that every job in a chain splits it between ranks identically.

    Firedrake can partition the same .msh differently on each launch. The first job
    therefore stores the distributed mesh, and every job (the first included) uses it.
    """
    path = Path(directory) / "mesh.h5"
    mesh = Mesh(str(msh_path), name="fluid")
    comm = mesh.comm
    if not comm.bcast(path.exists(), root=0):
        if comm.rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
        comm.Barrier()
        tmp = path.with_name("mesh_tmp.h5")
        with CheckpointFile(str(tmp), "w", comm=comm) as f:
            f.save_mesh(mesh)
        if comm.rank == 0:
            tmp.replace(path)
        comm.Barrier()
    with CheckpointFile(str(path), "r", comm=comm) as f:
        return f.load_mesh("fluid")


def _numbering(fields):
    # which local dofs belong to which local cell, for every subspace
    space = next(iter(fields.values())).function_space()
    return [np.array(sub.cell_node_map().values_with_halo) for sub in space]


def _sampler_state(obj):
    arrays, dicts, rngs = {}, {}, {}
    for k, v in vars(obj).items():
        if k in SKIP_ATTRS:
            continue
        if isinstance(v, np.ndarray):
            arrays[k] = np.array(v)
        elif isinstance(v, dict):
            dicts[k] = copy.deepcopy(v)
        elif isinstance(v, np.random.Generator):
            rngs[k] = v.bit_generator.state
    return arrays, dicts, rngs


def _restore_sampler(obj, saved):
    arrays, dicts, rngs = saved
    for k, v in arrays.items():
        getattr(obj, k)[...] = v
    for k, v in dicts.items():
        setattr(obj, k, v)
    for k, state in rngs.items():
        getattr(obj, k).bit_generator.state = state


class Checkpointer:

    def __init__(self, mesh, fields, lists, samplers, directory="checkpoint"):
        self.comm = mesh.comm
        self.coords = np.array(mesh.coordinates.dat.data_ro)  # identifies this rank's piece of the mesh
        self.fields = fields            # {name: mixed Function}
        self.numbering = _numbering(fields)
        self.lists = lists              # {name: python list}
        self.samplers = samplers        # {name: statistics object}
        self.dir = Path(directory)

        self.start = time.perf_counter()
        self.last_save = self.start
        self.every = 60.0 * float(os.environ.get("NSV_CHECKPOINT_MINUTES", 30))
        self.stop_after = 3600.0 * float(os.environ.get("NSV_STOP_AFTER_HOURS", "inf"))
        self.slot = 0

    def _file(self, slot):
        return self.dir / f"slot{slot}" / f"rank{self.comm.rank:05d}.pkl"

    def save(self, step, t):
        slot = self.slot
        self._file(slot).parent.mkdir(parents=True, exist_ok=True)

        state = {
            "size": self.comm.size,
            "step": step,
            "t": t,
            "coords": self.coords,
            "numbering": self.numbering,
            "fields": {
                name: [np.array(d.data_ro) for d in f.dat]
                for name, f in self.fields.items()
            },
            "samplers": {k: _sampler_state(s) for k, s in self.samplers.items()},
            # identical on every rank, so only rank 0 stores them
            "lists": self.lists if self.comm.rank == 0 else None,
        }
        with open(self._file(slot), "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

        self.comm.Barrier()
        if self.comm.rank == 0:
            tmp = self.dir / "LATEST.tmp"
            tmp.write_text(str(slot))
            tmp.replace(self.dir / "LATEST")
        self.comm.Barrier()

        self.slot = 1 - slot
        self.last_save = time.perf_counter()

    def load(self):
        """Restore the state in place. Returns (step, t), or None if there is no checkpoint."""
        latest = None
        if self.comm.rank == 0 and (self.dir / "LATEST").exists():
            latest = int((self.dir / "LATEST").read_text())
        latest = self.comm.bcast(latest, root=0)
        if latest is None:
            return None

        state, problem = None, None
        try:
            with open(self._file(latest), "rb") as f:
                state = pickle.load(f)
            if state["size"] != self.comm.size:
                problem = f"it was written with {state['size']} ranks, this run has {self.comm.size}"
            elif not (np.array_equal(state["coords"], self.coords)
                      and all(map(np.array_equal, state["numbering"], self.numbering))):
                problem = "the mesh or its partition is different"
        except FileNotFoundError:
            problem = "a rank file is missing (was the number of ranks changed?)"
        problems = [p for p in self.comm.allgather(problem) if p]
        if problems:
            raise RuntimeError(f"Cannot resume from {self.dir}: {problems[0]}")

        for name, f in self.fields.items():
            for d, saved in zip(f.dat, state["fields"][name]):
                d.data_wo[...] = saved
        for name, s in self.samplers.items():
            _restore_sampler(s, state["samplers"][name])

        saved_lists = self.comm.bcast(state["lists"], root=0)
        for name, lst in self.lists.items():
            lst[:] = saved_lists[name]

        self.slot = 1 - latest
        return state["step"], state["t"]

    def after_step(self, step, t):
        """Save if one is due. Returns True if the run should stop now."""
        now = time.perf_counter()
        # rank 0 decides, so that all ranks agree
        stop, due = self.comm.bcast(
            (now - self.start > self.stop_after, now - self.last_save > self.every), root=0
        )
        if stop or due:
            self.save(step, t)
        return stop