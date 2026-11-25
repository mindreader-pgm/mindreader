"""Fitted mode models as small JSON files.

A fitted model is a few hundred numbers, so it is kept as readable JSON rather than a pickle:
the file can be reviewed, diffed and loaded without running code from it. Floats are written
with their full precision, so a reloaded model gives the same predictions.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from mindreader.infosearch.models import ModeModel

FORMAT = 1


def to_dict(m: ModeModel, features: list[str], about: str = "") -> dict:
    """The model's parameters. `features` names the entries of w, in order."""
    if len(features) != len(m.w):
        raise ValueError(f"{len(features)} feature names for {len(m.w)} weights")
    l2_u = m.l2_u.tolist() if isinstance(m.l2_u, np.ndarray) else float(m.l2_u)
    return {
        "format": FORMAT, "about": about, "name": m.name, "K": int(m.K),
        "memoryless": bool(m.memoryless), "features": list(features),
        "p0": m.p0.tolist(),  # initial mode distribution
        "T": m.T.tolist(),  # mode transition within a trial
        "B": None if m.B is None else m.B.tolist(),  # mode transition between a person's trials
        "w": m.w.tolist(),  # shared feature weights
        "z": m.z.tolist(),  # mode deviations in the sum-zero basis, [K-1, features]
        "u": {name: off.tolist() for name, off in sorted(m.u.items())},  # per-site offsets on w
        "l2": {"w": float(m.l2_w), "z": float(m.l2_z), "u": l2_u},
    }


def from_dict(d: dict) -> ModeModel:
    if d.get("format") != FORMAT:
        raise ValueError(f"unknown model format {d.get('format')!r}")
    w = np.array(d["w"], dtype=float)
    if len(d["features"]) != len(w):
        raise ValueError("the feature list and the weights differ in length")
    l2_u = d["l2"]["u"]
    return ModeModel(
        K=int(d["K"]), memoryless=bool(d["memoryless"]), name=d["name"],
        l2_w=float(d["l2"]["w"]), l2_z=float(d["l2"]["z"]),
        l2_u=np.array(l2_u, dtype=float) if isinstance(l2_u, list) else float(l2_u),
        w=w, z=np.array(d["z"], dtype=float).reshape(int(d["K"]) - 1, len(w)),
        T=np.array(d["T"], dtype=float), p0=np.array(d["p0"], dtype=float),
        B=None if d["B"] is None else np.array(d["B"], dtype=float),
        u={name: np.array(off, dtype=float) for name, off in d["u"].items()},
    )


def save(path: Path | str, m: ModeModel, features: list[str], about: str = "") -> None:
    Path(path).write_text(json.dumps(to_dict(m, features, about), indent=1) + "\n")


def load(path: Path | str, name: str | None = None) -> ModeModel:
    """A model from a .json file written by `save`, or the entry `name` of a pickle written by
    the training scripts (their models sit under the key "pooled" or at the top level)."""
    path = Path(path)
    if path.suffix == ".json":
        return from_dict(json.loads(path.read_text()))
    with open(path, "rb") as fh:
        held = pickle.load(fh)
    held = held.get("pooled", held)
    if name not in held:
        raise KeyError(f"{path} holds {sorted(held)}, not {name!r}")
    return held[name]
