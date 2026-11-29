import json

import numpy as np

from ..geometry.chirality import FLIP, hand_tor
from ..geometry.kabsch import align


def aligned_frames(xs, fin, X):
    sg = FLIP if hand_tor(fin.reshape(-1, 3)) < 0 else 1.0
    return [align(f.reshape(-1, 3) * sg, X) for f in xs]


def export_traj(path, xs, f, ref=None):
    out = {
        "frames": [np.asarray(x).reshape(-1, 3).round(3).tolist() for x in xs],
        "f": [float(v) for v in f],
    }
    if ref is not None:
        out["ref"] = np.asarray(ref).round(3).tolist()
    with open(path, "w") as fh:
        json.dump(out, fh)
