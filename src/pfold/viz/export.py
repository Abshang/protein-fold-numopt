import json

import numpy as np


def export_traj(path, xs, f, ref=None):
    out = {
        "frames": [np.asarray(x).reshape(-1, 3).round(3).tolist() for x in xs],
        "f": [float(v) for v in f],
    }
    if ref is not None:
        out["ref"] = np.asarray(ref).round(3).tolist()
    with open(path, "w") as fh:
        json.dump(out, fh)
