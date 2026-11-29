from dataclasses import dataclass, field

import numpy as np


@dataclass
class GResult:
    x: np.ndarray
    f: float
    hist: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)
