import numpy as np
import pytest


@pytest.fixture
def helix():
    t = np.arange(30) * 100.0 * np.pi / 180.0
    return np.c_[2.3 * np.cos(t), 2.3 * np.sin(t), 1.5 * np.arange(30)]
