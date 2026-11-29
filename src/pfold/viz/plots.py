import matplotlib.pyplot as plt
import numpy as np


def convergence(res, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, r in res.items():
        h = r.hist
        f = np.maximum(h["f"], 1e-16)
        ax[0].semilogy(h["nfev"], f, label=name)
        ax[1].semilogy(h["nfev"], np.maximum(h["gn"], 1e-16), label=name)
        ax[2].semilogy(h["t"], f, label=name)
    ax[0].set(xlabel="evaluations", ylabel="stress")
    ax[1].set(xlabel="evaluations", ylabel="gradient norm")
    ax[2].set(xlabel="time (s)", ylabel="stress")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
