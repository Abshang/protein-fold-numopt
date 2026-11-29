import matplotlib.pyplot as plt
import numpy as np


def convergence(res, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, r in res.items():
        nf = r.hist["nfev"]
        ax[0].semilogy(nf, np.maximum(r.hist["f"], 1e-16), label=name)
        ax[1].semilogy(nf, np.maximum(r.hist["gn"], 1e-16), label=name)
    ax[0].set(xlabel="function evaluations", ylabel="stress")
    ax[1].set(xlabel="function evaluations", ylabel="gradient norm")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
