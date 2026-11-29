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


def landscape(ms, errs, curves, path):
    f = np.array([r.f for r in ms.runs])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].scatter(np.maximum(f, 1e-16), errs, s=18)
    ax[0].set_xscale("log")
    ax[0].set(xlabel="stress at local minimum", ylabel="rmsd (A)")
    ax[1].semilogy(np.maximum(np.sort(f), 1e-16), "o-", ms=3)
    ax[1].set(xlabel="start (sorted)", ylabel="stress at local minimum")
    for name, (t, b) in curves.items():
        ax[2].semilogy(t, np.maximum(b, 1e-16), label=name)
    ax[2].set(xlabel="time (s)", ylabel="best stress so far")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
