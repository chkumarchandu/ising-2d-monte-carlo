"""
2D Ising model: Metropolis Monte Carlo simulation
--------------------------------------------------
Computes, as functions of temperature T and for several lattice sizes L:
  - energy per spin           <E>/N
  - magnetization per spin    <|M|>/N
  - specific heat per spin    C   = (<E^2> - <E>^2) / (N T^2)
  - magnetic susceptibility   chi = (<M^2> - <|M|>^2) / (N T)
Units: J = k_B = 1. The exact critical temperature is Tc = 2 / ln(1 + sqrt(2)) ~ 2.269.

Run:  python ising_2d.py
Output: ising_results.csv and ising_plots.png in the same folder.
"""

import numpy as np
import matplotlib.pyplot as plt

# Numba makes the loops fast. If it is not installed, the code still works (just slower).
try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap if not (len(args) == 1 and callable(args[0])) else args[0]


@njit(cache=True)
def set_seed(seed):
    np.random.seed(seed)


@njit(cache=True)
def energy(spins):
    """Total energy E = -J * sum over neighbour pairs of s_i * s_j (periodic boundaries)."""
    L = spins.shape[0]
    E = 0.0
    for i in range(L):
        for j in range(L):
            # count only right and down neighbours so each pair is counted once
            E -= spins[i, j] * (spins[i, (j + 1) % L] + spins[(i + 1) % L, j])
    return E


@njit(cache=True)
def sweep(spins, T):
    """One Monte Carlo sweep = L*L attempted single-spin flips (Metropolis rule)."""
    L = spins.shape[0]
    for _ in range(L * L):
        i = np.random.randint(0, L)
        j = np.random.randint(0, L)
        s = spins[i, j]
        neighbours = (spins[(i + 1) % L, j] + spins[(i - 1) % L, j]
                      + spins[i, (j + 1) % L] + spins[i, (j - 1) % L])
        dE = 2.0 * s * neighbours          # energy change if we flip this spin
        # accept if energy goes down, otherwise accept with probability exp(-dE/T)
        if dE <= 0.0 or np.random.random() < np.exp(-dE / T):
            spins[i, j] = -s


@njit(cache=True)
def run_temperature(L, T, n_equil, n_meas):
    """Simulate one lattice at temperature T and return averaged observables."""
    spins = np.where(np.random.random((L, L)) < 0.5, -1, 1).astype(np.int64)
    for _ in range(n_equil):                # let the system reach equilibrium
        sweep(spins, T)

    E_sum = E2_sum = M_abs_sum = M2_sum = 0.0
    for _ in range(n_meas):                 # measure after every sweep
        sweep(spins, T)
        E = energy(spins)
        M = np.sum(spins)
        E_sum += E
        E2_sum += E * E
        M_abs_sum += abs(M)
        M2_sum += M * M

    N = L * L
    E_avg = E_sum / n_meas
    E2_avg = E2_sum / n_meas
    M_abs = M_abs_sum / n_meas
    M2_avg = M2_sum / n_meas

    e = E_avg / N
    m = M_abs / N
    C = (E2_avg - E_avg ** 2) / (N * T ** 2)
    chi = (M2_avg - M_abs ** 2) / (N * T)
    return e, m, C, chi


def main():
    sizes = [8, 16, 32]
    # more temperature points close to Tc, where the interesting physics happens
    temps = np.concatenate([
        np.linspace(1.5, 2.0, 6),
        np.linspace(2.05, 2.6, 23),
        np.linspace(2.7, 3.5, 6),
    ])
    n_equil, n_meas = 1000, 4000
    set_seed(42)

    results = {}
    for L in sizes:
        rows = []
        for T in temps:
            rows.append((T,) + run_temperature(L, T, n_equil, n_meas))
        results[L] = np.array(rows)
        print(f"finished L = {L}")

    # save the numbers
    with open("ising_results.csv", "w") as f:
        f.write("L,T,energy_per_spin,abs_magnetization_per_spin,specific_heat,susceptibility\n")
        for L, data in results.items():
            for row in data:
                f.write(f"{L}," + ",".join(f"{x:.6f}" for x in row) + "\n")

    # plot the four quantities
    Tc = 2.0 / np.log(1.0 + np.sqrt(2.0))
    labels = ["Energy per spin <E>/N", "Magnetization per spin <|M|>/N",
              "Specific heat C", "Susceptibility chi"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for k, ax in enumerate(axes.ravel()):
        for L, data in results.items():
            ax.plot(data[:, 0], data[:, k + 1], "o-", ms=3, label=f"L = {L}")
        ax.axvline(Tc, color="gray", ls="--", lw=1, label="Tc = 2.269")
        ax.set_xlabel("Temperature T (J / k_B)")
        ax.set_ylabel(labels[k])
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("2D Ising model, Metropolis Monte Carlo")
    fig.tight_layout()
    fig.savefig("ising_plots.png", dpi=150)
    print("saved ising_results.csv and ising_plots.png")


if __name__ == "__main__":
    main()
