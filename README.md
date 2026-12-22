# 2D Ising Model: Metropolis Monte Carlo Simulation

A small Python project that simulates the two-dimensional Ising model with the Metropolis Monte Carlo algorithm and studies its phase transition.

Author: Kumar Chandu Chitturi, B.Tech CSE, IIIT RGUKT Basar

## What it does

The Ising model is a square lattice of spins (+1 or -1) where neighbouring spins prefer to align. At low temperature the spins order (a ferromagnet), and at high temperature they become random. In between there is a phase transition at the critical temperature

    Tc = 2 / ln(1 + sqrt(2)) ≈ 2.269   (units where J = k_B = 1)

The simulation uses periodic boundary conditions and computes, as functions of temperature T and for several lattice sizes L:

| Quantity | Definition |
|---|---|
| Energy per spin | <E> / N |
| Magnetization per spin | <\|M\|> / N |
| Specific heat | C = (<E²> − <E>²) / (N T²) |
| Magnetic susceptibility | χ = (<M²> − <\|M\|>²) / (N T) |

where N = L × L is the number of spins.

## Method

1. Start from a random spin configuration.
2. One Monte Carlo sweep = L × L attempted single-spin flips. For each attempt, pick a random spin and compute the energy change dE if it were flipped.
3. Accept the flip if dE ≤ 0, otherwise accept it with probability exp(−dE / T) (Metropolis rule).
4. Discard the first 1000 sweeps to reach equilibrium, then measure after each of the next 4000 sweeps and average.
5. Repeat for each temperature and each lattice size (L = 8, 16, 32), with more temperature points near Tc.

## How to run

```bash
pip install numpy matplotlib numba
python ising_2d.py
```

Numba is optional. Without it the code still runs, only more slowly.

The script writes two files:

- `ising_results.csv`: all measured values
- `ising_plots.png`: plots of the four quantities against temperature

## Results

![Ising model results](ising_plots.png)

What the plots show:

- Below Tc the magnetization is close to 1 (ordered phase), and above Tc it drops toward 0 (disordered phase).
- The specific heat and susceptibility have peaks near the exact Tc ≈ 2.269.
- The peaks grow as the lattice size L increases, as expected for a phase transition.

## Files

- `ising_2d.py`: the simulation and plotting code
- `ising_results.csv`: output data
- `ising_plots.png`: output plots

## Possible extensions

- Larger lattices (L = 64 and above)
- Binder cumulant to locate Tc more precisely
- Finite-size scaling analysis

## Further reading

- M. E. J. Newman and G. T. Barkema, *Monte Carlo Methods in Statistical Physics*
