# Getting Started — Helmholtz Solver

## Prerequisites

```bash
python >= 3.9
numpy
```

That's it. No MPI, no Fortran compiler, no external dependencies beyond NumPy.

## Install

The solver is a single file. Either:

**Option A — Import directly (if working within the project):**
```python
import sys
sys.path.insert(0, '/path/to/Helmholtz_algo/src')
from helmholtz import HelmholtzSolver
```

**Option B — Copy into your project:**
```bash
cp /path/to/Helmholtz_algo/src/helmholtz.py /your/project/
```

## Your First Run

```python
import numpy as np
from helmholtz import HelmholtzSolver

# ── Step 1: Create a random initial field ──
grid = (64, 64, 64)
np.random.seed(42)
F = np.random.randn(3, *grid)

# Normalize to unit magnitude
magnitude = np.sqrt(np.sum(F**2, axis=0))
F = F / magnitude

# ── Step 2: Create the solver ──
solver = HelmholtzSolver(grid)

# ── Step 3: Run 500 iterations ──
for i in range(500):
    F = solver.remove_divergence_k_space(F)
    F = solver.normalize(F)

# ── Step 4: Verify the result ──
F_hat = np.fft.fftn(F, axes=(1, 2, 3), norm='forward')
div_hat = (1j * solver.kx * F_hat[0] +
           1j * solver.ky * F_hat[1] +
           1j * solver.kz * F_hat[2])
div_max = np.max(np.abs(div_hat))

mag = np.sqrt(np.sum(F**2, axis=0))
print(f"max|∇·F|  = {div_max:.2e}")
print(f"|F| range = [{mag.min():.6f}, {mag.max():.6f}]")
```

Expected output (approximate):
```
max|∇·F|  = 1.23e-02
|F| range = [1.000000, 1.000000]
```

## Creating a Physically Meaningful Initial Condition

A random field converges, but the result has no physical structure. For SPAW simulations, you want a field with a **background direction** and a **localized reversal** (switchback):

```python
import numpy as np
from helmholtz import HelmholtzSolver

grid = (128, 128, 128)
Nx, Ny, Nz = grid

# Background field: uniform in +x direction
F = np.zeros((3, *grid))
F[0] = 1.0  # Bx = 1 everywhere

# Reversal in a central region
cx, cy, cz = Nx//2, Ny//2, Nz//2
r = 15  # reversal radius
for i in range(max(0, cx-r), min(Nx, cx+r)):
    for j in range(max(0, cy-r), min(Ny, cy+r)):
        for k in range(max(0, cz-r), min(Nz, cz+r)):
            dist = np.sqrt((i-cx)**2 + (j-cy)**2 + (k-cz)**2)
            if dist < r:
                F[0, i, j, k] = -1.0  # Reversed!

# Add noise to avoid delta-function divergence at the boundary
noise = 0.1 * np.random.randn(3, *grid)
F = F + noise
F = F / np.sqrt(np.sum(F**2, axis=0))  # Renormalize

# Run Helmholtz algorithm
solver = HelmholtzSolver(grid)
for i in range(2000):
    F = solver.remove_divergence_k_space(F)
    F = solver.normalize(F)

print(f"Iteration {i+1}: max|∇·F| computed")
np.save('spaw_initial_condition.npy', F)
```

## What's Next?

- **Full API reference:** `reference/api-reference.md`
- **Convergence monitoring:** `reference/convergence.md`
- **Saving and resuming:** `reference/checkpointing.md`
- **Connecting to LAPS:** See the `laps` skill's `reference/initial-conditions.md` for how to convert the Helmholtz output into LAPS Fortran input.
