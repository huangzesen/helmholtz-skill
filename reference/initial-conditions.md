# Initial Conditions — Creating SPAW Fields

## Overview

The Helmholtz algorithm takes an arbitrary 3D vector field and converges it to a divergence-free, unit-magnitude field. The **quality and physical meaning** of the result depends entirely on the **initial condition** you feed it.

This guide covers common initialization strategies and how to connect the output to MHD simulation codes (especially LAPS).

---

## Strategy 1: Random Field

The simplest approach — produces a "generic" divergence-free unit field with no preferred structure.

```python
import numpy as np
from helmholtz import HelmholtzSolver

grid = (64, 64, 64)
F = np.random.randn(3, *grid)
F = F / np.sqrt(np.sum(F**2, axis=0))

solver = HelmholtzSolver(grid)
for i in range(500):
    F = solver.remove_divergence_k_space(F)
    F = solver.normalize(F)
```

**Pros:** Fast convergence, simple code.
**Cons:** No physical structure — not a switchback, no background field direction.

---

## Strategy 2: Uniform Background + Reversal (Switchback)

This is the paper's approach — the physically meaningful setup for studying SPAWs.

```python
import numpy as np
from helmholtz import HelmholtzSolver

grid = (128, 128, 128)
Nx, Ny, Nz = grid

# Step 1: Uniform background in +x
F = np.zeros((3, *grid))
F[0] = 1.0  # Bx = 1 everywhere

# Step 2: Reverse a spherical central region
cx, cy, cz = Nx//2, Ny//2, Nz//2
radius = 15  # reversal radius in grid points

x = np.arange(Nx)[:, None, None]
y = np.arange(Ny)[None, :, None]
z = np.arange(Nz)[None, None, :]

dist = np.sqrt((x - cx)**2 + (y - cy)**2 + (z - cz)**2)
mask = dist < radius

F[0][mask] = -1.0  # Reverse Bx in the sphere

# Step 3: Add mild noise to smooth the boundary
# (Without noise, the reversal boundary creates delta-function divergence)
noise_amp = 0.1
F += noise_amp * np.random.randn(3, *grid)

# Step 4: Renormalize to unit magnitude
F = F / np.sqrt(np.sum(F**2, axis=0))

# Step 5: Run Helmholtz algorithm
solver = HelmholtzSolver(grid)
for i in range(2000):
    F = solver.remove_divergence_k_space(F)
    F = solver.normalize(F)

# Result: a smooth, divergence-free switchback
np.save('switchback_128.npy', F)
```

### Tuning Parameters

| Parameter | Effect | Typical range |
|-----------|--------|---------------|
| `radius` | Size of the reversed region | 10–30 for 128³ |
| `noise_amp` | Smoothing of the reversal boundary | 0.01–0.3 |
| Background direction | Orientation of the switchback jet | Usually +x or radial |

### Physical Interpretation

The resulting field has:
- A smooth jet-like reversal in Bₓ (the "switchback")
- Constant |B| = 1 everywhere
- ∇ · **B** ≈ 0 (to convergence tolerance)
- The distribution of θ = cos⁻¹(Bₓ) shows a characteristic quadrupole-like structure

---

## Strategy 3: Plane-Wave Perturbation

For studying wave interactions, initialize with a superposition of plane waves:

```python
import numpy as np
from helmholtz import HelmholtzSolver

grid = (128, 128, 128)
Nx, Ny, Nz = grid
L = 2 * np.pi  # domain size

x = np.linspace(0, L, Nx, endpoint=False)
y = np.linspace(0, L, Ny, endpoint=False)
z = np.linspace(0, L, Nz, endpoint=False)
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

# Background + sinusoidal perturbation
F = np.zeros((3, *grid))
F[0] = 1.0
F[1] = 0.3 * np.sin(X) * np.cos(Y)
F[2] = 0.3 * np.cos(X) * np.sin(Z)

F = F / np.sqrt(np.sum(F**2, axis=0))

solver = HelmholtzSolver(grid)
for i in range(1000):
    F = solver.remove_divergence_k_space(F)
    F = solver.normalize(F)
```

---

## Converting to LAPS Input

After running the Helmholtz algorithm, the field is a `numpy` array of shape `(3, Nx, Ny, Nz)` with unit magnitude. To use it as LAPS initial conditions:

1. **Scale to physical units:** Multiply by the desired |B| amplitude (e.g., 100 nT)
2. **Write to Fortran binary:** LAPS reads initial conditions as a binary file
3. **See:** `laps` skill → `reference/initial-conditions.md` for the exact format

```python
# After Helmholtz convergence:
F_physical = F * 100.0  # Scale to 100 nT

# Save as raw binary for LAPS
F_fortran = F_physical.astype(np.float64).transpose(1, 2, 3, 0)  # (Nx, Ny, Nz, 3)
F_fortran.tofile('initial_field.bin')
```

---

## Checkpoint → LAPS Workflow

The project has notebooks for this exact workflow:

| Notebook | Purpose |
|----------|---------|
| `initial_conditions/checkpoint_to_laps.ipynb` | Convert Helmholtz checkpoint to LAPS input |
| `initial_conditions/visualize_contour.ipynb` | Visualize the field before feeding to LAPS |
| `initial_conditions/alfven_wave_packet.ipynb` | Create wave-packet initial conditions |

These notebooks are in the `Helmholtz_algo/` project root, not in the `src/` package.
