---
name: helmholtz
description: >
  Python implementation of the Helmholtz algorithm — an iterative alternating-projection
  method for constructing divergence-free, constant-magnitude 3D vector fields. Used to
  generate spherically polarized Alfvén wave (SPAW) initial conditions for MHD simulations
  (e.g. LAPS). Progressive disclosure — start here for routing, drill into reference/ for depth.
version: 1.0.0
tags:
  - physics
  - python
  - numpy
  - mhd
  - plasma
  - helmholtz
  - alfven
  - divergence-free
  - spectral-methods
  - fft
---

# Helmholtz Algorithm — Python Solver

> **What it does:** Given an arbitrary 3D vector field, iteratively projects it onto the intersection of (1) divergence-free space and (2) constant-magnitude (unit) space. The result is a smooth, divergence-free, unit-magnitude field suitable as initial conditions for SPAW simulations.

> **Who this skill is for:** Agents and researchers who need to generate or understand SPAW initial conditions — the Helmholtz algorithm is the bridge between an arbitrary guess field and a physically valid MHD initial condition.

> **Source:** `Helmholtz_algo/src/helmholtz.py` (current, 153 lines)
> **Paper:** NSF proposal — "Spherically Polarized Alfvénic fluctuations and solar wind acceleration" (see `Helmholtz_algo/documents/helmholtz-algo-paper-version/spherical_polarization.tex`)

---

## Quick Decision Tree

```
"What do I need?"
│
├─ 🆕 First time — what is the Helmholtz algorithm and why do I need it?
│  └─ Read: reference/algorithm.md
│     (math background, iterative projection, convergence theory)
│
├─ 🔧 I want to use the solver — install, configure, run
│  ├─ Installation and first run
│  │  └─ Read: reference/getting-started.md
│  ├─ Full API reference (HelmholtzSolver class)
│  │  └─ Read: reference/api-reference.md
│  └─ Creating initial conditions for my simulation
│     └─ Read: reference/initial-conditions.md
│
├─ 📊 Monitoring convergence and tuning parameters
│  └─ Read: reference/convergence.md
│     (metrics, stopping criteria, fast mode, troubleshooting convergence)
│
├─ 💾 Saving, loading, and resuming long runs
│  └─ Read: reference/checkpointing.md
│
└─ ❓ Something is wrong — diverging, NaN, slow, bad results
   └─ Read: reference/troubleshooting.md
```

---

## At a Glance

**Core class:** `HelmholtzSolver(grid_shape, spacing=None)`

**Two projections per iteration:**

| Step | What it does | Method |
|------|-------------|--------|
| **P_A** — Divergence removal | G = F − ∇φ where ∇²φ = ∇·F | `remove_divergence_k_space(F)` |
| **P_B** — Normalization | F' = G / \|G\| | `normalize(F)` |

**Iteration:** Apply P_A then P_B, repeat until convergence.

**Math guarantee:** Alternating projections onto the intersection of two constraint sets in Hilbert space:
- A = { F : ∇·F = 0 } (divergence-free)
- B = { F : \|F\| = 1 } (unit magnitude)

Although B is non-convex and formal convergence is not guaranteed, numerical tests show robust monotonic decay of ∇·F.

**Key implementation detail:** The solver works directly in Fourier space for divergence removal (`remove_divergence_k_space`), computing the Helmholtz projection as a single k-space operation — no explicit Poisson solve or gradient computation needed.

---

## Codebase Layout

```
Helmholtz_algo/
├── src/
│   ├── helmholtz.py          ← Current solver (153 lines, core only)
│   └── __init__.py           ← Package exports (broken — see note below)
├── tests/
│   └── test_solver.py        ← Pytest suite (tests older API — see troubleshooting)
├── documents/
│   └── helmholtz-algo-paper-version/
│       ├── spherical_polarization.tex   ← Paper with full algorithm derivation
│       └── figures/                     ← Figures from the paper
└── IMPROVEMENTS.md           ← Planned improvements doc (fast mode, tolerance, ETA)
```

> **⚠ Note on codebase state:** The current `helmholtz.py` is a stripped-down core (v0.1.0). The `__init__.py` imports `StepInfo` and `utils` modules that no longer exist on disk. The test file references older API methods (`remove_divergence`, `_gradient`, `_solve_poisson`, `run_with_autosave`) from a previous version. The `IMPROVEMENTS.md` describes planned enhancements (fast mode, tolerance-based stopping, progress tracking) that are not yet implemented. See `reference/troubleshooting.md` for details.

---

## Dependencies

```python
numpy  # Core — FFT, array operations
# Optional:
# h5py       — For HDF5 checkpointing (planned, not in current code)
# matplotlib — For visualization
# pandas     — For history analysis (planned)
```

Minimal install: just `numpy`.

---

## Quick Example

```python
import numpy as np
from helmholtz import HelmholtzSolver

# 1. Create a random initial field (3-component, 3D grid)
grid = (64, 64, 64)
F = np.random.randn(3, *grid)

# 2. Normalize to unit magnitude
F = F / np.sqrt(np.sum(F**2, axis=0))

# 3. Run Helmholtz iterations
solver = HelmholtzSolver(grid)
for i in range(1000):
    F = solver.remove_divergence_k_space(F)  # P_A
    F = solver.normalize(F)                   # P_B

# 4. Check divergence
F_hat = np.fft.fftn(F, axes=(1, 2, 3), norm='forward')
div = np.fft.ifftn(
    1j*solver.kx*F_hat[0] + 1j*solver.ky*F_hat[1] + 1j*solver.kz*F_hat[2],
    norm='forward'
).real
print(f"max|∇·F| = {np.max(np.abs(div)):.2e}")
```

For a guided walkthrough, read `reference/getting-started.md`.
