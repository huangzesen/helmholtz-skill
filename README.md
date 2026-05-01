# Helmholtz Skill

A **LingTai progressive-disclosure skill** for the [Helmholtz algorithm](https://github.com/huangzesen/helmholtz-skill) — a Python solver that constructs divergence-free, constant-magnitude 3D vector fields via iterative alternating projection.

> **Use case:** Generate spherically polarized Alfvén wave (SPAW) initial conditions for MHD simulations (e.g. [LAPS](https://github.com/chenshihelio/LAPS)).
> **Skill version:** 1.0.0

## What This Is

A self-contained knowledge package that teaches AI agents (and humans) how to understand, install, use, and troubleshoot the Helmholtz solver — a single-file Python implementation (153 lines, NumPy only).

The algorithm takes an arbitrary 3D vector field and iteratively projects it onto the intersection of two constraint sets:
1. **Divergence-free** (∇ · **F** = 0)
2. **Constant magnitude** (|**F**| = 1)

The result is a smooth, physically valid SPAW field suitable as MHD initial conditions.

**Progressive disclosure:**
- `SKILL.md` — routing hub: decision tree + quick start + codebase layout
- `reference/*.md` — deep-dive docs loaded on demand

## Contents

| Document | What's inside |
|----------|---------------|
| `SKILL.md` | Entry point — decision tree, quick example, codebase layout |
| `reference/algorithm.md` | Mathematical background: alternating projections, convergence theory, spectral methods |
| `reference/getting-started.md` | Step-by-step: install → first run → physically meaningful IC |
| `reference/api-reference.md` | Full `HelmholtzSolver` class API with parameters and usage |
| `reference/initial-conditions.md` | Three initialization strategies: random, reversal (switchback), plane wave |
| `reference/convergence.md` | Monitoring convergence, tuning parameters, stopping criteria |
| `reference/checkpointing.md` | Saving, loading, and resuming long runs |
| `reference/troubleshooting.md` | Common issues: import errors, slow convergence, NaN, memory |

## Quick Start

```python
import numpy as np
from helmholtz import HelmholtzSolver

# Create random unit field
F = np.random.randn(3, 64, 64, 64)
F = F / np.sqrt(np.sum(F**2, axis=0))

# Run Helmholtz iterations
solver = HelmholtzSolver((64, 64, 64))
for i in range(500):
    F = solver.remove_divergence_k_space(F)
    F = solver.normalize(F)

# F is now divergence-free and unit-magnitude
```

## Install in LingTai

```bash
cp -r . /path/to/project/.lingtai/.library_shared/custom/helmholtz
```

Then refresh: `system({"action": "refresh"})`.

## Companion Skills

| Skill | What it does |
|-------|-------------|
| [`laps`](https://github.com/huangzesen/laps-skill) | Run MHD simulations with the LAPS Fortran code |

**Workflow:** Helmholtz generates the initial condition → LAPS runs the MHD evolution.

## License

MIT
