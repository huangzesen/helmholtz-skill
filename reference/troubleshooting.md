# Troubleshooting — Common Issues and Solutions

## Problem: Import Errors

### `ModuleNotFoundError: No module named 'helmholtz'`

**Cause:** Python can't find the `helmholtz.py` file.

**Fix:**
```python
import sys
sys.path.insert(0, '/path/to/Helmholtz_algo/src')
from helmholtz import HelmholtzSolver
```

Or copy `helmholtz.py` into your working directory.

### `ImportError: cannot import name 'StepInfo' from 'step_info'`

**Cause:** The `__init__.py` imports `StepInfo` and `utils`, but these files no longer exist in the `src/` directory. This is a known issue — the package was cleaned up but `__init__.py` still references the old modules.

**Fix:** Import directly from the module:
```python
from helmholtz import HelmholtzSolver
```

Do **not** use `from helmholtz_algo import HelmholtzSolver` — the package `__init__.py` is broken.

### `ModuleNotFoundError: No module named 'h5py'`

**Cause:** The `.ipynb_checkpoints/helmholtz-checkpoint.py` (stale backup) imports `h5py` for HDF5 checkpointing. This is not needed by the current `helmholtz.py`.

**Fix:** Make sure you're importing from `src/helmholtz.py`, not the checkpoint backup.

---

## Problem: Convergence is Slow or Stalls

### Symptom: max|∇·F| decreases slowly

**Possible causes:**
1. **Sharp boundaries in initial condition** — the reversal boundary creates high-frequency divergence that's hard to remove.
   - **Fix:** Add more noise (`noise_amp = 0.1–0.3`) to smooth the boundary.

2. **Grid too large** — more modes to clean up.
   - **Fix:** Test on 32³ first, then scale up. Convergence time scales roughly linearly with grid size.

3. **Nyquist ringing** — should be handled by the solver, but verify.

### Symptom: max|∇·F| oscillates instead of decreasing

**Possible causes:**
1. **Nyquist modes not zeroed** — the solver handles this, but if you're using a custom iteration loop, make sure you're calling `remove_divergence_k_space` (not a manual implementation).

2. **Very sparse initial condition** — e.g., a single reversed point in a uniform field. This creates extreme divergence.
   - **Fix:** Add noise to spread the reversal over several grid points.

### Symptom: max|∇·F| reaches a floor and won't decrease further

**This is normal.** The floor depends on:
- Grid resolution (finer grid → lower floor)
- Initial condition (smoother → lower floor)
- Machine precision (float64 gives ~10⁻¹⁵ floor for smooth fields)

For MHD simulations, a floor of 10⁻⁴–10⁻⁶ is typically sufficient.

---

## Problem: NaN or Inf in the Field

### Symptom: `normalize()` produces NaN

**Cause:** Some grid point has |F| = 0, causing division by zero.

**Current code has no epsilon protection** — `normalize()` divides directly:
```python
magnitude = np.sqrt(np.sum(F**2, axis=0))
F_new = F / magnitude  # Division by zero if magnitude[i,j,k] = 0
```

**This should not happen** with the Helmholtz algorithm — the divergence-free projection preserves the "direction" of the field, and normalization only changes the magnitude. A zero-magnitude point would require the field to be exactly zero at that point after divergence removal, which is extremely unlikely.

**If it happens:**
1. Check the initial condition for zero vectors
2. Add a tiny epsilon: `magnitude = np.maximum(magnitude, 1e-16)`
3. Report this as a bug — it indicates a degenerate input

---

## Problem: Tests Fail

### Symptom: `test_solver.py` fails with `HelmholtzSolver` constructor errors

**Cause:** The test file references an older API:
```python
# Test code expects:
solver = HelmholtzSolver((32, 32, 32), track_history=False)
# Current code signature:
solver = HelmholtzSolver((32, 32, 32), spacing=None)
```

The `track_history`, `store_field`, `step()`, `step_custom()`, `run_with_autosave()`, `remove_divergence()`, `_gradient()`, `_solve_poisson()` methods referenced in the tests **do not exist** in the current `helmholtz.py`.

**Fix:** The tests are for a previous version. To run them, you need the full-featured version (currently only in `.ipynb_checkpoints/helmholtz-checkpoint.py`). The current code has only:
- `__init__(grid_shape, spacing=None)`
- `remove_divergence_k_space(F)`
- `normalize(F)`
- `save_checkpoint(filename, F)`

**Status:** The test file is stale. New tests should be written against the current API.

---

## Problem: Results Don't Match the Paper

### Symptom: My field looks different from the paper's figures

**Possible causes:**
1. **Different random seed** — the paper's specific result depends on the random initial condition. Use `np.random.seed(42)` for reproducibility.
2. **Different grid size** — the paper uses 128³. Results on different grids will look different.
3. **Different iteration count** — the paper ran 10,000 iterations. Early stopping gives less-converged results.
4. **Different noise amplitude** — the paper's specific noise level affects the reversal boundary shape.

### Symmetric: The reversal structure looks "washed out"

**This is expected.** The Helmholtz algorithm diffuses the sharp reversal boundary into a smooth, jet-like structure. The final field is a SPAW — it satisfies constant |B| and ∇·B = 0 simultaneously, which constrains the shape significantly.

---

## Problem: Memory Issues

### Symptom: Out of memory on large grids

**Cause:** The solver creates multiple 3D arrays (F_hat, k_dot_F, F_hat_parallel, F_hat_perp) during `remove_divergence_k_space`. For 256³ grids, each complex array is ~128 MB.

**Fix:**
- Use float32 (not recommended — precision loss)
- Process in chunks (not supported by current code)
- Use a machine with more RAM
- Reduce grid size for testing

| Grid | Approximate peak memory |
|------|------------------------|
| 64³ | ~200 MB |
| 128³ | ~1.5 GB |
| 256³ | ~12 GB |
| 512³ | ~100 GB |

---

## Still Stuck?

1. Check the paper: `Helmholtz_algo/documents/helmholtz-algo-paper-version/spherical_polarization.tex`
2. Check the IMPROVEMENTS.md: `Helmholtz_algo/IMPROVEMENTS.md`
3. Look at the notebooks in `Helmholtz_algo/initial_conditions/` for working examples
