# API Reference — HelmholtzSolver

> **Current code:** `Helmholtz_algo/src/helmholtz.py` (153 lines, v0.1.0)
> This documents the actual code on disk, not planned features.

---

## `HelmholtzSolver(grid_shape, spacing=None)`

**Constructor.** Pre-computes wavenumber grids and dealiasing masks for a 3D periodic domain.

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `grid_shape` | `Tuple[int, int, int]` | *(required)* | Grid dimensions `(Nx, Ny, Nz)` |
| `spacing` | `Tuple[float, float, float]` or `None` | `None` | Physical grid spacing `(dx, dy, dz)`. If `None`, assumes unit-length domains: `dx = 1/Nx`, etc. |

### Attributes set by `__init__`

| Attribute | Type | Description |
|-----------|------|-------------|
| `self.shape` | `Tuple[int,int,int]` | Grid dimensions |
| `self.spacing` | `Tuple[float,float,float]` or `None` | Grid spacing |
| `self.k_squared` | `np.ndarray (Nx,Ny,Nz)` | k² = kx² + ky² + kz² grid (k²[0,0,0] = 1.0 to avoid div/0) |
| `self.kx, self.ky, self.kz` | `np.ndarray (Nx,Ny,Nz)` | 3D wavenumber grids |
| `self.k_cutoff` | `float` | Maximum wavenumber for dealiasing |
| `self.radius` | `np.ndarray (Nx,Ny,Nz)` | |k| at each mode |
| `self._dealias_mask` | `np.ndarray (Nx,Ny,Nz)` | Circular 2/3-rule mask (float: 0 or 1) |
| `self._nyquist_mask` | `np.ndarray (Nx,Ny,Nz)` | Boolean mask for Nyquist-frequency planes |

### Wavenumber Setup

The wavenumbers are computed as:
```python
kx = 2π * fftfreq(Nx, d=dx)
ky = 2π * fftfreq(Ny, d=dy)
kz = 2π * fftfreq(Nz, d=dz)
```

Where `dx` comes from `spacing[0]` or defaults to `1/Nx`. The 3D grids are created via `meshgrid(..., indexing='ij')`.

---

## Projection Methods

### `remove_divergence_k_space(F) → G`

**Core projection P_A.** Projects F onto divergence-free space directly in Fourier domain.

**Algorithm:**
1. Forward FFT: `F_hat = fftn(F, axes=(1,2,3), norm='forward')`
2. Zero Nyquist planes: `F_hat[:, nyquist_mask] = 0`
3. Compute k·F: `k_dot_F = kx*F_hat[0] + ky*F_hat[1] + kz*F_hat[2]`
4. Compute parallel component: `F_hat_parallel[i] = k_i * k_dot_F / k²`
5. Subtract: `F_hat_perp = F_hat - F_hat_parallel`
6. Zero Nyquist again: `F_hat_perp[:, nyquist_mask] = 0`
7. Inverse FFT: `G = ifftn(F_hat_perp).real`

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `F` | `np.ndarray (3, Nx, Ny, Nz)` | Input vector field |

**Returns:** `np.ndarray (3, Nx, Ny, Nz)` — divergence-free field G

**Key detail:** This does *not* use Poisson solver + gradient. It computes the Helmholtz projection as a single k-space subtraction. More numerically stable and efficient than the three-step approach.

**Note:** Nyquist modes are zeroed both before and after the projection to prevent spectral ringing.

---

### `normalize(F) → F_new`

**Projection P_B.** Projects F onto unit-magnitude space.

```python
magnitude = sqrt(sum(F**2, axis=0))
F_new = F / magnitude
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `F` | `np.ndarray (3, Nx, Ny, Nz)` | Input vector field |

**Returns:** `np.ndarray (3, Nx, Ny, Nz)` — unit-magnitude field

**⚠ Warning:** No epsilon protection in current code. If any grid point has |F| = 0, this will produce NaN/Inf. This is by design — the Helmholtz projection should never produce zero-magnitude points from a non-degenerate input, but be cautious with pathological initial conditions.

---

### `save_checkpoint(filename, F)`

Saves a field to NumPy `.npy` format.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `filename` | `str` | Output path (auto-appends `.npy` if missing) |
| `F` | `np.ndarray (3, Nx, Ny, Nz)` | Field to save |

**Note:** This is a minimal `.npy` save — no metadata, no history, no iteration counter. For full checkpointing, see `reference/checkpointing.md`.

---

## Legacy / Commented-Out Methods

The following methods exist in the codebase as commented-out code (lines 125–153). They were part of an older three-step approach:

| Method | Status | Replacement |
|--------|--------|-------------|
| `_solve_poisson(rhs_hat)` | **Commented out** | Superseded by `remove_divergence_k_space` |
| `remove_divergence(F)` | **Commented out** | Superseded by `remove_divergence_k_space` |
| `dealias(F)` | **Commented out** | Dealiasing is now built into `remove_divergence_k_space` via `_nyquist_mask` |

---

## Typical Usage Pattern

```python
import numpy as np
from helmholtz import HelmholtzSolver

# Initialize
solver = HelmholtzSolver((128, 128, 128))
F = np.random.randn(3, 128, 128, 128)
F = F / np.sqrt(np.sum(F**2, axis=0))  # normalize

# Iterate
for i in range(1000):
    F = solver.remove_divergence_k_space(F)  # P_A
    F = solver.normalize(F)                   # P_B

# F is now divergence-free and unit-magnitude
```
