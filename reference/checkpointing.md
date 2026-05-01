# Checkpointing — Saving, Loading, and Resuming

## Current State

The current `HelmholtzSolver.save_checkpoint(filename, F)` does a minimal NumPy `.npy` save — just the field array, no metadata.

```python
solver.save_checkpoint('checkpoint_0500.npy', F)
# Later:
F = np.load('checkpoint_0500.npy')
```

**Limitations:**
- No iteration counter saved
- No convergence history
- No solver state (wavenumber grids, etc.)
- `.npy` format — not human-readable, not self-describing

---

## Recommended: Manual Checkpointing

For long runs, implement your own checkpoint loop:

```python
import numpy as np
import json
import os
from helmholtz import HelmholtzSolver

grid = (128, 128, 128)
solver = HelmholtzSolver(grid)
F = np.load('initial_field.npy')

checkpoint_dir = 'checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)

max_iter = 10000
checkpoint_every = 500

for i in range(max_iter):
    F = solver.remove_divergence_k_space(F)
    F = solver.normalize(F)

    # Checkpoint
    if (i + 1) % checkpoint_every == 0:
        iter_num = i + 1

        # Save field
        np.save(f'{checkpoint_dir}/field_{iter_num:06d}.npy', F)

        # Compute and save metrics
        F_hat = np.fft.fftn(F, axes=(1, 2, 3), norm='forward')
        div_hat = (1j * solver.kx * F_hat[0] +
                   1j * solver.ky * F_hat[1] +
                   1j * solver.kz * F_hat[2])
        mag = np.sqrt(np.sum(F**2, axis=0))

        metrics = {
            'iteration': iter_num,
            'div_max': float(np.max(np.abs(div_hat))),
            'div_rms': float(np.sqrt(np.mean(np.abs(div_hat)**2))),
            'mag_min': float(mag.min()),
            'mag_max': float(mag.max()),
            'mag_mean': float(mag.mean()),
            'mag_std': float(mag.std()),
        }

        with open(f'{checkpoint_dir}/metrics_{iter_num:06d}.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        print(f"Iter {iter_num}: div_max={metrics['div_max']:.4e}")
```

## Resuming from Checkpoint

```python
# Find latest checkpoint
checkpoint_dir = 'checkpoints'
files = sorted([f for f in os.listdir(checkpoint_dir) if f.startswith('field_')])
latest = files[-1]
iter_num = int(latest.split('_')[1].split('.')[0])

F = np.load(f'{checkpoint_dir}/{latest}')
print(f"Resumed from iteration {iter_num}")

# Continue iterating
for i in range(iter_num, 10000):
    F = solver.remove_divergence_k_space(F)
    F = solver.normalize(F)
    # ... checkpoint as before
```

---

## HDF5 Checkpointing (Planned)

The `IMPROVEMENTS.md` describes a full HDF5 checkpointing system with `h5py`:
- Compressed field storage
- Full history embedded in the file
- Metadata (grid shape, iteration, custom fields)
- Resume with `solver.load_checkpoint('checkpoint.h5')`

**Current status:** Not implemented in the stripped-down `helmholtz.py`. The checkpoint-capable version exists in the `.ipynb_checkpoints/helmholtz-checkpoint.py` backup (712 lines), but this is a stale checkpoint of a previous code version.

---

## Memory Considerations

| Grid | Field size (float64) | RAM per field |
|------|---------------------|---------------|
| 64³ | 3 × 64³ × 8 bytes | ~6 MB |
| 128³ | 3 × 128³ × 8 bytes | ~48 MB |
| 256³ | 3 × 256³ × 8 bytes | ~384 MB |
| 512³ | 3 × 512³ × 8 bytes | ~3 GB |

For large grids, checkpoint every 500–1000 iterations, not every iteration. Each checkpoint writes the full field to disk.

**Tip:** If memory is tight, delete old checkpoints as you go — keep only the latest and every Nth checkpoint.
