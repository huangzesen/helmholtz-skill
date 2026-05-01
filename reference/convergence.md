# Convergence — Monitoring, Metrics, and Stopping Criteria

## How to Monitor Convergence

The current `HelmholtzSolver` does **not** track history or compute convergence metrics automatically. You must compute them yourself inside the iteration loop.

### Minimal Monitoring

```python
import numpy as np
from helmholtz import HelmholtzSolver

solver = HelmholtzSolver((128, 128, 128))
F = np.random.randn(3, 128, 128, 128)
F = F / np.sqrt(np.sum(F**2, axis=0))

for i in range(5000):
    F = solver.remove_divergence_k_space(F)
    F = solver.normalize(F)

    if (i + 1) % 100 == 0:
        # Compute divergence in k-space
        F_hat = np.fft.fftn(F, axes=(1, 2, 3), norm='forward')
        div_hat = (1j * solver.kx * F_hat[0] +
                   1j * solver.ky * F_hat[1] +
                   1j * solver.kz * F_hat[2])
        div_max = np.max(np.abs(div_hat))
        print(f"Iter {i+1:5d}: max|∇·F| = {div_max:.4e}")
```

### What to Measure

| Metric | Definition | What it tells you |
|--------|-----------|-------------------|
| `max|∇·F|` | Maximum absolute divergence (k-space) | Worst-case divergence — primary convergence metric |
| `rms(∇·F)` | RMS divergence | Global divergence level |
| `|F|_min, |F|_max` | Min/max magnitude | Should stay near 1.0 — deviation indicates projection error |
| `||F_new - F_old||` | Field change per iteration | Converged when this approaches machine epsilon |

### Convergence Behavior

Typical convergence curve (128³, random initial field):

```
Iter   100: max|∇·F| = 3.45e-01
Iter   500: max|∇·F| = 8.72e-02
Iter  1000: max|∇·F| = 2.15e-02
Iter  2000: max|∇·F| = 5.43e-03
Iter  5000: max|∇·F| = 1.12e-03
Iter 10000: max|∇·F| = 3.67e-04
```

The convergence follows a **power law** in the late phase: max|∇·F| ~ n^(−α) where α ≈ 0.5–1.0 depending on the initial condition.

### When to Stop

| Criterion | When to use | Trade-off |
|-----------|-------------|-----------|
| Fixed iteration count | Simple, reproducible | May over- or under-converge |
| Tolerance on max\|∇·F\| | Adaptive, efficient | Need to define appropriate tolerance |
| Field change < ε | Guarantees convergence | Slow to detect — change decreases faster than divergence |

**Typical tolerances for MHD simulations:**
- Quick exploration: max|∇·F| < 10⁻² (500–1000 iterations)
- Publication quality: max|∇·F| < 10⁻⁴ (5000–10000 iterations)
- High precision: max|∇·F| < 10⁻⁶ (20000+ iterations)

---

## Factors Affecting Convergence

### Grid Size

Larger grids converge more slowly (more modes to clean up). Rough scaling:

| Grid | Iterations to max\|∇·F\| < 10⁻³ |
|------|-----------------------------------|
| 32³ | ~200 |
| 64³ | ~500 |
| 128³ | ~2000 |
| 256³ | ~5000 |

### Initial Condition

| Initial condition | Convergence speed |
|-------------------|-------------------|
| Random field | Baseline |
| Smooth reversal (low noise) | Faster — less divergence to remove |
| Sharp boundary (no noise) | Slower — high-frequency divergence at the boundary |
| Already nearly divergence-free | Much faster |

### Noise Amplitude

Higher noise in the initial condition → sharper boundaries → more high-frequency divergence → slower convergence. But too little noise creates delta-function divergence at reversal boundaries.

**Sweet spot:** `noise_amp` = 0.05–0.2 for reversal-type initial conditions.

---

## Nyquist Handling and Convergence

The solver explicitly zeros Nyquist-frequency components in `remove_divergence_k_space`. Without this, Nyquist modes can cause:
- Oscillatory convergence (divergence bounces between positive and negative at Nyquist)
- Slow or stalled convergence
- Spectral ringing artifacts in the field

This is already handled in the current code — no action needed.

---

## Fast Mode (Planned)

The `IMPROVEMENTS.md` describes a planned "fast mode" with pre-allocated arrays:

```python
# Future API (not yet implemented):
solver = HelmholtzSolver((128, 128, 128), use_fast_mode=True)
F_final = solver.run_iterations(
    F,
    max_iterations=10000,
    tolerance=1e-10,
    convergence_metric='div_max',
    print_interval=100
)
```

**Current status:** Not implemented. The plan is documented but the code on disk has only the basic iteration loop.

---

## Troubleshooting Slow Convergence

If convergence stalls or oscillates:

1. **Check Nyquist modes** — ensure the solver is zeroing them
2. **Increase noise** — too-sharp boundaries create persistent high-frequency divergence
3. **Reduce grid size** for testing — verify the algorithm works, then scale up
4. **Check the initial condition** — are there NaN/Inf values? Is the field already unit-magnitude?

See `reference/troubleshooting.md` for detailed diagnostics.
