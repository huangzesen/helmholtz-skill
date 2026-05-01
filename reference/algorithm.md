# The Helmholtz Algorithm — Mathematical Background

## Problem Statement

We need a 3D vector field **F**(**r**) that satisfies two simultaneous constraints:

1. **Divergence-free:** ∇ · **F** = 0
2. **Constant magnitude:** |**F**| = const (typically 1)

This is the definition of a **spherically polarized Alfvén wave (SPAW)** — the magnetic field vector traces a path on a sphere of constant radius in field-component space, while remaining divergence-free at every point.

### Why is this hard?

These two constraints are *coupled*. You cannot simply:
- Take a divergence-free field and normalize it — normalization breaks the divergence-free property.
- Take a unit-magnitude field and project out divergence — the projection changes the magnitude.

The constraints live on two different "surfaces" in function space, and we need their intersection.

---

## The Alternating Projection Algorithm

The Helmholtz algorithm solves this via **alternating projections** between two constraint sets:

### Constraint Sets (in Hilbert space L²)

| Set | Definition | Interpretation |
|-----|-----------|----------------|
| **A** | { **F** : ∇ · **F** = 0 } | Divergence-free fields |
| **B** | { **F** : |**F**| = 1 } | Unit-magnitude fields |

### Projection Operators

**P_A — Divergence removal (Helmholtz projection):**

Given **F**, decompose it via Helmholtz theorem:

**F** = ∇φ + ∇ × **A**

The divergence-free part is **G** = **F** − ∇φ, where φ satisfies the Poisson equation:

∇²φ = ∇ · **F**

In Fourier space, this is trivial:

φ̂ = −(∇ · **F**̂) / k²

Then: **G**̂ = **F**̂ − i**k** φ̂ = **F**̂ − i**k** (−i**k** · **F**̂ / k²) = **F**̂ − **k**(**k** · **F**̂) / k²

This is the **Helmholtz projection** — it removes the longitudinal (irrotational) component, leaving only the solenoidal (divergence-free) component.

**P_B — Normalization:**

Simply: **F**' = **G** / |**G**|

This projects onto the unit sphere at each point in space.

### Iteration

```
F₀ = initial unit-magnitude field
for n = 0, 1, 2, ...:
    Gₙ = P_A(Fₙ)        # remove divergence
    Fₙ₊₁ = P_B(Gₙ)      # restore unit magnitude
```

---

## Convergence Properties

### Formal Analysis

The set A (divergence-free fields) is a **closed linear subspace** of L², so P_A is a true orthogonal projection. The set B (unit-magnitude fields) is **non-convex** (it's the unit sphere in R³ at each spatial point).

For alternating projections onto a closed subspace and a non-convex set, **formal convergence to the intersection is not guaranteed** in general. However:

### Numerical Evidence

Numerical experiments show:
- **Monotonic decay** of max|∇·**F**| with iteration count
- Power-law convergence in the final phase: max|∇·**F**| ~ n^(−α)
- For 128³ grids with random initial conditions: max|∇·**F**| < 10⁻⁴ after ~10,000 iterations
- The method is **robust** across different grid sizes and initial conditions

### Physical Interpretation

The algorithm "diffuses" divergence out of the field while maintaining constant magnitude. Each projection onto B slightly reintroduces divergence, but less than was removed. This diminishing feedback loop drives convergence.

---

## Spectral Implementation

### Why Fourier Methods?

The Poisson equation ∇²φ = ∇·**F** is solved *exactly* (to machine precision) via FFT on a periodic domain:

| Operation | Real space | Fourier space |
|-----------|-----------|---------------|
| Divergence ∇·**F** | Finite differences (approximate) | ikₓF̂ₓ + ikᵧF̂ᵧ + ik_zF̂_z (exact) |
| Poisson solve ∇²φ = ρ | Iterative solver | φ̂ = −ρ̂/k² (direct) |
| Gradient ∇φ | Finite differences | i**k**φ̂ (exact) |

For periodic boundary conditions on a uniform grid, spectral methods give **exponential convergence** — no discretization error beyond the grid resolution.

### Direct k-space Projection

The current implementation (`remove_divergence_k_space`) performs the entire P_A projection in a single Fourier-space operation:

```python
# 1. Forward FFT
F_hat = fftn(F)

# 2. Compute k·F (longitudinal component)
k_dot_F = kx*F_hat[0] + ky*F_hat[1] + kz*F_hat[2]

# 3. Subtract longitudinal part
F_hat_parallel = k * (k_dot_F / k²)   # component along k
F_hat_perp = F_hat - F_hat_parallel     # perpendicular to k

# 4. Inverse FFT
G = ifft(F_hat_perp).real
```

This is more efficient than the three-step approach (divergence → Poisson → gradient) and avoids intermediate round-off errors.

### Dealiasing

The code implements a **circular 2/3-rule** dealiasing mask: modes outside a sphere of radius k_cutoff are zeroed. This prevents aliasing artifacts from nonlinear operations (the normalization step P_B is nonlinear in real space).

### Nyquist Handling

The code explicitly zeros Nyquist-frequency components (`_nyquist_mask`) to prevent spectral ringing — a common source of slow convergence or oscillatory behavior.

---

## References

1. **Chorin (1968)** — Original Helmholtz decomposition / projection method for incompressible flow
2. **Shi et al. (2020), ApJ 888:68** — LAPS code paper (where the algorithm is used)
3. **NSF Proposal** — "Spherically Polarized Alfvénic fluctuations and solar wind acceleration" — full derivation in `Helmholtz_algo/documents/helmholtz-algo-paper-version/spherical_polarization.tex`
