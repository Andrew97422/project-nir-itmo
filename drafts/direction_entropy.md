# Direction: Entropy-Based Justification

## Priority: MEDIUM (hard but theoretically strongest; declared in paper's Future Works)

## Goal
Show that the modified Maxwell-Boltzmann distribution maximizes entropy under appropriate constraints, analogous to how the classical MB distribution maximizes entropy given fixed mean energy.

## Background
Classical derivation (Jaynes 1957):
- Maximize Shannon entropy H = -∫ f(x) ln f(x) dx
- Subject to: ∫ f(x) dx = 1 (normalization) and ∫ x² f(x) dx = ⟨E⟩ (mean energy)
- Result: f(x) ∝ exp(-β x²)
- The x² prefactor comes from the density of states in 3D (geometric, not entropic)

For our modified distribution, need to show:
- Maximize H = -∫ f(x) ln f(x) dx
- Subject to appropriate constraints on (x - x0) and (x - x0)²
- With modified density of states g(x) = (x - x0)^α instead of x²

## Approach
1. Write f(x) = g(x) * h(x), where g(x) = (x-x0)^α is the "density of states" and h(x) is the probability per state
2. Maximize entropy of h(x) given ⟨(x-x0)²⟩ = const
3. This should give h(x) ∝ exp(-β(x-x0)²)
4. Combined: f(x) ∝ (x-x0)^α exp(-β(x-x0)²) ✓

## The Hard Part
Justifying WHY:
- The density of states is (x-x0)^α with α ≠ 2 (i.e., why is the "effective dimensionality" not exactly 3?)
- The threshold x0 appears (what constraint produces this shift?)
- The constraint ⟨(x-x0)²⟩ is the right one (why not ⟨(x-x0)⟩?)

## Connection to Sandomirskiy & Tamuz
Their theorem: Boltzmann is the UNIQUE distribution family preserving independence of uncoupled systems.
Our angle: our modified version preserves this property because:
- The shift x0 is just a change of origin (doesn't affect independence)
- The power α changes the density of states but not the exponential form
- β still plays the role of inverse temperature

This needs to be formalized carefully.

## Notebook: `notebooks/04_entropy_analysis.ipynb` (when ready)
