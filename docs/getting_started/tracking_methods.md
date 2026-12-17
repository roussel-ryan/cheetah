# Tracking Methods

Cheetah supports multiple physical tracking methods for propagating beams through accelerator elements. Most elements support three primary tracking methods with linear tracking, second order tracking and drift-kick-drift tracking, from which you can choose depending on your needs for speed and fidelity. Some elements (such as diagnostics or custom physical models) use custom tracking routines that do not fall into the three categories above.

## Supported Tracking Methods

The primary tracking methods supported by Cheetah elements are:

1. **`"linear"` (First-Order)**
   - Uses first-order transfer matrix ($R$-matrix) multiplication to propagate the beam.
   - Provides by far the fastest computation speed.
   - Supported by: `Drift`, `Dipole`, `Quadrupole`, `Sextupole`, `Solenoid`, `HorizontalCorrector`, `VerticalCorrector`, `CombinedCorrector`, `TransverseDeflectingCavity`, `Undulator`.

2. **`"second_order"` (Second-Order)**
   - Uses second-order transfer tensor ($T$-tensor) multiplication to capture chromatic and geometric aberrations.
   - Supported by: `Drift`, `Dipole`, `Quadrupole`, `Sextupole`.

3. **`"drift_kick_drift"`**
   - Propagates particles through symplectic drift-kick-drift steps.
   - Supported by: `Drift`, `Dipole`, `Quadrupole`, `TransverseDeflectingCavity`, and traveling-wave `Cavity`.
   - Requires `ParticleBeam`; it is not a nonlinear `ParameterBeam` closure.

4. **Custom / Element-Specific Methods**
   - Some elements (such as diagnostics or custom physical models) use custom tracking routines that do not fall into the three categories above.
   - For these elements, their `supported_tracking_methods` is usually (but not always) a single-item list containing their own lowercase class name.
   - In the latter case you typically cannot/should not change the tracking method.
   - E.g.: `"cavity"`, `"aperture"`, `"screen"`, `"spacechargekick"`.

## Configuring Tracking Methods

### For a Single Element

You can set the tracking method during element creation:

```python
import torch
import cheetah

# Create a quadrupole using second-order tracking
quadrupole = cheetah.Quadrupole(
    length=torch.tensor(0.1),
    k1=torch.tensor(4.2),
    tracking_method="second_order",
)
```

You can also change the tracking method of an existing element at runtime by modifying its `tracking_method` property:

```python
# Check supported methods
print(
    quadrupole.supported_tracking_methods
)  # ['linear', 'second_order', 'drift_kick_drift']

# Switch to drift-kick-drift
quadrupole.tracking_method = "drift_kick_drift"
```

### For a Whole Segment

To switch the tracking order for an entire `Segment`, iterate over its elements and set the method on those that support it:

```python
# Configure the entire segment to track using second-order maps where possible
segment.set_attrs_on_every_element(tracking_method="second_order")
```

### Traveling-Wave RF and Full Dipole Fringes

For longitudinal phase slip, RF curvature, and transverse RF fringe effects, use
`Cavity(cavity_type="traveling_wave", tracking_method="drift_kick_drift")`.
This opt-in method integrates exact free flight with symmetric RF energy kicks.
It includes both RF lenses and their associated transverse-dependent energy
kicks. `active_length` still places equal inactive drifts at the ends, now with
nonlinear time of flight. The reference and particle energies are evolved
together using the particle species' charge and rest mass.

`num_steps` controls RF integration resolution (default 256); refine it until
the quantities of interest converge. The FACET-II development model retains
Bmad's evaluated `N_RF_STEPS` (5000 for its powered cavities). High resolution
increases tracking time and autograd memory use. The nonlinear mode's
`first_order_transfer_map` differentiates the same particle integrator at the
reference trajectory; it is not the legacy cavity matrix.

For a pure dipole, select
`Dipole(tracking_method="drift_kick_drift", fringe_type="full")` to include exact
pole-face geometry and canonical nonlinear fringe transport, including path
length. Entrance and exit angles, gaps, and fringe integrals are independent.
Combined-function bends (`k1 != 0`) are not supported by this full-fringe mode.
The existing `"linear_edge"` option and legacy `"cavity"` tracking remain the
defaults and retain their previous behavior.

These methods are vectorised, differentiable, and serialisable. Without
additional collective options, they do not include CSR or wakes. The physical reference is
Bmad's standard [RF integration](https://github.com/bmad-sim/bmad-ecosystem/blob/main/bmad/low_level/track_a_lcavity.f90)
and [dipole fringe model](https://github.com/bmad-sim/bmad-ecosystem/blob/main/bmad/modules/fringe_mod.f90);
the implementation uses native PyTorch transport, not externally supplied maps.

### Source-compatible cavity wakes

Nonlinear travelling-wave cavities can opt into longitudinal wakes with
`wake=True` and a populated `wake_modes` tensor. The `"bmad"` wake convention
is a physical momentum kick at fixed Bmad longitudinal position. Existing
conventions and wake-disabled transport are unchanged.

`wake_convention="bmad_20260508_source"` instead reproduces the tested
Bmad 20260508 reference bookkeeping: the denominator is the physical cavity
owner's exit momentum, while the local RF reference is selected from
`wake_reference_position`. Supply this tensor in metres relative to the
physical cavity entrance, derived from the source tracking piece's RF
bookkeeping. Use the actual slice endpoint for ordinary/interior pieces;
Bmad's last-super-slave slice instead receives the cavity exit reference.
It is not necessarily exactly `length / 2`, because absolute position
roundoff and super-slave ownership affect the reference.
This option requires float64 geometry and explicit metadata; it never chooses
a cavity-specific rule from the element name. The physical kick remains at
the midpoint and is applied once across RF/CSR slices.

The metadata is serialised and recomputes the RF index when `num_steps`
changes. Regenerate it after changing source geometry or placement. Gradients
through voltage, phase and wake amplitudes remain available, but the
version-specific RF-boundary choice is discrete. This compatibility mode is
not a correction to the physical wake model or a claim of CSR convergence.

### History-Dependent 1D CSR

Use the opt-in `Segment.track_with_csr` path for coherent synchrotron radiation:

```python
# Supported finite magnets and RF cavities use drift_kick_drift.
outgoing = segment.track_with_csr(particle_beam, num_bins=128, num_steps=40)

# The generator retains the same upstream history while yielding element exits.
for beam_at_exit in segment.beam_along_segment_with_csr(
    particle_beam, num_bins=128, num_steps=40
):
    pass
```

This is **unshielded, history-dependent 1D CSR**, not a steady-state-only bend
kick and not Bmad's 3D solver. It follows the retarded-potential treatment of
[Sagan et al. (2009)](https://doi.org/10.1103/PhysRevSTAB.12.040703) and Bmad's
`csr_method = 1_dim` numerical conventions. Entrance transients, radiation from
earlier bends, and exit transients in subsequent straight elements are included.
The reference path uses centred chord splines of the horizontal projection of
the 3D reference trajectory, and an infinite straight upstream extension.
This projection is still a 1D CSR model, including for tilted bends.
Track the whole region in one call: restarting at a
downstream element discards its upstream radiation history.
